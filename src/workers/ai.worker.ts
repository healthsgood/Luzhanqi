import { AIBrainState } from '../core/aiBrain';
import { JunqiAI } from '../core/junqiAI';
import { JunqiGameEngine } from '../core/junqiEngine';
import { NeuralIsmcts } from '../core/neuralIsmcts';
import { GameRulesConfig, MoveAction } from '../core/types';
import { GameSnapshot } from '../core/undoStack';
import { OnnxNeuralEvaluator } from './onnxEvaluator';

export type AIWorkerRequest =
  | {
      type: 'decide';
      requestId: number;
      snapshot: GameSnapshot;
      rules: GameRulesConfig;
      brain: AIBrainState;
      recentMoves: string[];
      lastFocusNode: number | null;
    }
  | {
      type: 'init_default_model';
      urls?: string[];
    }
  | {
      type: 'load_model';
      modelName: string;
      buffer: ArrayBuffer;
    }
  | {
      type: 'unload_model';
    };

export type AIWorkerResponse =
  | {
      type: 'decision';
      requestId: number;
      action: MoveAction | null;
      predictedEval: number;
      engineKind: 'onnx' | 'heuristic';
    }
  | {
      type: 'model_status';
      loaded: boolean;
      modelName: string | null;
      backend: string | null;
      error: string | null;
    };

const heuristicAI = new JunqiAI();
const neuralMcts = new NeuralIsmcts();
const onnxEvaluator = new OnnxNeuralEvaluator();

async function tryAutoLoadDefaultModel(urls: string[]): Promise<void> {
  for (const url of urls) {
    try {
      const resp = await fetch(url);
      if (!resp.ok) continue;
      const contentType = (resp.headers.get('content-type') ?? '').toLowerCase();
      if (contentType.includes('text/html') || contentType.includes('application/json')) {
        continue;
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength < 16_384) continue;
      const name = url.split('/').pop() || 'junqi_zero.onnx';
      const info = await onnxEvaluator.loadFromBuffer(buf, name);
      const msg: AIWorkerResponse = {
        type: 'model_status',
        loaded: true,
        modelName: name,
        backend: `${info.backend}${info.isFp16 ? ' FP16' : ' FP32'}`,
        error: null
      };
      self.postMessage(msg);
      return;
    } catch {
      // Silently ignore missing optional default model and stay on built-in adaptive AI
    }
  }
}

self.onmessage = async (event: MessageEvent<AIWorkerRequest>) => {
  const data = event.data;

  if (data.type === 'init_default_model') {
    await tryAutoLoadDefaultModel(
      data.urls ?? [
        '/models/junqi_zero.onnx',
        '/models/junqi_zero_fp16.onnx',
        '/junqi_tf_fp16.onnx',
        '/junqi_zero.onnx'
      ]
    );
    return;
  }

  if (data.type === 'load_model') {
    try {
      const info = await onnxEvaluator.loadFromBuffer(data.buffer, data.modelName);
      const msg: AIWorkerResponse = {
        type: 'model_status',
        loaded: true,
        modelName: data.modelName,
        backend: `${info.backend}${info.isFp16 ? ' FP16' : ' FP32'}`,
        error: null
      };
      self.postMessage(msg);
    } catch (err) {
      const msg: AIWorkerResponse = {
        type: 'model_status',
        loaded: false,
        modelName: null,
        backend: null,
        error: err instanceof Error ? err.message : 'ONNX 模型加载失败'
      };
      self.postMessage(msg);
    }
    return;
  }

  if (data.type === 'unload_model') {
    await onnxEvaluator.dispose();
    const msg: AIWorkerResponse = {
      type: 'model_status',
      loaded: false,
      modelName: null,
      backend: null,
      error: null
    };
    self.postMessage(msg);
    return;
  }

  // Decide move (uses ONNX + Zero-Cheating ISMCTS when loaded; otherwise built-in adaptive AI)
  const { requestId, snapshot, rules, brain, recentMoves, lastFocusNode } = data;
  try {
    const engine = new JunqiGameEngine(rules);
    engine.importSnapshot(snapshot);

    if (onnxEvaluator.isLoaded) {
      try {
        // Pure 0-search Transformer intuition (1 forward pass, ~10ms, zero MCTS!)
        const res = await neuralMcts.chooseActionWithEval(
          engine,
          (b, sp, gl) => onnxEvaluator.evaluate(b, sp, gl),
          {
            determinizations: 1,
            simsPerDet: 0,
            temperature: engine.stats.totalSteps < 4 ? 0.25 : 0.0,
            lastToNode: lastFocusNode,
            recentMoves
          }
        );
        const response: AIWorkerResponse = {
          type: 'decision',
          requestId,
          action: res.action,
          predictedEval: res.predictedEval,
          engineKind: 'onnx'
        };
        self.postMessage(response);
        return;
      } catch {
        // Fall through cleanly to built-in adaptive heuristic if runtime evaluation fails
      }
    }

    const { action, predictedEval } = heuristicAI.chooseActionWithEval(engine, {
      brain,
      recentMoves,
      lastFocusNode
    });
    const response: AIWorkerResponse = {
      type: 'decision',
      requestId,
      action,
      predictedEval,
      engineKind: 'heuristic'
    };
    self.postMessage(response);
  } catch {
    const response: AIWorkerResponse = {
      type: 'decision',
      requestId,
      action: null,
      predictedEval: 0,
      engineKind: 'heuristic'
    };
    self.postMessage(response);
  }
};
