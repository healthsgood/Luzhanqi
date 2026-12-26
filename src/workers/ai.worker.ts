import {
  DEFAULT_DIFFICULTY_TIER,
  DifficultyTierId,
  getDifficultyTier
} from '../core/aiDifficulty';
import { JunqiGameEngine } from '../core/junqiEngine';
import {
  encodeNeuralObservation,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_SPATIAL_CHANNELS
} from '../core/neuralEncoder';
import { NeuralIsmcts } from '../core/neuralIsmcts';
import { GameRulesConfig, MoveAction } from '../core/types';
import { GameSnapshot } from '../core/undoStack';
import { OnnxNeuralEvaluator } from './onnxEvaluator';

const DEFAULT_MODEL_URLS = ['/models/junqi_s4_ultra_u6_1_4x2_1_int8.jzw'];

interface EngineQuery {
  requestId: number;
  snapshot: GameSnapshot;
  rules: GameRulesConfig;
  difficulty?: DifficultyTierId;
  recentMoves: string[];
  lastFocusNode: number | null;
}

export type AIWorkerRequest =
  | ({ type: 'decide' } & EngineQuery)
  | ({ type: 'evaluate' } & EngineQuery)
  | { type: 'init_default_model'; urls?: string[] }
  | { type: 'load_model'; modelName: string; buffer: ArrayBuffer };

export type AIWorkerResponse =
  | {
      type: 'decision';
      requestId: number;
      action: MoveAction | null;
      predictedEval: number;
      error?: string;
    }
  | {
      type: 'eval';
      requestId: number;
      ok: boolean;
      predictedEval: number;
    }
  | {
      type: 'model_status';
      loaded: boolean;
      modelName: string | null;
      backend: string | null;
      error: string | null;
    };

const neuralMcts = new NeuralIsmcts();
const onnxEvaluator = new OnnxNeuralEvaluator();

function postModelStatus(
  loaded: boolean,
  modelName: string | null,
  backend: string | null,
  error: string | null
): void {
  const msg: AIWorkerResponse = { type: 'model_status', loaded, modelName, backend, error };
  self.postMessage(msg);
}

function hydrateEngine(snapshot: GameSnapshot, rules: GameRulesConfig): JunqiGameEngine {
  const engine = new JunqiGameEngine(rules);
  engine.importSnapshot(snapshot);
  return engine;
}

async function tryAutoLoadDefaultModel(urls: string[]): Promise<void> {
  for (const url of urls) {
    try {
      const res = await fetch(url, { cache: 'no-cache' });
      if (!res.ok) continue;
      const buf = await res.arrayBuffer();
      if (buf.byteLength < 1_024) continue;
      const name = url.split('/').pop() || 'model.jzw';
      const info = await onnxEvaluator.loadFromBuffer(buf, name);
      postModelStatus(true, name, `${info.backend} ${info.quantLabel}`, null);
      return;
    } catch {
      // Try next candidate URL
    }
  }
  postModelStatus(false, null, null, '默认神经网络模型加载失败');
}

async function handleEvaluate(data: EngineQuery): Promise<void> {
  if (!onnxEvaluator.isLoaded) {
    self.postMessage({ type: 'eval', requestId: data.requestId, ok: false, predictedEval: 0 } satisfies AIWorkerResponse);
    return;
  }
  try {
    const engine = hydrateEngine(data.snapshot, data.rules);
    const sp = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
    const gl = new Float32Array(NEURAL_GLOBAL_FEATURES);
    encodeNeuralObservation(engine, data.lastFocusNode, sp, gl, 0, 0);
    const out = await onnxEvaluator.evaluate(1, sp, gl);
    if (!Number.isFinite(out.values[0])) {
      self.postMessage({ type: 'eval', requestId: data.requestId, ok: false, predictedEval: 0 } satisfies AIWorkerResponse);
      return;
    }
    const v = Math.max(-1, Math.min(1, out.values[0]));
    self.postMessage({ type: 'eval', requestId: data.requestId, ok: true, predictedEval: v } satisfies AIWorkerResponse);
  } catch {
    self.postMessage({ type: 'eval', requestId: data.requestId, ok: false, predictedEval: 0 } satisfies AIWorkerResponse);
  }
}

async function handleDecide(data: EngineQuery): Promise<void> {
  if (!onnxEvaluator.isLoaded) {
    self.postMessage({
      type: 'decision',
      requestId: data.requestId,
      action: null,
      predictedEval: 0,
      error: '模型尚未加载完成'
    } satisfies AIWorkerResponse);
    return;
  }
  const tier = getDifficultyTier(data.difficulty ?? DEFAULT_DIFFICULTY_TIER);
  try {
    const engine = hydrateEngine(data.snapshot, data.rules);
    const effectiveTemp = engine.stats.totalSteps < 4 ? tier.openingTemp : tier.temperature;
    const res = await neuralMcts.chooseActionWithEval(
      engine,
      (b, sp, gl) => onnxEvaluator.evaluate(b, sp, gl),
      {
        determinizations: 1,
        simsPerDet: 0,
        temperature: effectiveTemp,
        blunderProb: tier.blunderProb,
        lastToNode: data.lastFocusNode,
        recentMoves: data.recentMoves
      }
    );
    self.postMessage({
      type: 'decision',
      requestId: data.requestId,
      action: res.action,
      predictedEval: res.predictedEval
    } satisfies AIWorkerResponse);
  } catch (err) {
    self.postMessage({
      type: 'decision',
      requestId: data.requestId,
      action: null,
      predictedEval: 0,
      error: err instanceof Error ? err.message : '神经网络推理失败'
    } satisfies AIWorkerResponse);
  }
}

self.onmessage = async (event: MessageEvent<AIWorkerRequest>) => {
  const data = event.data;
  switch (data.type) {
    case 'init_default_model':
      await tryAutoLoadDefaultModel(data.urls ?? DEFAULT_MODEL_URLS);
      return;
    case 'load_model':
      try {
        const info = await onnxEvaluator.loadFromBuffer(data.buffer, data.modelName);
        postModelStatus(true, data.modelName, `${info.backend} ${info.quantLabel}`, null);
      } catch (err) {
        postModelStatus(false, null, null, err instanceof Error ? err.message : '模型加载失败');
      }
      return;
    case 'evaluate':
      await handleEvaluate(data);
      return;
    case 'decide':
      await handleDecide(data);
      return;
  }
};
