import type * as OrtModule from 'onnxruntime-web/webgpu';
import { toFloat16Array, toFloat32Array } from '../core/float16';
import {
  NEURAL_ACTION_SPACE,
  NEURAL_COLS,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_ROWS,
  NEURAL_SPATIAL_CHANNELS
} from '../core/neuralEncoder';
import { NeuralEvalOutput } from '../core/neuralIsmcts';

export class OnnxNeuralEvaluator {
  private ort: typeof OrtModule | null = null;
  private session: OrtModule.InferenceSession | null = null;
  private useFp16Input = false;
  public modelName = '';
  public backend = '';

  async loadFromBuffer(buffer: ArrayBuffer, modelName: string): Promise<{ backend: string; isFp16: boolean }> {
    await this.dispose();

    // Lazy-load onnxruntime-web/webgpu ONLY when an .onnx model is actually loaded (zero overhead otherwise!)
    const ort = this.ort ?? (await import('onnxruntime-web/webgpu'));
    this.ort = ort;

    // Single-threaded WASM works cleanly across all browsers/PWAs without COOP/COEP headers
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const bytes = new Uint8Array(buffer);
    let session: OrtModule.InferenceSession | null = null;
    let chosenBackend = 'WASM';

    const candidates: Array<{ ep: string; label: string }> = [
      { ep: 'webgpu', label: 'WebGPU' },
      { ep: 'wasm', label: 'WASM' }
    ];

    let lastErr: unknown = null;
    for (const c of candidates) {
      try {
        session = await ort.InferenceSession.create(bytes, {
          executionProviders: [c.ep],
          graphOptimizationLevel: 'all'
        });
        chosenBackend = c.label;
        break;
      } catch (err) {
        lastErr = err;
      }
    }

    if (!session) {
      throw lastErr instanceof Error ? lastErr : new Error('无法初始化 ONNX 推理引擎');
    }

    this.session = session;
    this.modelName = modelName;
    this.backend = chosenBackend;

    // Auto-detect whether this ONNX model expects float16 or float32 inputs
    this.useFp16Input = false;
    try {
      await this.evaluate(
        1,
        new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS),
        new Float32Array(NEURAL_GLOBAL_FEATURES)
      );
    } catch {
      this.useFp16Input = true;
      await this.evaluate(
        1,
        new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS),
        new Float32Array(NEURAL_GLOBAL_FEATURES)
      );
    }

    return { backend: this.backend, isFp16: this.useFp16Input };
  }

  get isLoaded(): boolean {
    return this.session !== null;
  }

  async evaluate(
    batchSize: number,
    spatial: Float32Array,
    globalFeats: Float32Array
  ): Promise<NeuralEvalOutput> {
    if (!this.session || !this.ort) {
      throw new Error('ONNX session not loaded');
    }
    const ort = this.ort;

    const spTensor = this.useFp16Input
      ? new ort.Tensor('float16', toFloat16Array(spatial), [
          batchSize,
          NEURAL_SPATIAL_CHANNELS,
          NEURAL_ROWS,
          NEURAL_COLS
        ])
      : new ort.Tensor('float32', spatial, [
          batchSize,
          NEURAL_SPATIAL_CHANNELS,
          NEURAL_ROWS,
          NEURAL_COLS
        ]);

    const glTensor = this.useFp16Input
      ? new ort.Tensor('float16', toFloat16Array(globalFeats), [batchSize, NEURAL_GLOBAL_FEATURES])
      : new ort.Tensor('float32', globalFeats, [batchSize, NEURAL_GLOBAL_FEATURES]);

    const results = await this.session.run({
      spatial: spTensor,
      global_feats: glTensor
    });
    const rawPol = results.policy_logits ?? Object.values(results)[0];
    const rawVal = results.value ?? Object.values(results)[1];

    const policyLogits = toFloat32Array(rawPol.data);
    const values = toFloat32Array(rawVal.data);

    if (policyLogits.length < batchSize * NEURAL_ACTION_SPACE || values.length < batchSize) {
      throw new Error(`ONNX 输出维度不匹配: pol=${policyLogits.length}, val=${values.length}`);
    }

    return { policyLogits, values };
  }

  async dispose(): Promise<void> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // ignore release errors
      }
      this.session = null;
    }
    this.modelName = '';
    this.backend = '';
  }
}
