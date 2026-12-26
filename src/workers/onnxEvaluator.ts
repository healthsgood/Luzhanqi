import { JunqiTransformer } from '../core/junqiTransformer';
import { NeuralEvalOutput } from '../core/neuralIsmcts';

/**
 * Lightweight zero-dependency evaluator wrapper used by the AI Web Worker.
 * Runs Junqi-Zero's Graph-Biased Transformer directly in pure TypeScript (~10 KB, zero WASM).
 */
export class OnnxNeuralEvaluator {
  private model: JunqiTransformer | null = null;
  public modelName = '';
  public backend = '';

  async loadFromBuffer(
    buffer: ArrayBuffer,
    modelName: string
  ): Promise<{ backend: string; isFp16: boolean; quantLabel: string }> {
    await this.dispose();

    const model = new JunqiTransformer(buffer);
    this.model = model;
    this.modelName = modelName;
    this.backend = 'JS';

    return { backend: this.backend, isFp16: model.isFp16, quantLabel: model.quantLabel };
  }

  get isLoaded(): boolean {
    return this.model !== null;
  }

  async evaluate(
    batchSize: number,
    spatial: Float32Array,
    globalFeats: Float32Array
  ): Promise<NeuralEvalOutput> {
    if (!this.model) {
      throw new Error('ONNX model not loaded');
    }
    return this.model.evaluate(batchSize, spatial, globalFeats);
  }

  async dispose(): Promise<void> {
    this.model = null;
    this.modelName = '';
    this.backend = '';
  }
}
