import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { GamePhase } from '../enums';
import { JunqiGameEngine } from '../junqiEngine';
import { JunqiTransformer } from '../junqiTransformer';
import {
  actionToId,
  encodeNeuralObservation,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_SPATIAL_CHANNELS
} from '../neuralEncoder';
import { createDefaultRules } from '../types';

const JZW_PATH = path.resolve(process.cwd(), 'public/models/junqi_s4_ultra_u6_1_4x2_1_int8.jzw');
const ONNX_PATH = path.resolve(process.cwd(), 'public/junqi_s4_ultra_u6_1_4x2_1_fp16.onnx');

function toArrayBuffer(buf: Buffer): ArrayBuffer {
  const ab = new ArrayBuffer(buf.byteLength);
  new Uint8Array(ab).set(buf);
  return ab;
}

describe('JZW1 INT8 Binary Weights', () => {
  it('loads U6_1_4x2_1 INT8 .jzw and matches FP16 ONNX reference closely', () => {
    if (!fs.existsSync(JZW_PATH) || !fs.existsSync(ONNX_PATH)) {
      return;
    }
    const jzwBuf = fs.readFileSync(JZW_PATH);
    const onnxBuf = fs.readFileSync(ONNX_PATH);
    const jzwModel = new JunqiTransformer(toArrayBuffer(jzwBuf));
    const onnxModel = new JunqiTransformer(toArrayBuffer(onnxBuf));
    onnxModel.setLoops(2);

    expect(jzwModel.quantLabel).toBe('INT8');
    expect(jzwModel.isLooped).toBe(true);
    expect(jzwModel.globalFeatures).toBe(32);
    expect(jzwModel.hasDrawHead).toBe(false);
    expect(jzwModel.dModel).toBe(32);
    expect(jzwModel.numBlocks).toBe(6);

    let samples = 0;
    let top1Matches = 0;
    let sumCos = 0;
    let sumValErr = 0;

    for (let g = 0; g < 8; g++) {
      const engine = new JunqiGameEngine(createDefaultRules());
      engine.startNewRandomGame(20260 + g * 137);
      for (let step = 0; step < 30 && engine.phase === GamePhase.Playing; step++) {
        const legal = engine.getLegalActionsForCurrentTurn();
        if (legal.length === 0) break;
        const sp = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
        const gl = new Float32Array(NEURAL_GLOBAL_FEATURES);
        encodeNeuralObservation(engine, null, sp, gl);

        const outJzw = jzwModel.evaluate(1, sp, gl);
        const outOnnx = onnxModel.evaluate(1, sp, gl);
        expect(Number.isFinite(outJzw.values[0])).toBe(true);

        let bestJ = -1;
        let bestJv = -Infinity;
        let bestO = -1;
        let bestOv = -Infinity;
        let dot = 0;
        let nj = 0;
        let no = 0;
        for (let i = 0; i < 3600; i++) {
          const a = outJzw.policyLogits[i];
          const b = outOnnx.policyLogits[i];
          dot += a * b;
          nj += a * a;
          no += b * b;
        }
        for (const act of legal) {
          const idx = actionToId(act);
          if (outJzw.policyLogits[idx] > bestJv) {
            bestJv = outJzw.policyLogits[idx];
            bestJ = idx;
          }
          if (outOnnx.policyLogits[idx] > bestOv) {
            bestOv = outOnnx.policyLogits[idx];
            bestO = idx;
          }
        }
        if (bestJ === bestO) top1Matches++;
        sumCos += dot / Math.max(1e-12, Math.sqrt(nj * no));
        sumValErr += Math.abs(outJzw.values[0] - outOnnx.values[0]);
        samples++;

        const chosen = legal.find((a) => actionToId(a) === bestJ);
        if (!chosen || !engine.tryExecuteAction(chosen)) break;
      }
    }

    expect(samples).toBeGreaterThanOrEqual(50);
    const top1Pct = (100 * top1Matches) / samples;
    const meanCos = sumCos / samples;
    const valMae = sumValErr / samples;
    console.log(
      `[JZW Parity] samples=${samples} | size=${(jzwBuf.byteLength / 1024).toFixed(2)} KB | ` +
        `top1=${top1Matches}/${samples} (${top1Pct.toFixed(1)}%) | ` +
        `cos=${meanCos.toFixed(6)} | valMAE=${valMae.toFixed(5)}`
    );
    expect(top1Pct).toBeGreaterThanOrEqual(92);
    expect(meanCos).toBeGreaterThanOrEqual(0.995);
    expect(valMae).toBeLessThanOrEqual(0.03);
  });
});
