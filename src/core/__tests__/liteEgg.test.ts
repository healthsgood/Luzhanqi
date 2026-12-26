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

const EGG_PATH = path.resolve(process.cwd(), 'public/models/junqi_s5_egg_int4.jzw');

function toArrayBuffer(buf: Buffer): ArrayBuffer {
  const ab = new ArrayBuffer(buf.byteLength);
  new Uint8Array(ab).set(buf);
  return ab;
}

describe('S5 4-bit INT4 Easter-Egg Binary', () => {
  it('loads junqi_s5_egg_int4.jzw (16.8 KB) and plays finite moves with value head', () => {
    if (!fs.existsSync(EGG_PATH)) return;
    const buf = fs.readFileSync(EGG_PATH);
    expect(buf.byteLength).toBeLessThan(20 * 1024);

    const model = new JunqiTransformer(toArrayBuffer(buf));
    expect(model.quantLabel).toBe('INT4');
    expect(model.isLooped).toBe(true);
    expect(model.dModel).toBe(32);
    expect(model.numBlocks).toBe(1);
    expect(model.globalFeatures).toBe(32);
    expect(model.hasDrawHead).toBe(false);

    const engine = new JunqiGameEngine(createDefaultRules());
    engine.startNewRandomGame(4242);
    const sp = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
    const gl = new Float32Array(NEURAL_GLOBAL_FEATURES);

    let steps = 0;
    for (; steps < 20 && engine.phase === GamePhase.Playing; steps++) {
      const legal = engine.getLegalActionsForCurrentTurn();
      if (legal.length === 0) break;
      encodeNeuralObservation(engine, null, sp, gl);
      const out = model.evaluate(1, sp, gl);
      expect(Number.isFinite(out.values[0])).toBe(true);
      expect(out.values[0]).toBeGreaterThanOrEqual(-1.01);
      expect(out.values[0]).toBeLessThanOrEqual(1.01);

      let best = legal[0];
      let bestScore = -Infinity;
      for (const act of legal) {
        const s = out.policyLogits[actionToId(act)];
        if (s > bestScore) {
          bestScore = s;
          best = act;
        }
      }
      expect(engine.tryExecuteAction(best)).not.toBeNull();
    }
    expect(steps).toBeGreaterThanOrEqual(10);
  });
});
