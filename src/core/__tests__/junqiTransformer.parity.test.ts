import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CaptureSpecialRule, DrawRule, GamePhase, HeadquartersAttackRule } from '../enums';
import { toFloat16Array, toFloat32Array } from '../float16';
import { JunqiGameEngine } from '../junqiEngine';
import { buildJunqiRelationMatrix, JunqiTransformer } from '../junqiTransformer';
import {
  actionToId,
  encodeNeuralObservation,
  NEURAL_ACTION_SPACE,
  NEURAL_COLS,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_ROWS,
  NEURAL_SPATIAL_CHANNELS
} from '../neuralEncoder';
import { createDefaultRules, GameRulesConfig } from '../types';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function diffStats(a: Float32Array, b: Float32Array): {
  maxAbs: number;
  meanAbs: number;
  cosSim: number;
} {
  let maxAbs = 0;
  let sumAbs = 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxAbs) maxAbs = d;
    sumAbs += d;
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const cosSim = dot / (Math.sqrt(na * nb) + 1e-12);
  return { maxAbs, meanAbs: sumAbs / a.length, cosSim };
}

function argmaxLegal(logits: Float32Array, offset: number, legalIds: number[]): number {
  let bestId = legalIds[0];
  let bestVal = -Infinity;
  for (const id of legalIds) {
    const v = logits[offset + id];
    if (v > bestVal) {
      bestVal = v;
      bestId = id;
    }
  }
  return bestId;
}

describe('JunqiTransformer pure-TS engine parity', () => {
  it('builds a symmetric 60x60 relation matrix covering all 8 relation types', () => {
    const mat = buildJunqiRelationMatrix();
    expect(mat.length).toBe(NEURAL_NODES * NEURAL_NODES);
    const counts = new Array<number>(8).fill(0);
    for (let a = 0; a < NEURAL_NODES; a++) {
      expect(mat[a * NEURAL_NODES + a]).toBe(0);
      for (let b = 0; b < NEURAL_NODES; b++) {
        const ab = mat[a * NEURAL_NODES + b];
        const ba = mat[b * NEURAL_NODES + a];
        expect(ab).toBe(ba);
        expect(ab).toBeGreaterThanOrEqual(0);
        expect(ab).toBeLessThan(8);
        counts[ab]++;
      }
    }
    // Every relation type (self, road, rail-1, straight-rail, engineer-turn, mountain, nearby, far) must exist
    for (let r = 0; r < 8; r++) {
      expect(counts[r]).toBeGreaterThan(0);
    }
    // 60 diagonal self pairs + 4 mountain-blocked ordered pairs: (5,1)-(6,1) and (5,3)-(6,3)
    expect(counts[0]).toBe(60);
    expect(counts[5]).toBe(4);
  });

  const modelPath = resolve(process.cwd(), 'public/junqi_tf_fp16.onnx');
  const itWithModel = existsSync(modelPath) ? it : it.skip;

  itWithModel(
    'matches onnxruntime-web output on random batches, real game states, and full-game argmax moves',
    async () => {
      const buf = readFileSync(modelPath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);

      const loadStart = performance.now();
      const tsModel = new JunqiTransformer(ab);
      const loadMs = performance.now() - loadStart;

      const ort = await import('onnxruntime-web');
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(new Uint8Array(ab), {
        executionProviders: ['cpu'],
        graphOptimizationLevel: 'all'
      });

      const runOrt = async (batchSize: number, sp: Float32Array, gl: Float32Array) => {
        const spTensor = tsModel.isFp16
          ? new ort.Tensor('float16', toFloat16Array(sp), [
              batchSize,
              NEURAL_SPATIAL_CHANNELS,
              NEURAL_ROWS,
              NEURAL_COLS
            ])
          : new ort.Tensor('float32', sp, [
              batchSize,
              NEURAL_SPATIAL_CHANNELS,
              NEURAL_ROWS,
              NEURAL_COLS
            ]);
        const glTensor = tsModel.isFp16
          ? new ort.Tensor('float16', toFloat16Array(gl), [batchSize, NEURAL_GLOBAL_FEATURES])
          : new ort.Tensor('float32', gl, [batchSize, NEURAL_GLOBAL_FEATURES]);
        const out = await session.run({ spatial: spTensor, global_feats: glTensor });
        return {
          policyLogits: toFloat32Array(out.policy_logits.data),
          values: toFloat32Array(out.value.data)
        };
      };

      // 1. Random batch test (batchSize = 1 and batchSize = 4)
      const rng = mulberry32(20261223);
      for (const batchSize of [1, 4]) {
        const sp = new Float32Array(batchSize * NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS);
        const gl = new Float32Array(batchSize * NEURAL_GLOBAL_FEATURES);
        for (let i = 0; i < sp.length; i++) sp[i] = rng() < 0.15 ? 1 : 0;
        for (let i = 0; i < gl.length; i++) gl[i] = rng() * 2 - 1;

        const tsOut = tsModel.evaluate(batchSize, sp, gl);
        const ortOut = await runOrt(batchSize, sp, gl);

        const polStats = diffStats(tsOut.policyLogits, ortOut.policyLogits);
        const valStats = diffStats(tsOut.values, ortOut.values);
        console.log(
          `[Parity Random B=${batchSize}] pol maxAbs=${polStats.maxAbs.toExponential(3)} meanAbs=${polStats.meanAbs.toExponential(3)} cos=${polStats.cosSim.toFixed(7)} | val maxAbs=${valStats.maxAbs.toExponential(3)}`
        );
        expect(polStats.maxAbs).toBeLessThan(0.05);
        expect(polStats.meanAbs).toBeLessThan(0.005);
        expect(polStats.cosSim).toBeGreaterThan(0.99999);
        expect(valStats.maxAbs).toBeLessThan(0.01);
      }

      // 2. Real game states across 4 rule combos (opening, midgame, captures)
      const ruleSets: GameRulesConfig[] = [
        createDefaultRules({
          drawRule: DrawRule.NoCapture70Steps,
          hqAttackRule: HeadquartersAttackRule.ProtectedExceptMineAndFlag,
          mineCaptureRule: CaptureSpecialRule.EngineerOnly,
          flagCaptureRule: CaptureSpecialRule.EngineerOnly
        }),
        createDefaultRules({
          drawRule: DrawRule.Unlimited,
          hqAttackRule: HeadquartersAttackRule.AllowAttack,
          mineCaptureRule: CaptureSpecialRule.SmallestMovable,
          flagCaptureRule: CaptureSpecialRule.SmallestMovable
        }),
        createDefaultRules({
          drawRule: DrawRule.NoCapture70Steps,
          hqAttackRule: HeadquartersAttackRule.AllowAttack,
          mineCaptureRule: CaptureSpecialRule.EngineerOnly,
          flagCaptureRule: CaptureSpecialRule.SmallestMovable
        }),
        createDefaultRules({
          drawRule: DrawRule.Unlimited,
          hqAttackRule: HeadquartersAttackRule.ProtectedExceptMineAndFlag,
          mineCaptureRule: CaptureSpecialRule.SmallestMovable,
          flagCaptureRule: CaptureSpecialRule.EngineerOnly
        })
      ];

      let totalStates = 0;
      let exactTop1Matches = 0;
      let worstPolMaxAbs = 0;
      let worstPolMeanAbs = 0;
      let worstValMaxAbs = 0;
      const sp = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS);
      const gl = new Float32Array(NEURAL_GLOBAL_FEATURES);

      for (let rs = 0; rs < ruleSets.length; rs++) {
        const engine = new JunqiGameEngine(ruleSets[rs]);
        engine.startNewRandomGame(1000 + rs * 137);
        let lastTo: number | null = null;

        for (let step = 0; step < 35 && engine.phase === GamePhase.Playing; step++) {
          const legal = engine.getLegalActionsForCurrentTurn();
          if (legal.length === 0) break;
          const legalIds = legal.map(actionToId);
          encodeNeuralObservation(engine, lastTo, sp, gl);

          const tsOut = tsModel.evaluate(1, sp, gl);
          const ortOut = await runOrt(1, sp, gl);

          const ps = diffStats(tsOut.policyLogits, ortOut.policyLogits);
          const vs = Math.abs(tsOut.values[0] - ortOut.values[0]);
          if (ps.maxAbs > worstPolMaxAbs) worstPolMaxAbs = ps.maxAbs;
          if (ps.meanAbs > worstPolMeanAbs) worstPolMeanAbs = ps.meanAbs;
          if (vs > worstValMaxAbs) worstValMaxAbs = vs;

          const tsBest = argmaxLegal(tsOut.policyLogits, 0, legalIds);
          const ortBest = argmaxLegal(ortOut.policyLogits, 0, legalIds);
          if (tsBest === ortBest) {
            exactTop1Matches++;
          } else {
            const ortGap = ortOut.policyLogits[ortBest] - ortOut.policyLogits[tsBest];
            // Any argmax flip across FP16 ORT vs FP32 TS must be a tiny near-tie within FP16 noise.
            expect(ortGap).toBeLessThan(0.05);
          }
          totalStates++;

          // Drive the game forward using the pure-TS model's greedy move!
          const chosen = legal[legalIds.indexOf(tsBest)];
          const evt = engine.tryExecuteAction(chosen);
          if (!evt) break;
          lastTo = evt.toNode;
        }
      }

      console.log(
        `[Parity RealGames] arch=${tsModel.numBlocks}L d=${tsModel.dModel} H=${tsModel.numHeads} ffn=${tsModel.ffnHidden} load=${loadMs.toFixed(1)}ms | states=${totalStates} top1Match=${exactTop1Matches}/${totalStates} | worstPolMax=${worstPolMaxAbs.toExponential(3)} worstPolMean=${worstPolMeanAbs.toExponential(3)} worstValMax=${worstValMaxAbs.toExponential(3)}`
      );

      expect(totalStates).toBeGreaterThanOrEqual(40);
      expect(worstPolMaxAbs).toBeLessThan(0.05);
      expect(worstPolMeanAbs).toBeLessThan(0.005);
      expect(worstValMaxAbs).toBeLessThan(0.01);
      expect(exactTop1Matches / totalStates).toBeGreaterThanOrEqual(0.95);

      // 3. Latency benchmark (warmup + 30 passes)
      for (let i = 0; i < 5; i++) tsModel.evaluate(1, sp, gl);
      const t0 = performance.now();
      for (let i = 0; i < 30; i++) tsModel.evaluate(1, sp, gl);
      const tsAvgMs = (performance.now() - t0) / 30;

      const t1 = performance.now();
      for (let i = 0; i < 30; i++) await runOrt(1, sp, gl);
      const ortAvgMs = (performance.now() - t1) / 30;
      console.log(`[Latency B=1] Pure-TS=${tsAvgMs.toFixed(2)}ms | ORT-CPU=${ortAvgMs.toFixed(2)}ms`);

      await session.release();
    },
    30_000
  );
});
