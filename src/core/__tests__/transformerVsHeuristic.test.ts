import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import { DrawRule } from '../enums';
import {
  ArenaMatchSummary,
  HeuristicTierId,
  runTransformerVsHeuristicMatch
} from '../arenaRunner';
import { toFloat16Array, toFloat32Array } from '../float16';
import { JunqiTransformer } from '../junqiTransformer';
import {
  NEURAL_ACTION_SPACE,
  NEURAL_COLS,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_ROWS,
  NEURAL_SPATIAL_CHANNELS
} from '../neuralEncoder';
import { NeuralEvaluator } from '../neuralIsmcts';

const ALL_TIERS: HeuristicTierId[] = ['beginner', 'intermediate', 'peak', 'classic_mcts'];

function padGlobalFeatures(batchSize: number, gl: Float32Array, targetDim: number): Float32Array {
  const srcDim = batchSize > 0 ? Math.floor(gl.length / batchSize) : targetDim;
  if (srcDim === targetDim) return gl;
  const out = new Float32Array(batchSize * targetDim);
  const copyLen = Math.min(srcDim, targetDim);
  for (let b = 0; b < batchSize; b++) {
    out.set(gl.subarray(b * srcDim, b * srcDim + copyLen), b * targetDim);
  }
  return out;
}

async function createNodeOnnxEvaluator(modelPath: string): Promise<{
  evaluator: NeuralEvaluator;
  isFp16: boolean;
  label: string;
  dispose: () => Promise<void>;
}> {
  const buf = fs.readFileSync(modelPath);
  const backendPref = (process.env.TRANSFORMER_BACKEND ?? 'auto').toLowerCase();
  const loopsEnv = process.env.LOOPS ? Math.max(1, Number(process.env.LOOPS)) : null;

  // Prefer pure-TS JunqiTransformer when explicitly requested, when LOOPS is specified,
  // or when loading a v4 looped_transformer ONNX (enables dynamic runtime K from one compact file).
  if (backendPref === 'ts' || loopsEnv !== null || backendPref === 'auto') {
    try {
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      const engine = new JunqiTransformer(ab);
      if (backendPref === 'ts' || loopsEnv !== null || engine.isLooped) {
        if (loopsEnv !== null && engine.isLooped) {
          engine.setLoops(loopsEnv);
        }
        const kTag = engine.isLooped ? ` looped K=${loopsEnv ?? 3}` : '';
        return {
          evaluator: async (batchSize, sp, gl) => engine.evaluate(batchSize, sp, gl),
          isFp16: engine.isFp16,
          label: `TS${kTag} (gl=${engine.globalFeatures})`,
          dispose: async () => {}
        };
      }
    } catch (err) {
      if (backendPref === 'ts' || loopsEnv !== null) {
        throw err;
      }
      // Fall through to onnxruntime-web in auto mode
    }
  }

  const ort = await import('onnxruntime-web');
  const session = await ort.InferenceSession.create(buf, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all'
  });

  let useFp16 = false;
  let glDim = NEURAL_GLOBAL_FEATURES;
  const runOnce = async (batchSize: number, sp: Float32Array, gl: Float32Array) => {
    const glPadded = padGlobalFeatures(batchSize, gl, glDim);
    const spTensor = useFp16
      ? new ort.Tensor('float16', toFloat16Array(sp), [batchSize, NEURAL_SPATIAL_CHANNELS, NEURAL_ROWS, NEURAL_COLS])
      : new ort.Tensor('float32', sp, [batchSize, NEURAL_SPATIAL_CHANNELS, NEURAL_ROWS, NEURAL_COLS]);
    const glTensor = useFp16
      ? new ort.Tensor('float16', toFloat16Array(glPadded), [batchSize, glDim])
      : new ort.Tensor('float32', glPadded, [batchSize, glDim]);
    const out = await session.run({ spatial: spTensor, global_feats: glTensor });
    const rawPol = out.policy_logits ?? Object.values(out)[0];
    const rawVal = out.value ?? Object.values(out)[1];
    return {
      policyLogits: toFloat32Array(rawPol.data),
      values: toFloat32Array(rawVal.data)
    };
  };

  // Auto-detect FP32 vs FP16 and v3 (32) vs v4 (35) global_feats input shape
  let detected = false;
  const candidates: Array<[boolean, number]> = [
    [false, NEURAL_GLOBAL_FEATURES],
    [true, NEURAL_GLOBAL_FEATURES],
    [false, 35],
    [true, 35]
  ];
  for (const [fp16Flag, dim] of candidates) {
    useFp16 = fp16Flag;
    glDim = dim;
    try {
      await runOnce(
        1,
        new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS),
        new Float32Array(dim)
      );
      detected = true;
      break;
    } catch {
      // Try next (dtype, glDim) combination
    }
  }
  if (!detected) {
    await session.release();
    throw new Error(`Unable to probe ONNX input dtype/shape for ${modelPath}`);
  }

  return {
    evaluator: runOnce,
    isFp16: useFp16,
    label: `ORT-WASM (gl=${glDim})`,
    dispose: async () => {
      await session.release();
    }
  };
}

function formatScorecard(modelPath: string, results: ArenaMatchSummary[]): string {
  const lines = [
    '',
    `================ Transformer vs 传统算法 对战成绩单 ================`,
    `模型: ${modelPath}`,
    `| 对手档位                 | 总局数 | TF胜 | 对手胜 | 胜因[旗/无动/困] | 和棋 | 和因[70/上限/双灭] | 得分率  | ELO差  | 均步  | 耗时   |`,
    `| :----------------------- | -----: | ---: | -----: | :--------------- | ---: | :----------------- | ------: | -----: | ----: | -----: |`
  ];
  for (const r of results) {
    const elo = `${r.eloDiff >= 0 ? '+' : ''}${r.eloDiff.toFixed(1)}`;
    const wc = `${r.winFlag}/${r.winNoMovable}/${r.winStalemate}`;
    const dc = `${r.drawNoCapture70}/${r.drawStepCap}/${r.drawMutual}`;
    lines.push(
      `| ${r.tierLabel.padEnd(24)} | ${String(r.games).padStart(6)} | ${String(r.transformerWins).padStart(4)} | ${String(r.heuristicWins).padStart(6)} | ${wc.padEnd(16)} | ${String(r.draws).padStart(4)} | ${dc.padEnd(18)} | ${r.transformerScorePct.toFixed(1).padStart(6)}% | ${elo.padStart(6)} | ${r.avgPlies.toFixed(1).padStart(5)} | ${r.elapsedSec.toFixed(1).padStart(5)}s |`
    );
  }
  lines.push(`====================================================================`, '');
  return lines.join('\n');
}

describe('Transformer vs Heuristic 3-Tier Arena', () => {
  it('ArenaRunner_SmokeTestAcross3TiersWithMockEvaluator', async () => {
    const mockEval: NeuralEvaluator = async (batchSize) => ({
      policyLogits: new Float32Array(batchSize * NEURAL_ACTION_SPACE),
      values: new Float32Array(batchSize)
    });

    for (const tier of ALL_TIERS) {
      const summary = await runTransformerVsHeuristicMatch(mockEval, tier, {
        games: 2,
        determinizations: 1,
        simsPerDet: 0,
        classicDets: 1,
        classicSims: 4,
        maxPlies: 120
      });
      expect(summary.games).toBe(2);
      expect(summary.transformerWins + summary.heuristicWins + summary.draws).toBe(2);
      expect(summary.winFlag + summary.winNoMovable + summary.winStalemate).toBe(
        summary.transformerWins + summary.heuristicWins
      );
      expect(summary.drawNoCapture70 + summary.drawStepCap + summary.drawMutual).toBe(summary.draws);
    }
  });

  const onnxModelPath = process.env.ONNX_MODEL;
  const runIfModel = onnxModelPath ? it : it.skip;

  runIfModel(
    'ONNX_Transformer_Plays100GamesAgainstBeginnerIntermediatePeak',
    async () => {
      expect(onnxModelPath && fs.existsSync(onnxModelPath), `ONNX model not found: ${onnxModelPath}`).toBe(true);

      const games = Math.max(2, Number(process.env.ARENA_GAMES ?? '100'));
      const dets = Math.max(1, Number(process.env.ARENA_DETS ?? '1'));
      const sims = Math.max(0, Number(process.env.ARENA_SIMS ?? '0'));
      const classicDets = Math.max(1, Number(process.env.ARENA_CLASSIC_DETS ?? '2'));
      const classicSims = Math.max(1, Number(process.env.ARENA_CLASSIC_SIMS ?? '12'));
      const drawRuleEnv = (process.env.ARENA_DRAW_RULE ?? '70').toLowerCase();
      const isUnlimited = drawRuleEnv === 'unlimited' || drawRuleEnv === 'none' || drawRuleEnv === 'off';
      const maxPlies = Math.max(100, Number(process.env.ARENA_MAX_PLIES ?? (isUnlimited ? '1000' : '400')));
      const rulesOverride = {
        drawRule: isUnlimited ? DrawRule.Unlimited : DrawRule.NoCapture70Steps,
        maxTotalStepsDrawLimit: maxPlies
      };
      const tierEnv = (process.env.ARENA_TIER ?? 'all').toLowerCase();
      const tiers: HeuristicTierId[] =
        tierEnv === 'all'
          ? ALL_TIERS
          : (tierEnv.split(',').filter((t): t is HeuristicTierId =>
              t === 'beginner' || t === 'intermediate' || t === 'peak' || t === 'classic_mcts'
            ));
      expect(tiers.length).toBeGreaterThan(0);

      const { evaluator, isFp16, label, dispose } = await createNodeOnnxEvaluator(onnxModelPath!);
      const modeTag = sims === 0 ? 'PURE 0-SEARCH INTUITION' : `${dets} det x ${sims} sims ISMCTS`;
      const ruleTag = isUnlimited ? `Unlimited (max=${maxPlies})` : `70-step (max=${maxPlies})`;
      console.log(
        `\n[Arena] Loaded ${onnxModelPath} (${isFp16 ? 'FP16' : 'FP32'}, ${label}) | ${games} paired games/tier | ${modeTag} | rule=${ruleTag} | classic_mcts=${classicDets} det x ${classicSims} sims`
      );

      const summaries: ArenaMatchSummary[] = [];
      try {
        for (const tier of tiers) {
          const res = await runTransformerVsHeuristicMatch(evaluator, tier, {
            games,
            determinizations: dets,
            simsPerDet: sims,
            classicDets,
            classicSims,
            maxPlies,
            rules: rulesOverride,
            onProgress: (done, total, cur) => {
              console.log(
                `  [${cur.tierLabel}] ${done}/${total} -> TF W=${cur.transformerWins} L=${cur.heuristicWins} ` +
                  `[旗=${cur.winFlag}/无动=${cur.winNoMovable}/困=${cur.winStalemate}] ` +
                  `D=${cur.draws} [70=${cur.drawNoCapture70}/上限=${cur.drawStepCap}/双灭=${cur.drawMutual}] ` +
                  `(${cur.transformerScorePct.toFixed(1)}%, ${cur.elapsedSec.toFixed(1)}s)`
              );
            }
          });
          summaries.push(res);
          expect(res.transformerWins + res.heuristicWins + res.draws).toBe(games);
        }
      } finally {
        await dispose();
      }

      console.log(formatScorecard(onnxModelPath!, summaries));
    },
    3_600_000 // Up to 60 min timeout for full 3 x 100 = 300-game ONNX benchmark
  );
});
