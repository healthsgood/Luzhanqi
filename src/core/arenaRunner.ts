import { AIBrainState, createInitialAIBrain } from './aiBrain';
import { ClassicIsmcts } from './classicIsmcts';
import { ActionType, DrawRule, EndReason, GamePhase, PlayerSlot } from './enums';
import { JunqiAI } from './junqiAI';
import { JunqiGameEngine } from './junqiEngine';
import { NeuralEvaluator, NeuralIsmcts } from './neuralIsmcts';
import { GameRulesConfig } from './types';

export type HeuristicTierId = 'beginner' | 'intermediate' | 'peak' | 'classic_mcts';

export interface HeuristicTierPreset {
  id: HeuristicTierId;
  label: string;
  brain: AIBrainState;
  isClassicMcts?: boolean;
}

export function getHeuristicTierPreset(id: HeuristicTierId): HeuristicTierPreset {
  switch (id) {
    case 'beginner':
      return {
        id: 'beginner',
        label: '初级 (Lv.1, skill=0.20)',
        brain: { ...createInitialAIBrain(), skill: 0.2 }
      };
    case 'intermediate':
      return {
        id: 'intermediate',
        label: '中等 (Lv.5, skill=0.55)',
        brain: { ...createInitialAIBrain(), skill: 0.55 }
      };
    case 'peak':
      return {
        id: 'peak',
        label: '最顶尖 (Lv.10, skill=1.00)',
        brain: { ...createInitialAIBrain(), skill: 1.0 }
      };
    case 'classic_mcts':
      return {
        id: 'classic_mcts',
        label: '纯传统MCTS (无Transformer)',
        brain: { ...createInitialAIBrain(), skill: 1.0 },
        isClassicMcts: true
      };
  }
}

export interface ArenaMatchOptions {
  /** Number of games (paired seats: each random deal is played twice swapping first player!) */
  games?: number;
  determinizations?: number;
  simsPerDet?: number;
  /** Optional search budget for the `classic_mcts` opponent tier */
  classicDets?: number;
  classicSims?: number;
  cPuct?: number;
  maxPlies?: number;
  rules?: Partial<GameRulesConfig>;
  seedBase?: number;
  onProgress?: (completed: number, total: number, current: ArenaMatchSummary) => void;
}

export interface ArenaMatchSummary {
  tierId: HeuristicTierId;
  tierLabel: string;
  games: number;
  transformerWins: number;
  heuristicWins: number;
  draws: number;
  winFlag: number;
  winNoMovable: number;
  winStalemate: number;
  drawNoCapture70: number;
  drawStepCap: number;
  drawMutual: number;
  transformerScorePct: number;
  eloDiff: number;
  avgPlies: number;
  elapsedSec: number;
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

/**
 * Runs a fair, paired-board match between a Transformer (ONNX + Zero-Cheating ISMCTS)
 * and a fixed-skill tier of the built-in heuristic AI (`beginner` / `intermediate` / `peak`).
 *
 * Every board deal is played TWICE (swapping Player0/Player1) to cancel out flip/deal luck!
 */
export async function runTransformerVsHeuristicMatch(
  evaluator: NeuralEvaluator,
  tierId: HeuristicTierId,
  options: ArenaMatchOptions = {}
): Promise<ArenaMatchSummary> {
  const preset = getHeuristicTierPreset(tierId);
  const totalGames = Math.max(2, options.games ?? 100);
  const determinizations = Math.max(1, options.determinizations ?? 1);
  const simsPerDet = Math.max(0, options.simsPerDet ?? 0);
  const cPuct = options.cPuct ?? 1.5;
  const maxPlies = options.maxPlies ?? 400;
  const seedBase = options.seedBase ?? 202600;
  const rules: Partial<GameRulesConfig> = {
    drawRule: DrawRule.NoCapture70Steps,
    maxTotalStepsDrawLimit: maxPlies,
    ...options.rules
  };

  const classicDets = Math.max(1, options.classicDets ?? 2);
  const classicSims = Math.max(1, options.classicSims ?? 12);
  const heuristicAI = new JunqiAI();
  const classicMcts = new ClassicIsmcts();
  const neuralMcts = new NeuralIsmcts();

  let transformerWins = 0;
  let heuristicWins = 0;
  let draws = 0;
  let winFlag = 0;
  let winNoMovable = 0;
  let winStalemate = 0;
  let drawNoCapture70 = 0;
  let drawStepCap = 0;
  let drawMutual = 0;
  let totalPlies = 0;
  const startMs = performance.now();

  const buildSummary = (done: number): ArenaMatchSummary => {
    const score = done > 0 ? (transformerWins + 0.5 * draws) / done : 0.5;
    const clamped = Math.min(0.995, Math.max(0.005, score));
    const eloDiff = -400 * Math.log10(1 / clamped - 1);
    return {
      tierId,
      tierLabel: preset.label,
      games: done,
      transformerWins,
      heuristicWins,
      draws,
      winFlag,
      winNoMovable,
      winStalemate,
      drawNoCapture70,
      drawStepCap,
      drawMutual,
      transformerScorePct: score * 100,
      eloDiff,
      avgPlies: done > 0 ? totalPlies / done : 0,
      elapsedSec: (performance.now() - startMs) / 1000
    };
  };

  for (let g = 0; g < totalGames; g++) {
    // Paired deal: games 2k and 2k+1 share the exact same board seed with swapped seats!
    const dealSeed = seedBase + Math.floor(g / 2) * 37;
    const transformerIsP0 = g % 2 === 0;
    const rng = makeSeededRng(seedBase * 13 + g * 97 + 1);

    const engine = new JunqiGameEngine(rules);
    engine.startNewRandomGame(dealSeed);

    const heuristicRecent: string[] = [];
    const transformerRecent: string[] = [];
    let lastFocusNode: number | null = null;
    let plies = 0;

    while (engine.phase === GamePhase.Playing && plies < maxPlies) {
      const isP0Turn = engine.currentTurn === PlayerSlot.Player0;
      const isTransformerTurn = isP0Turn === transformerIsP0;

      if (isTransformerTurn) {
        const res = await neuralMcts.chooseActionWithEval(engine, evaluator, {
          determinizations,
          simsPerDet,
          cPuct,
          temperature: plies < 4 ? 0.25 : 0.0,
          timeBudgetMs: 10_000,
          lastToNode: lastFocusNode,
          recentMoves: transformerRecent,
          rng
        });
        if (!res.action) break;
        if (res.action.type === ActionType.Move) {
          transformerRecent.push(`${res.action.fromNode}->${res.action.toNode}`);
          if (transformerRecent.length > 6) transformerRecent.shift();
        }
        const evt = engine.tryExecuteAction(res.action);
        if (!evt) break;
        lastFocusNode = evt.toNode;
      } else {
        const res = preset.isClassicMcts
          ? classicMcts.chooseActionWithEval(engine, {
              determinizations: classicDets,
              simsPerDet: classicSims,
              brain: preset.brain,
              recentMoves: heuristicRecent,
              lastFocusNode,
              rng
            })
          : heuristicAI.chooseActionWithEval(engine, {
              brain: preset.brain,
              recentMoves: heuristicRecent,
              lastFocusNode,
              rng
            });
        if (!res.action) break;
        if (res.action.type === ActionType.Move) {
          heuristicRecent.push(`${res.action.fromNode}->${res.action.toNode}`);
          if (heuristicRecent.length > 6) heuristicRecent.shift();
        }
        const evt = engine.tryExecuteAction(res.action);
        if (!evt) break;
        lastFocusNode = evt.toNode;
      }
      plies++;
    }

    totalPlies += plies;
    if (engine.phase === GamePhase.Player0Win || engine.phase === GamePhase.Player1Win) {
      const p0Won = engine.phase === GamePhase.Player0Win;
      if (p0Won === transformerIsP0) transformerWins++;
      else heuristicWins++;

      if (engine.endReason === EndReason.FlagCaptured) winFlag++;
      else if (engine.endReason === EndReason.AllMovablePiecesEliminated) winNoMovable++;
      else if (engine.endReason === EndReason.StalemateNoMoves) winStalemate++;
    } else {
      draws++;
      if (engine.endReason === EndReason.DrawNoCapture70) drawNoCapture70++;
      else if (engine.endReason === EndReason.AllMovablePiecesEliminated) drawMutual++;
      else drawStepCap++;
    }

    if (options.onProgress && ((g + 1) % 10 === 0 || g + 1 === totalGames)) {
      options.onProgress(g + 1, totalGames, buildSummary(g + 1));
    }
  }

  return buildSummary(totalGames);
}
