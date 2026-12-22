import { BoardGraph } from './boardGraph';
import {
  ActionType,
  CaptureSpecialRule,
  DrawRule,
  EdgeType,
  HeadquartersAttackRule,
  NodeType,
  oppositeSide,
  PieceRank,
  Side
} from './enums';
import { JunqiGameEngine } from './junqiEngine';
import { flipAction, MoveAction, moveAction, Piece } from './types';

export const NEURAL_ROWS = BoardGraph.ROWS; // 12
export const NEURAL_COLS = BoardGraph.COLS; // 5
export const NEURAL_NODES = BoardGraph.NODE_COUNT; // 60
export const NEURAL_ACTION_SPACE = NEURAL_NODES * NEURAL_NODES; // 3600
export const NEURAL_SPATIAL_CHANNELS = 34;
export const NEURAL_GLOBAL_FEATURES = 32;

const STANDARD_COUNTS: ReadonlyArray<number> = [
  1, // Flag = 0
  3, // Landmine = 1
  2, // Bomb = 2
  3, // Engineer = 3
  3, // Platoon = 4
  3, // Company = 5
  2, // Battalion = 6
  2, // Regiment = 7
  2, // Brigade = 8
  2, // Division = 9
  1, // Corps = 10
  1 // Commander = 11
];

let cachedRailwayMask: Uint8Array | null = null;

function getRailwayNodeMask(graph: BoardGraph): Uint8Array {
  if (cachedRailwayMask) return cachedRailwayMask;
  const mask = new Uint8Array(NEURAL_NODES);
  for (let i = 0; i < NEURAL_NODES; i++) {
    if (graph.nodes[i].edges.some((e) => e.type === EdgeType.Railway)) {
      mask[i] = 1;
    }
  }
  cachedRailwayMask = mask;
  return mask;
}

export function actionToId(action: MoveAction): number {
  if (action.type === ActionType.Flip) {
    return action.fromNode * NEURAL_NODES + action.fromNode;
  }
  return action.fromNode * NEURAL_NODES + action.toNode;
}

export function idToAction(actionId: number): MoveAction {
  const from = Math.floor(actionId / NEURAL_NODES);
  const to = actionId % NEURAL_NODES;
  return from === to ? flipAction(from) : moveAction(from, to);
}

/**
 * 1:1 exact TypeScript mirror of `junqi-zero/rust/src/engine.rs::encode_observation`.
 * Strictly zero-cheating: never inspects individual unrevealed piece identities!
 */
export function encodeNeuralObservation(
  engine: JunqiGameEngine,
  lastToNode: number | null,
  spatialOut: Float32Array,
  globalOut: Float32Array,
  spatialOffset = 0,
  globalOffset = 0
): void {
  const spStride = NEURAL_SPATIAL_CHANNELS * NEURAL_NODES;
  spatialOut.fill(0, spatialOffset, spatialOffset + spStride);
  globalOut.fill(0, globalOffset, globalOffset + NEURAL_GLOBAL_FEATURES);

  const graph = engine.graph;
  const railMask = getRailwayNodeMask(graph);
  const mySide = engine.getSideForPlayer(engine.currentTurn);
  const enemySide = oppositeSide(mySide);

  // Aggregate alive-but-hidden counts (mathematically identical to STANDARD_COUNTS - dead - revealed)
  const myHiddenByRank = new Int32Array(12);
  const enemyHiddenByRank = new Int32Array(12);
  let unrevealedCount = 0;

  for (let idx = 0; idx < NEURAL_NODES; idx++) {
    const nt = graph.nodes[idx].type;
    if (nt === NodeType.Camp) {
      spatialOut[spatialOffset + 26 * NEURAL_NODES + idx] = 1;
    } else if (nt === NodeType.Headquarters) {
      spatialOut[spatialOffset + 27 * NEURAL_NODES + idx] = 1;
    }
    if (railMask[idx] === 1) {
      spatialOut[spatialOffset + 28 * NEURAL_NODES + idx] = 1;
    }

    const p = engine.getPieceAt(idx);
    if (!p || !p.isAlive) {
      spatialOut[spatialOffset + 25 * NEURAL_NODES + idx] = 1;
      continue;
    }

    if (!p.isRevealed) {
      unrevealedCount++;
      spatialOut[spatialOffset + 24 * NEURAL_NODES + idx] = 1;
      if (mySide !== Side.None) {
        if (p.side === mySide) myHiddenByRank[p.rank]++;
        else if (p.side === enemySide) enemyHiddenByRank[p.rank]++;
      }
      continue;
    }

    if (p.side === mySide) {
      spatialOut[spatialOffset + p.rank * NEURAL_NODES + idx] = 1;
      if (engine.canPieceCaptureSpecial(p, engine.rules.mineCaptureRule)) {
        spatialOut[spatialOffset + 29 * NEURAL_NODES + idx] = 1;
      }
      if (p.rank !== PieceRank.Bomb && engine.canPieceCaptureSpecial(p, engine.rules.flagCaptureRule)) {
        spatialOut[spatialOffset + 30 * NEURAL_NODES + idx] = 1;
      }
    } else if (p.side === enemySide) {
      spatialOut[spatialOffset + (12 + p.rank) * NEURAL_NODES + idx] = 1;
      if (engine.canPieceCaptureSpecial(p, engine.rules.mineCaptureRule)) {
        spatialOut[spatialOffset + 31 * NEURAL_NODES + idx] = 1;
      }
      if (p.rank !== PieceRank.Bomb && engine.canPieceCaptureSpecial(p, engine.rules.flagCaptureRule)) {
        spatialOut[spatialOffset + 32 * NEURAL_NODES + idx] = 1;
      }
    }
  }

  if (lastToNode !== null && lastToNode >= 0 && lastToNode < NEURAL_NODES) {
    spatialOut[spatialOffset + 33 * NEURAL_NODES + lastToNode] = 1;
  }

  // Global rule-conditioning + fair card-counting features (exact match with Rust engine!)
  const draw70 = engine.rules.drawRule === DrawRule.NoCapture70Steps;
  globalOut[globalOffset + 0] = mySide !== Side.None ? 1 : 0;
  globalOut[globalOffset + 1] = engine.rules.mineCaptureRule === CaptureSpecialRule.SmallestMovable ? 1 : 0;
  globalOut[globalOffset + 2] = engine.rules.flagCaptureRule === CaptureSpecialRule.SmallestMovable ? 1 : 0;
  globalOut[globalOffset + 3] = engine.rules.hqAttackRule === HeadquartersAttackRule.AllowAttack ? 1 : 0;
  globalOut[globalOffset + 4] = draw70 ? 1 : 0;
  globalOut[globalOffset + 5] = Math.min(1, engine.stats.stepsSinceLastCapture / (draw70 ? 70 : 300));
  globalOut[globalOffset + 6] = Math.min(1, engine.stats.totalSteps / 400);
  globalOut[globalOffset + 7] = unrevealedCount / 50;

  if (mySide !== Side.None) {
    for (let r = 0; r < 12; r++) {
      const denom = STANDARD_COUNTS[r];
      globalOut[globalOffset + 8 + r] = myHiddenByRank[r] / denom;
      globalOut[globalOffset + 20 + r] = enemyHiddenByRank[r] / denom;
    }
  } else {
    for (let r = 0; r < 12; r++) {
      globalOut[globalOffset + 8 + r] = 1;
      globalOut[globalOffset + 20 + r] = 1;
    }
  }
}

/**
 * Strictly zero-cheating determinization:
 * Collects the multiset of alive unrevealed pieces and shuffles them randomly across the unrevealed slots
 * so ISMCTS NEVER sees which specific face-down tile holds which piece!
 */
export function determinizeEngineFair(engine: JunqiGameEngine, rng: () => number = Math.random): JunqiGameEngine {
  const snap = engine.exportSnapshot();
  const unrevealedSlots: number[] = [];
  const hiddenPool: Array<{ side: Side; rank: PieceRank; id: number }> = [];

  for (let i = 0; i < NEURAL_NODES; i++) {
    const p = snap.board[i];
    if (p && p.isAlive && !p.isRevealed) {
      unrevealedSlots.push(i);
      hiddenPool.push({ side: p.side, rank: p.rank, id: p.id });
    }
  }

  // Canonical sort before shuffling so the determinized world is strictly invariant
  // to the original hidden-piece permutation (zero information leakage even via RNG order!)
  hiddenPool.sort((a, b) => a.side - b.side || a.rank - b.rank || a.id - b.id);

  // Fisher-Yates shuffle of hidden pool
  for (let i = hiddenPool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = hiddenPool[i];
    hiddenPool[i] = hiddenPool[j];
    hiddenPool[j] = tmp;
  }

  const nextBoard: (Piece | null)[] = snap.board.slice();
  for (let k = 0; k < unrevealedSlots.length; k++) {
    const slot = unrevealedSlots[k];
    const hp = hiddenPool[k];
    nextBoard[slot] = {
      id: hp.id,
      side: hp.side,
      rank: hp.rank,
      isRevealed: false,
      isAlive: true,
      nodeIndex: slot
    };
  }

  const det = new JunqiGameEngine(engine.rules, engine.graph);
  det.importSnapshot({
    ...snap,
    board: nextBoard
  });
  return det;
}
