import { GamePhase, PlayerSlot } from './enums';
import { JunqiGameEngine } from './junqiEngine';
import {
  actionToId,
  determinizeEngineFair,
  encodeNeuralObservation,
  idToAction,
  NEURAL_ACTION_SPACE,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_SPATIAL_CHANNELS
} from './neuralEncoder';
import { MoveAction } from './types';

export interface NeuralEvalOutput {
  /** Flat [batchSize * 3600] policy logits */
  policyLogits: Float32Array;
  /** Flat [batchSize] scalar values in [-1, +1] */
  values: Float32Array;
}

export type NeuralEvaluator = (
  batchSize: number,
  spatial: Float32Array,
  globalFeats: Float32Array
) => Promise<NeuralEvalOutput>;

export interface NeuralIsmctsOptions {
  determinizations?: number;
  /** 0 = pure single-pass Transformer intuition (zero MCTS search!); >=1 = batched ISMCTS */
  simsPerDet?: number;
  cPuct?: number;
  temperature?: number;
  /** Optional random-move slip probability (0..1) in 0-search mode for approachable lower tiers */
  blunderProb?: number;
  timeBudgetMs?: number;
  lastToNode?: number | null;
  /** Optional recent move strings ("from->to") to gently dampen sterile 2-ply A<->B reversals in 0-search argmax */
  recentMoves?: string[];
  rng?: () => number;
}

export interface NeuralIsmctsResult {
  action: MoveAction | null;
  predictedEval: number;
  simulationsRun: number;
}

interface MctsNode {
  actions: number[]; // actionId 0..3599
  priors: Float32Array;
  visits: Int32Array;
  valueSums: Float32Array;
  children: Int32Array; // -1 if unallocated
  totalVisits: number;
  rawValue: number;
  expanded: boolean;
}

function createEmptyNode(): MctsNode {
  return {
    actions: [],
    priors: new Float32Array(0),
    visits: new Int32Array(0),
    valueSums: new Float32Array(0),
    children: new Int32Array(0),
    totalVisits: 0,
    rawValue: 0,
    expanded: false
  };
}

function terminalValue(phase: GamePhase, perspectiveSlot: PlayerSlot): number {
  if (phase === GamePhase.Player0Win) return perspectiveSlot === PlayerSlot.Player0 ? 1 : -1;
  if (phase === GamePhase.Player1Win) return perspectiveSlot === PlayerSlot.Player1 ? 1 : -1;
  return 0;
}

class SingleDetTree {
  private readonly nodes: MctsNode[] = [createEmptyNode()];
  private readonly rootEngine: JunqiGameEngine;
  private readonly rootLastToNode: number | null;
  private readonly cPuct: number;
  private pendingPath: Array<{ nodeIdx: number; edgeIdx: number; actorTurn: PlayerSlot }> = [];
  private pendingLeafEngine: JunqiGameEngine | null = null;

  constructor(rootEngine: JunqiGameEngine, rootLastToNode: number | null, cPuct: number) {
    this.rootEngine = rootEngine;
    this.rootLastToNode = rootLastToNode;
    this.cPuct = cPuct;
  }

  selectLeaf(
    spatialBuf: Float32Array,
    globalBuf: Float32Array,
    spatialOffset: number,
    globalOffset: number
  ): boolean {
    this.pendingPath.length = 0;
    this.pendingLeafEngine = null;

    const sim = new JunqiGameEngine(this.rootEngine.rules, this.rootEngine.graph);
    sim.importSnapshot(this.rootEngine.exportSnapshot());
    let lastTo = this.rootLastToNode;
    let nodeIdx = 0;

    while (true) {
      if (sim.phase !== GamePhase.Playing) {
        this.backupTerminal(sim.phase);
        return false;
      }

      const node = this.nodes[nodeIdx];
      if (!node.expanded) {
        encodeNeuralObservation(sim, lastTo, spatialBuf, globalBuf, spatialOffset, globalOffset);
        this.pendingLeafEngine = sim;
        return true;
      }

      if (node.actions.length === 0) {
        this.backupLeafValue(-1, sim.currentTurn);
        return false;
      }

      const sqrtN = Math.sqrt(node.totalVisits + 1);
      // KataGo Dynamic FPU: relative to node.rawValue so leading positions still explore captures/flips!
      const fpuReduction = nodeIdx === 0 ? 0.10 : 0.25;
      const fpu = Math.max(-1, Math.min(1, node.rawValue - fpuReduction));
      let bestEdge = 0;
      let bestScore = -Infinity;

      for (let i = 0; i < node.actions.length; i++) {
        const n = node.visits[i];
        const q = n > 0 ? node.valueSums[i] / n : fpu;
        const u = (this.cPuct * node.priors[i] * sqrtN) / (1 + n);
        const s = q + u;
        if (s > bestScore) {
          bestScore = s;
          bestEdge = i;
        }
      }

      const actId = node.actions[bestEdge];
      const actorTurn = sim.currentTurn;
      this.pendingPath.push({ nodeIdx, edgeIdx: bestEdge, actorTurn });

      let nextNodeIdx = node.children[bestEdge];
      if (nextNodeIdx < 0) {
        nextNodeIdx = this.nodes.length;
        this.nodes.push(createEmptyNode());
        node.children[bestEdge] = nextNodeIdx;
      }

      const act = idToAction(actId);
      const evt = sim.tryExecuteAction(act);
      if (!evt) {
        this.backupLeafValue(-1, actorTurn);
        return false;
      }
      lastTo = evt.toNode;
      nodeIdx = nextNodeIdx;
    }
  }

  expandAndBackup(logits: Float32Array, logitOffset: number, value: number): void {
    const leafEngine = this.pendingLeafEngine;
    this.pendingLeafEngine = null;
    if (!leafEngine) return;

    let leafIdx = 0;
    if (this.pendingPath.length > 0) {
      const last = this.pendingPath[this.pendingPath.length - 1];
      leafIdx = this.nodes[last.nodeIdx].children[last.edgeIdx];
    }

    const legal = leafEngine.getLegalActionsForCurrentTurn();
    const node = this.nodes[leafIdx];
    if (legal.length === 0) {
      node.expanded = true;
      this.backupLeafValue(-1, leafEngine.currentTurn);
      return;
    }

    const actionIds = new Array<number>(legal.length);
    let maxLogit = -Infinity;
    for (let i = 0; i < legal.length; i++) {
      const id = actionToId(legal[i]);
      actionIds[i] = id;
      const l = logits[logitOffset + id];
      if (l > maxLogit) maxLogit = l;
    }

    const priors = new Float32Array(legal.length);
    let sum = 0;
    for (let i = 0; i < legal.length; i++) {
      const e = Math.exp(logits[logitOffset + actionIds[i]] - maxLogit);
      priors[i] = e;
      sum += e;
    }
    if (sum > 0 && Number.isFinite(sum)) {
      for (let i = 0; i < legal.length; i++) priors[i] /= sum;
    } else {
      const u = 1 / legal.length;
      priors.fill(u);
    }

    const clampedV = Math.max(-1, Math.min(1, Number.isFinite(value) ? value : 0));
    node.actions = actionIds;
    node.priors = priors;
    node.visits = new Int32Array(legal.length);
    node.valueSums = new Float32Array(legal.length);
    node.children = new Int32Array(legal.length).fill(-1);
    node.rawValue = clampedV;
    node.expanded = true;

    this.backupLeafValue(clampedV, leafEngine.currentTurn);
  }

  getRootSummary(): { actions: number[]; visits: Int32Array; meanValue: number } {
    const root = this.nodes[0];
    let valSum = 0;
    for (let i = 0; i < root.valueSums.length; i++) valSum += root.valueSums[i];
    const meanValue = root.totalVisits > 0 ? valSum / root.totalVisits : 0;
    return { actions: root.actions, visits: root.visits, meanValue };
  }

  private backupTerminal(phase: GamePhase): void {
    for (let i = this.pendingPath.length - 1; i >= 0; i--) {
      const step = this.pendingPath[i];
      const v = terminalValue(phase, step.actorTurn);
      const node = this.nodes[step.nodeIdx];
      node.totalVisits += 1;
      node.visits[step.edgeIdx] += 1;
      node.valueSums[step.edgeIdx] += v;
    }
  }

  private backupLeafValue(leafValue: number, leafTurn: PlayerSlot): void {
    for (let i = this.pendingPath.length - 1; i >= 0; i--) {
      const step = this.pendingPath[i];
      const v = step.actorTurn === leafTurn ? leafValue : -leafValue;
      const node = this.nodes[step.nodeIdx];
      node.totalVisits += 1;
      node.visits[step.edgeIdx] += 1;
      node.valueSums[step.edgeIdx] += v;
    }
  }
}

/**
 * Browser-side Zero-Cheating Batched Root-Determinized ISMCTS.
 * Strictly obeys all active GameRulesConfig toggles and masks illegal moves at every node!
 */
export class NeuralIsmcts {
  async chooseActionWithEval(
    engine: JunqiGameEngine,
    evaluator: NeuralEvaluator,
    options: NeuralIsmctsOptions = {}
  ): Promise<NeuralIsmctsResult> {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) {
      return { action: null, predictedEval: 0, simulationsRun: 0 };
    }
    if (legal.length === 1) {
      return { action: legal[0], predictedEval: 0, simulationsRun: 0 };
    }

    const detCount = Math.max(1, options.determinizations ?? 4);
    const simsPerDet = Math.max(0, options.simsPerDet ?? 16);
    const cPuct = options.cPuct ?? 1.5;
    const temperature = options.temperature ?? 0;
    const timeBudgetMs = options.timeBudgetMs ?? 320;
    const lastToNode = options.lastToNode ?? null;
    const rng = options.rng ?? Math.random;

    // Pure 0-search single-pass Transformer intuition mode (System 1: 1 forward pass, ~10ms!)
    if (simsPerDet === 0) {
      const spBuf = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
      const glBuf = new Float32Array(NEURAL_GLOBAL_FEATURES);
      encodeNeuralObservation(engine, lastToNode, spBuf, glBuf, 0, 0);
      const evalOut = await evaluator(1, spBuf, glBuf);
      const logits = evalOut.policyLogits;
      const rawVal = evalOut.values[0];
      const predictedEval = Math.max(-1, Math.min(1, Number.isFinite(rawVal) ? rawVal : 0));

      // Gentle reversal dampening if the player's last move was B->A (prevents sterile A<->B argmax loops)
      const penalizedIds = new Set<number>();
      if (options.recentMoves && options.recentMoves.length > 0 && legal.length > 1) {
        const tail = options.recentMoves.slice(-2);
        for (const mv of tail) {
          const parts = mv.split('->');
          if (parts.length === 2) {
            const pf = Number(parts[0]);
            const pt = Number(parts[1]);
            if (Number.isInteger(pf) && Number.isInteger(pt) && pf !== pt) {
              penalizedIds.add(pt * NEURAL_NODES + pf);
            }
          }
        }
      }

      const scores = new Float32Array(legal.length);
      let maxScore = -Infinity;
      let bestIdx = 0;
      for (let i = 0; i < legal.length; i++) {
        const id = actionToId(legal[i]);
        let sc = logits[id];
        if (!Number.isFinite(sc)) sc = -1e6;
        if (penalizedIds.has(id)) sc -= 2.0;
        scores[i] = sc;
        if (sc > maxScore) {
          maxScore = sc;
          bestIdx = i;
        }
      }

      let chosenIdx = bestIdx;
      const blunderProb = Math.max(0, Math.min(1, options.blunderProb ?? 0));
      if (blunderProb > 0 && legal.length > 1 && rng() < blunderProb) {
        chosenIdx = Math.min(legal.length - 1, Math.floor(rng() * legal.length));
      } else if (temperature > 0.05) {
        const invT = 1 / temperature;
        const probs = new Float32Array(legal.length);
        let sum = 0;
        for (let i = 0; i < legal.length; i++) {
          const e = Math.exp(Math.max(-40, (scores[i] - maxScore) * invT));
          probs[i] = e;
          sum += e;
        }
        if (sum > 0 && Number.isFinite(sum)) {
          let r = rng() * sum;
          for (let i = 0; i < probs.length; i++) {
            r -= probs[i];
            if (r <= 0) {
              chosenIdx = i;
              break;
            }
          }
        }
      }

      return {
        action: legal[chosenIdx],
        predictedEval,
        simulationsRun: 0
      };
    }

    const trees: SingleDetTree[] = [];
    for (let d = 0; d < detCount; d++) {
      const detEngine = determinizeEngineFair(engine, rng);
      trees.push(new SingleDetTree(detEngine, lastToNode, cPuct));
    }

    const spStride = NEURAL_SPATIAL_CHANNELS * NEURAL_NODES;
    const spatialBatch = new Float32Array(detCount * spStride);
    const globalBatch = new Float32Array(detCount * NEURAL_GLOBAL_FEATURES);
    const pendingTrees: number[] = [];

    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let totalWaves = 0;

    // Wave 0 expands the root across all determinizations; waves 1..simsPerDet perform child simulations
    for (let wave = 0; wave <= simsPerDet; wave++) {
      if (wave > 1) {
        const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startMs;
        if (elapsed >= timeBudgetMs) break;
      }

      pendingTrees.length = 0;
      for (let d = 0; d < detCount; d++) {
        const batchIdx = pendingTrees.length;
        const needsEval = trees[d].selectLeaf(
          spatialBatch,
          globalBatch,
          batchIdx * spStride,
          batchIdx * NEURAL_GLOBAL_FEATURES
        );
        if (needsEval) {
          pendingTrees.push(d);
        }
      }

      if (pendingTrees.length > 0) {
        const b = pendingTrees.length;
        const spView = b === detCount ? spatialBatch : spatialBatch.subarray(0, b * spStride);
        const glView = b === detCount ? globalBatch : globalBatch.subarray(0, b * NEURAL_GLOBAL_FEATURES);
        const evalOut = await evaluator(b, spView, glView);

        const polStride = b > 0 ? Math.floor(evalOut.policyLogits.length / b) : NEURAL_ACTION_SPACE;
        for (let k = 0; k < b; k++) {
          trees[pendingTrees[k]].expandAndBackup(
            evalOut.policyLogits,
            k * polStride,
            evalOut.values[k]
          );
        }
      }
      totalWaves++;
    }

    // Aggregate root visit counts across all fair determinizations
    const base = trees[0].getRootSummary();
    if (base.actions.length === 0) {
      return { action: legal[0], predictedEval: 0, simulationsRun: totalWaves * detCount };
    }

    const mergedVisits = new Float32Array(base.actions.length);
    let valSum = 0;
    for (let d = 0; d < detCount; d++) {
      const s = trees[d].getRootSummary();
      valSum += s.meanValue;
      if (s.actions.length === base.actions.length) {
        for (let i = 0; i < s.actions.length; i++) {
          mergedVisits[i] += s.visits[i];
        }
      }
    }

    let chosenIdx = 0;
    if (temperature <= 0.05) {
      let bestV = -1;
      for (let i = 0; i < mergedVisits.length; i++) {
        if (mergedVisits[i] > bestV) {
          bestV = mergedVisits[i];
          chosenIdx = i;
        }
      }
    } else {
      let sumW = 0;
      const weights = new Float32Array(mergedVisits.length);
      for (let i = 0; i < mergedVisits.length; i++) {
        const w = Math.pow(Math.max(0.01, mergedVisits[i]), 1 / temperature);
        weights[i] = w;
        sumW += w;
      }
      let r = rng() * sumW;
      for (let i = 0; i < weights.length; i++) {
        r -= weights[i];
        if (r <= 0) {
          chosenIdx = i;
          break;
        }
      }
    }

    return {
      action: idToAction(base.actions[chosenIdx]),
      predictedEval: Math.max(-1, Math.min(1, valSum / detCount)),
      simulationsRun: Math.max(0, totalWaves - 1) * detCount
    };
  }
}
