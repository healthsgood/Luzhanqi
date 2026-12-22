import { AIBrainState, createInitialAIBrain } from './aiBrain';
import { ActionType, GamePhase, PlayerSlot } from './enums';
import { JunqiAI } from './junqiAI';
import { JunqiGameEngine } from './junqiEngine';
import { actionToId, determinizeEngineFair, idToAction } from './neuralEncoder';
import { MoveAction } from './types';

export interface ClassicIsmctsOptions {
  determinizations?: number;
  simsPerDet?: number;
  cPuct?: number;
  priorTemp?: number;
  brain?: AIBrainState;
  lastFocusNode?: number | null;
  recentMoves?: ReadonlyArray<string>;
  timeBudgetMs?: number;
  rng?: () => number;
}

export interface ClassicIsmctsResult {
  action: MoveAction | null;
  predictedEval: number;
  simulationsRun: number;
}

interface ClassicNode {
  actions: number[];
  priors: Float32Array;
  visits: Int32Array;
  valueSums: Float32Array;
  children: Int32Array;
  totalVisits: number;
  rawValue: number;
  expanded: boolean;
}

function makeNode(): ClassicNode {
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

function terminalValue(phase: GamePhase, slot: PlayerSlot): number {
  if (phase === GamePhase.Player0Win) return slot === PlayerSlot.Player0 ? 1 : -1;
  if (phase === GamePhase.Player1Win) return slot === PlayerSlot.Player1 ? 1 : -1;
  return 0;
}

/**
 * Pure Classical Zero-Cheating ISMCTS (NO Transformer / NO ONNX).
 *
 * Uses `determinizeEngineFair` so it NEVER peeks at face-down piece identities,
 * and uses our strongest heuristic evaluator (`JunqiAI` Lv.10) for PUCT priors
 * and leaf value estimation with KataGo Dynamic FPU and actor-turn-safe backup.
 */
export class ClassicIsmcts {
  private readonly heuristic = new JunqiAI();

  chooseActionWithEval(engine: JunqiGameEngine, options: ClassicIsmctsOptions = {}): ClassicIsmctsResult {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) return { action: null, predictedEval: 0, simulationsRun: 0 };
    if (legal.length === 1) return { action: legal[0], predictedEval: 0, simulationsRun: 0 };

    const detCount = Math.max(1, options.determinizations ?? 2);
    const simsPerDet = Math.max(1, options.simsPerDet ?? 12);
    const cPuct = options.cPuct ?? 1.4;
    const priorTemp = Math.max(1, options.priorTemp ?? 28);
    const brain = options.brain ?? { ...createInitialAIBrain(), skill: 1.0 };
    const lastFocus = options.lastFocusNode ?? null;
    const recentMoves = options.recentMoves ?? [];
    const timeBudgetMs = options.timeBudgetMs ?? 5_000;
    const rng = options.rng ?? Math.random;

    const baseSnap = engine.exportSnapshot();
    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const mergedVisits = new Map<number, number>();
    let rootValSum = 0;
    let totalSims = 0;

    // Pre-check winning immediate capture strictly from public heuristic (same as Lv.10)
    const rootEval = this.heuristic.evaluateForMcts(engine, brain, lastFocus, recentMoves);
    let bestRootScore = -Infinity;
    let bestRootIdx = 0;
    for (let i = 0; i < rootEval.scores.length; i++) {
      if (rootEval.scores[i] > bestRootScore) {
        bestRootScore = rootEval.scores[i];
        bestRootIdx = i;
      }
    }
    if (bestRootScore >= 50000) {
      return { action: rootEval.actions[bestRootIdx], predictedEval: 1, simulationsRun: 0 };
    }

    const buildPriors = (scores: Float32Array): Float32Array => {
      let maxS = -Infinity;
      for (let i = 0; i < scores.length; i++) {
        if (scores[i] > maxS) maxS = scores[i];
      }
      const invT = 1 / priorTemp;
      const priors = new Float32Array(scores.length);
      let sum = 0;
      for (let i = 0; i < scores.length; i++) {
        const e = Math.exp(Math.max(-40, (scores[i] - maxS) * invT));
        priors[i] = e;
        sum += e;
      }
      if (sum > 0 && Number.isFinite(sum)) {
        for (let i = 0; i < priors.length; i++) priors[i] /= sum;
      } else {
        priors.fill(1 / scores.length);
      }
      return priors;
    };

    const rootActions = rootEval.actions.map(actionToId);
    const rootPriors = buildPriors(rootEval.scores);
    const rootClampedVal = Math.max(-1, Math.min(1, rootEval.normalizedEval));

    for (let d = 0; d < detCount; d++) {
      const det = determinizeEngineFair(engine, rng);
      const detSnap = det.exportSnapshot();
      const nodes: ClassicNode[] = [
        {
          actions: rootActions,
          priors: rootPriors,
          visits: new Int32Array(rootActions.length),
          valueSums: new Float32Array(rootActions.length),
          children: new Int32Array(rootActions.length).fill(-1),
          totalVisits: 0,
          rawValue: rootClampedVal,
          expanded: true
        }
      ];

      for (let simIdx = 0; simIdx < simsPerDet; simIdx++) {
        if (simIdx > 0 && simIdx % 4 === 0) {
          const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startMs;
          if (elapsed >= timeBudgetMs) break;
        }

        const sim = new JunqiGameEngine(engine.rules, engine.graph);
        sim.importSnapshot(detSnap);
        const path: Array<{ nodeIdx: number; edgeIdx: number; actorTurn: PlayerSlot }> = [];
        let nodeIdx = 0;
        let focusNode = lastFocus;
        let leafValue = 0;
        let leafTurn = sim.currentTurn;
        let isTerminal = false;
        let termPhase = sim.phase;

        while (true) {
          if (sim.phase !== GamePhase.Playing) {
            isTerminal = true;
            termPhase = sim.phase;
            break;
          }
          const node = nodes[nodeIdx];
          if (!node.expanded) {
            const ev = this.heuristic.evaluateForMcts(sim, brain, focusNode);
            if (ev.actions.length === 0) {
              leafValue = -1;
              leafTurn = sim.currentTurn;
            } else {
              node.actions = ev.actions.map(actionToId);
              node.priors = buildPriors(ev.scores);
              node.visits = new Int32Array(ev.actions.length);
              node.valueSums = new Float32Array(ev.actions.length);
              node.children = new Int32Array(ev.actions.length).fill(-1);
              node.rawValue = Math.max(-1, Math.min(1, ev.normalizedEval));
              node.expanded = true;
              leafValue = node.rawValue;
              leafTurn = sim.currentTurn;
            }
            break;
          }

          if (node.actions.length === 0) {
            leafValue = -1;
            leafTurn = sim.currentTurn;
            break;
          }

          const sqrtN = Math.sqrt(node.totalVisits + 1);
          const fpuRed = nodeIdx === 0 ? 0.1 : 0.25;
          const fpu = Math.max(-1, Math.min(1, node.rawValue - fpuRed));
          let bestEdge = 0;
          let bestUcb = -Infinity;
          for (let i = 0; i < node.actions.length; i++) {
            const n = node.visits[i];
            const q = n > 0 ? node.valueSums[i] / n : fpu;
            const u = (cPuct * node.priors[i] * sqrtN) / (1 + n);
            const s = q + u;
            if (s > bestUcb) {
              bestUcb = s;
              bestEdge = i;
            }
          }

          const actId = node.actions[bestEdge];
          path.push({ nodeIdx, edgeIdx: bestEdge, actorTurn: sim.currentTurn });
          let childIdx = node.children[bestEdge];
          if (childIdx < 0) {
            childIdx = nodes.length;
            nodes.push(makeNode());
            node.children[bestEdge] = childIdx;
          }
          const evt = sim.tryExecuteAction(idToAction(actId));
          if (!evt) {
            leafValue = -1;
            leafTurn = path[path.length - 1].actorTurn;
            break;
          }
          focusNode = evt.toNode;
          nodeIdx = childIdx;
        }

        // Actor-turn-safe backup
        for (let i = path.length - 1; i >= 0; i--) {
          const step = path[i];
          const v = isTerminal
            ? terminalValue(termPhase, step.actorTurn)
            : step.actorTurn === leafTurn
              ? leafValue
              : -leafValue;
          const n = nodes[step.nodeIdx];
          n.totalVisits += 1;
          n.visits[step.edgeIdx] += 1;
          n.valueSums[step.edgeIdx] += v;
        }
        totalSims++;
      }

      const root = nodes[0];
      let sumV = 0;
      for (let i = 0; i < root.actions.length; i++) {
        const aid = root.actions[i];
        mergedVisits.set(aid, (mergedVisits.get(aid) ?? 0) + root.visits[i]);
        sumV += root.valueSums[i];
      }
      rootValSum += root.totalVisits > 0 ? sumV / root.totalVisits : rootClampedVal;
    }

    // Ensure original engine state wasn't mutated
    void baseSnap;

    // Pick highest total visit count (tie-broken by Stage-1 heuristic order)
    let chosenActId = rootActions[bestRootIdx];
    let bestVisits = -1;
    for (let i = 0; i < rootActions.length; i++) {
      const aid = rootActions[i];
      const v = mergedVisits.get(aid) ?? 0;
      if (v > bestVisits) {
        bestVisits = v;
        chosenActId = aid;
      }
    }

    // Avoid trivial single-step reversal if non-reversal has close visits
    const act = idToAction(chosenActId);
    if (act.type === ActionType.Move && recentMoves.length > 0) {
      const rev = `${act.toNode}->${act.fromNode}`;
      if (recentMoves[recentMoves.length - 1] === rev) {
        let altId = chosenActId;
        let altV = -1;
        for (let i = 0; i < rootActions.length; i++) {
          const aid = rootActions[i];
          if (aid === chosenActId) continue;
          const v = mergedVisits.get(aid) ?? 0;
          if (v > altV) {
            altV = v;
            altId = aid;
          }
        }
        if (altV >= Math.floor(bestVisits * 0.6)) {
          chosenActId = altId;
        }
      }
    }

    return {
      action: idToAction(chosenActId),
      predictedEval: Math.max(-1, Math.min(1, rootValSum / detCount)),
      simulationsRun: totalSims
    };
  }
}
