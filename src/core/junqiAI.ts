import { AIBrainState, AISearchParams, createInitialAIBrain, deriveSearchParams, sanitizeAIBrain } from './aiBrain';
import { BoardGraph } from './boardGraph';
import { resolveCombat } from './combatResolver';
import {
  ActionType,
  CombatOutcome,
  GamePhase,
  HeadquartersAttackRule,
  isMovableRank,
  NodeType,
  oppositeSide,
  PieceRank,
  PlayerSlot,
  Side
} from './enums';
import { JunqiGameEngine } from './junqiEngine';
import { MoveAction, Piece } from './types';

export interface AIDecisionContext {
  brain?: AIBrainState;
  /** Recent AI moves as `${from}->${to}` to prevent robotic back-and-forth oscillation */
  recentMoves?: ReadonlyArray<string>;
  /** Last focal node of combat/movement for natural human attention continuity */
  lastFocusNode?: number | null;
  /** Optional deterministic RNG for testing & reproducibility */
  rng?: () => number;
}

export interface AIDecisionResult {
  action: MoveAction | null;
  /** Normalized board evaluation estimate in [-1, +1] for online TD-Leaf learning */
  predictedEval: number;
}

function basePieceValue(rank: PieceRank): number {
  switch (rank) {
    case PieceRank.Flag: return 1200;
    case PieceRank.Commander: return 122;
    case PieceRank.Corps: return 100;
    case PieceRank.Division: return 82;
    case PieceRank.Brigade: return 64;
    case PieceRank.Regiment: return 50;
    case PieceRank.Battalion: return 38;
    case PieceRank.Company: return 28;
    case PieceRank.Platoon: return 20;
    case PieceRank.Engineer: return 70;
    case PieceRank.Bomb: return 88;
    case PieceRank.Landmine: return 44;
    default: return 0;
  }
}

interface BeliefIntel {
  myRevealedMovable: number;
  myAliveMovable: number;
  enemyAliveMovable: number;
  enemyRevealedFlagNode: number;
  enemyMinesLeft: number;
  myMinesLeft: number;
  myEngineersLeft: number;
  enemyEngineersLeft: number;
  unrevealedCount: number;
  revealedEnemies: Piece[];
  revealedFriendlies: Piece[];
  /** Highest enemy soldier rank still alive (revealed OR potentially hidden!) -> Dynamic Rank Counting */
  maxEnemyAliveSoldierRank: PieceRank;
  /** Highest friendly soldier rank still alive -> Symmetric Dynamic Rank Counting */
  maxMyAliveSoldierRank: PieceRank;
  /** Exact probability [0..1] that a random hidden piece is an enemy Bomb or big officer (>= Brigade) */
  hiddenEnemyDangerProb: number;
  /** Exact probability [0..1] that a random hidden piece belongs to mySide */
  hiddenFriendlyProb: number;
  /** Static normalized evaluation [-1, +1] for TD learning */
  normalizedEval: number;
}

interface ActionStaticScore {
  action: MoveAction;
  /** Score BEFORE Stage-1 crude post-move threat approximation */
  baseScore: number;
  /** Stage-1 post-move threat penalty (used at Depth 1 & for beam ordering, replaced by exact lookahead at Depth >= 2) */
  postThreatPenalty: number;
  /** Combined Stage-1 ordering score */
  orderScore: number;
}

interface ImmediateThreatSummary {
  fatalLoss: boolean;
  worstLoss: number;
  bestReply: MoveAction | null;
}

export class JunqiAI {
  chooseActionWithEval(engine: JunqiGameEngine, ctx: AIDecisionContext = {}): AIDecisionResult {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) return { action: null, predictedEval: 0 };

    const brain = ctx.brain ? sanitizeAIBrain(ctx.brain) : createInitialAIBrain();
    const params = deriveSearchParams(brain.skill);
    const rng = ctx.rng ?? Math.random;
    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

    const mySlot = engine.currentTurn;
    const myWinPhase = mySlot === PlayerSlot.Player0 ? GamePhase.Player0Win : GamePhase.Player1Win;
    const enemyWinPhase = mySlot === PlayerSlot.Player0 ? GamePhase.Player1Win : GamePhase.Player0Win;
    const mySide = engine.getSideForPlayer(mySlot);
    const enemySide = oppositeSide(mySide);
    const intel = this.collectBeliefIntel(engine, mySide, enemySide);
    const recentSet = new Set(ctx.recentMoves ?? []);

    // Baseline opponent threat on the CURRENT board (so Flip actions never ignore an existing fatal Flag/officer threat!)
    const baselineThreat =
      mySide !== Side.None
        ? this.scanImmediateEnemyThreats(engine, mySide, enemySide, intel.myAliveMovable, intel.enemyAliveMovable)
        : { fatalLoss: false, worstLoss: 0, bestReply: null };

    // If opponent has an immediate fatal attack (Flag capture or last-movable elimination), collect its path nodes
    // so blocking/escaping moves are guaranteed to enter the Stage-2 lookahead beam!
    const fatalBlockNodes = new Set<number>();
    if (baselineThreat.fatalLoss && baselineThreat.bestReply) {
      const threatAtt = engine.getPieceAt(baselineThreat.bestReply.fromNode);
      if (threatAtt) {
        const threatPath = engine.graph.findPath(
          baselineThreat.bestReply.fromNode,
          baselineThreat.bestReply.toNode,
          threatAtt.rank === PieceRank.Engineer,
          (idx) => {
            const occ = engine.getPieceAt(idx);
            return occ !== null && occ.isAlive;
          }
        );
        if (threatPath) {
          for (let k = 1; k < threatPath.length - 1; k++) {
            fatalBlockNodes.add(threatPath[k]);
          }
        }
      }
    }

    // Stage 1: Score all legal moves with unified belief-state + learned weights
    const scored: ActionStaticScore[] = [];
    for (const action of legal) {
      const evalRes = this.evaluateAction(
        engine,
        action,
        brain,
        params,
        mySide,
        enemySide,
        intel,
        recentSet,
        ctx.lastFocusNode ?? null,
        baselineThreat,
        fatalBlockNodes,
        rng
      );
      scored.push(evalRes);
    }
    scored.sort((a, b) => b.orderScore - a.orderScore);

    // Immediate winning capture (e.g. exposed Flag) is always played deterministically
    if (scored[0].orderScore >= 50000) {
      return { action: scored[0].action, predictedEval: 1 };
    }

    // Stage 2: Depth 2 & Depth 3 search over Top-K beam with strict time budget cap (<= 80ms)
    const beamCount = Math.min(params.beamWidth, scored.length);
    const candidates: Array<{ action: MoveAction; score: number }> = [];

    for (let i = 0; i < beamCount; i++) {
      const item = scored[i];
      if (params.searchDepth >= 2 && i > 0) {
        const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startMs;
        if (elapsed >= params.timeBudgetMs) {
          // Stop expanding rather than mixing unsearched Depth-1 scores into Depth-2/3 rankings!
          break;
        }
      }

      let finalScore: number;
      if (params.searchDepth >= 2) {
        if (item.action.type === ActionType.Move && item.orderScore > -500) {
          // Replace Stage-1 crude postThreatPenalty with exact Depth 2/3 lookahead!
          finalScore =
            item.baseScore +
            this.evaluateLookahead(
              engine,
              item.action,
              brain,
              params,
              mySide,
              enemySide,
              myWinPhase,
              enemyWinPhase,
              intel.normalizedEval,
              params.searchDepth >= 3
            );
        } else if (item.action.type === ActionType.Flip) {
          // A Flip leaves existing board threats intact -> apply the EXACT same threat scale as Move lookahead!
          const flipThreatPenalty = baselineThreat.fatalLoss
            ? 50000
            : baselineThreat.worstLoss * params.threatAwareness * brain.weights.threatCaution;
          finalScore = item.baseScore - flipThreatPenalty;
        } else {
          finalScore = item.orderScore;
        }
      } else {
        finalScore = item.orderScore;
      }

      candidates.push({ action: item.action, score: finalScore });
    }

    candidates.sort((a, b) => b.score - a.score);

    // Always play a verified winning line deterministically
    if (candidates[0].score >= 50000) {
      return { action: candidates[0].action, predictedEval: 1 };
    }

    // Stage 3: Human-like Softmax temperature sampling among top close candidates
    const chosen = this.sampleSoftmax(candidates, params.softmaxTemp, rng);
    return { action: chosen, predictedEval: intel.normalizedEval };
  }

  /** Backward-compatible convenience wrapper */
  chooseAction(engine: JunqiGameEngine, brain?: AIBrainState): MoveAction | null {
    return this.chooseActionWithEval(engine, { brain }).action;
  }

  /**
   * Fast, deterministic, strictly zero-cheating Stage-1 heuristic evaluation for Classic ISMCTS.
   * Reuses the exact same belief-state intel & combat scoring without RNG jitter or nested lookahead.
   */
  evaluateForMcts(
    engine: JunqiGameEngine,
    brain: AIBrainState,
    lastFocusNode: number | null = null,
    recentMoves: ReadonlyArray<string> = []
  ): { actions: MoveAction[]; scores: Float32Array; normalizedEval: number } {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) {
      return { actions: [], scores: new Float32Array(0), normalizedEval: -1 };
    }
    const cleanBrain = sanitizeAIBrain(brain);
    const params = deriveSearchParams(cleanBrain.skill);
    const mySide = engine.getSideForPlayer(engine.currentTurn);
    const enemySide = oppositeSide(mySide);
    const intel = this.collectBeliefIntel(engine, mySide, enemySide);
    const recentSet = new Set(recentMoves);
    const baselineThreat =
      mySide !== Side.None
        ? this.scanImmediateEnemyThreats(engine, mySide, enemySide, intel.myAliveMovable, intel.enemyAliveMovable)
        : { fatalLoss: false, worstLoss: 0, bestReply: null };
    const fatalBlockNodes = new Set<number>();
    const deterministicRng = () => 0.5;

    const scores = new Float32Array(legal.length);
    for (let i = 0; i < legal.length; i++) {
      scores[i] = this.evaluateAction(
        engine,
        legal[i],
        cleanBrain,
        params,
        mySide,
        enemySide,
        intel,
        recentSet,
        lastFocusNode,
        baselineThreat,
        fatalBlockNodes,
        deterministicRng
      ).orderScore;
    }
    return { actions: legal, scores, normalizedEval: intel.normalizedEval };
  }

  /**
   * Fair card-counting belief state: NEVER inspects any individual hidden node's side or rank.
   * Only aggregates global alive totals (which any player can compute from Standard Deck minus captured pieces).
   */
  private collectBeliefIntel(engine: JunqiGameEngine, mySide: Side, enemySide: Side): BeliefIntel {
    let myRevealedMovable = 0;
    let myAliveMovable = 0;
    let enemyAliveMovable = 0;
    let enemyRevealedFlagNode = -1;
    let unrevealedCount = 0;
    let myAliveHiddenCount = 0;
    let enemyHiddenDangerCount = 0;
    let enemyMinesLeft = 0;
    let myMinesLeft = 0;
    let myEngineersLeft = 0;
    let enemyEngineersLeft = 0;
    let maxEnemyAliveSoldierRank = PieceRank.Engineer;
    let maxMyAliveSoldierRank = PieceRank.Engineer;
    let myMaterial = 0;
    let enemyMaterial = 0;

    const revealedEnemies: Piece[] = [];
    const revealedFriendlies: Piece[] = [];

    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (!p || !p.isAlive) continue;

      if (p.side === mySide) {
        myMaterial += basePieceValue(p.rank);
        if (isMovableRank(p.rank)) myAliveMovable++;
        if (p.rank === PieceRank.Landmine) myMinesLeft++;
        if (p.rank === PieceRank.Engineer) myEngineersLeft++;
        if (p.rank >= PieceRank.Engineer && p.rank <= PieceRank.Commander && p.rank > maxMyAliveSoldierRank) {
          maxMyAliveSoldierRank = p.rank;
        }
      } else if (p.side === enemySide) {
        enemyMaterial += basePieceValue(p.rank);
        if (isMovableRank(p.rank)) enemyAliveMovable++;
        if (p.rank === PieceRank.Landmine) enemyMinesLeft++;
        if (p.rank === PieceRank.Engineer) enemyEngineersLeft++;
        if (p.rank >= PieceRank.Engineer && p.rank <= PieceRank.Commander && p.rank > maxEnemyAliveSoldierRank) {
          maxEnemyAliveSoldierRank = p.rank;
        }
      }

      if (!p.isRevealed) {
        unrevealedCount++;
        // Aggregate pool statistics only (mathematically identical to Standard Deck minus dead & revealed pieces)
        if (p.side === mySide) myAliveHiddenCount++;
        if (p.side === enemySide && (p.rank === PieceRank.Bomb || p.rank >= PieceRank.Brigade)) {
          enemyHiddenDangerCount++;
        }
        continue;
      }

      if (p.side === mySide) {
        revealedFriendlies.push(p);
        if (isMovableRank(p.rank)) myRevealedMovable++;
      } else if (p.side === enemySide) {
        revealedEnemies.push(p);
        if (p.rank === PieceRank.Flag) enemyRevealedFlagNode = i;
      }
    }

    const hiddenEnemyDangerProb = unrevealedCount > 0 ? enemyHiddenDangerCount / unrevealedCount : 0;
    const hiddenFriendlyProb = unrevealedCount > 0 ? myAliveHiddenCount / unrevealedCount : 0;
    const totalMat = Math.max(1, myMaterial + enemyMaterial);
    const normalizedEval = Math.max(-1, Math.min(1, ((myMaterial - enemyMaterial) / totalMat) * 2.5));

    return {
      myRevealedMovable,
      myAliveMovable,
      enemyAliveMovable,
      enemyRevealedFlagNode,
      enemyMinesLeft,
      myMinesLeft,
      myEngineersLeft,
      enemyEngineersLeft,
      unrevealedCount,
      revealedEnemies,
      revealedFriendlies,
      maxEnemyAliveSoldierRank,
      maxMyAliveSoldierRank,
      hiddenEnemyDangerProb,
      hiddenFriendlyProb,
      normalizedEval
    };
  }

  private evaluateAction(
    engine: JunqiGameEngine,
    action: MoveAction,
    brain: AIBrainState,
    params: AISearchParams,
    mySide: Side,
    enemySide: Side,
    intel: BeliefIntel,
    recentSet: Set<string>,
    lastFocusNode: number | null,
    baselineThreat: ImmediateThreatSummary,
    fatalBlockNodes: Set<number>,
    rng: () => number
  ): ActionStaticScore {
    const w = brain.weights;
    const opp = brain.opponent;

    // 1. Flip evaluation using fair remaining-pool belief probabilities
    if (action.type === ActionType.Flip) {
      const jitter = (rng() - 0.5) * 1.4;
      if (mySide === Side.None) {
        const s = 22 + jitter;
        return { action, baseScore: s, postThreatPenalty: 0, orderScore: s };
      }

      let baseScore = (intel.myRevealedMovable <= 2 ? 32 : 17) * w.flipBoldness + jitter;
      if (intel.unrevealedCount > 28) baseScore += 8;

      // Belief-weighted flip quality: favorable if remaining hidden pool has more of our pieces
      const poolBias = (intel.hiddenFriendlyProb - 0.5) * 24 * params.beliefPrecision;
      baseScore += poolBias;

      // Risk check: flipping right next to a revealed big enemy or our own valuable exposed piece
      const adjEnemyBig = this.countAdjacentBigPieces(engine, action.fromNode, intel.revealedEnemies);
      const adjMyBig = this.countAdjacentBigPieces(engine, action.fromNode, intel.revealedFriendlies);
      baseScore -= adjEnemyBig * 9 * params.threatAwareness;
      baseScore -= adjMyBig * (intel.hiddenEnemyDangerProb * 28) * params.beliefPrecision * w.threatCaution;

      // Mild preference for mid/front-line nodes over exposing back-rank HQ early
      const r = BoardGraph.getRow(action.fromNode);
      if (r === 1 || r === 2 || r === 9 || r === 10) baseScore += 2.5;

      // Subtle human attention continuity
      if (lastFocusNode !== null && this.manhattanDist(action.fromNode, lastFocusNode) <= 2) {
        baseScore += 2.5 * w.attentionBias;
      }

      // Even at Depth 1, if our Flag is in immediate danger, don't prefer a blind Flip over saving it!
      const postThreatPenalty = baselineThreat.fatalLoss
        ? 50000
        : baselineThreat.worstLoss * 0.45 * params.threatAwareness * w.threatCaution;
      return {
        action,
        baseScore,
        postThreatPenalty,
        orderScore: baseScore - postThreatPenalty
      };
    }

    // 2. Move / Capture evaluation
    const attacker = engine.getPieceAt(action.fromNode);
    const defender = engine.getPieceAt(action.toNode);
    if (!attacker) {
      return { action, baseScore: -9999, postThreatPenalty: 0, orderScore: -9999 };
    }

    const targetNode = engine.graph.nodes[action.toNode];
    const fromNode = engine.graph.nodes[action.fromNode];
    const isSafeCamp = targetNode.type === NodeType.Camp;
    const wasInCamp = fromNode.type === NodeType.Camp;
    const isProtectedHq =
      targetNode.type === NodeType.Headquarters &&
      engine.rules.hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag;
    const wasProtectedHq =
      fromNode.type === NodeType.Headquarters &&
      engine.rules.hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag;

    const canClearMine = engine.canPieceCaptureSpecial(attacker, engine.rules.mineCaptureRule);
    const canCaptureFlag = engine.canPieceCaptureSpecial(attacker, engine.rules.flagCaptureRule);

    const attVal = this.effectiveValue(
      attacker.rank,
      intel.enemyMinesLeft,
      intel.myEngineersLeft,
      intel.maxEnemyAliveSoldierRank,
      canClearMine,
      w
    );

    let baseScore = (rng() - 0.5) * 0.4;
    let postThreatPenalty = 0;

    // Anti-repetition penalty (eliminates robotic back-and-forth shuffling!)
    const moveKey = `${action.fromNode}->${action.toNode}`;
    const revKey = `${action.toNode}->${action.fromNode}`;
    if (recentSet.has(moveKey) || recentSet.has(revKey)) {
      baseScore -= 36;
    }

    // Human attention continuity: subtle natural pull toward the active battlefront
    if (lastFocusNode !== null && this.manhattanDist(action.fromNode, lastFocusNode) <= 2) {
      baseScore += 3.2 * w.attentionBias;
    }

    // Escape bonus if attacker is currently threatened where it stands
    if (!wasInCamp && !wasProtectedHq) {
      const threatNow = this.worstThreatAgainst(engine, action.fromNode, attacker.rank, attVal, intel.revealedEnemies, -1);
      if (threatNow > 0) {
        baseScore += threatNow * 0.78 * params.threatAwareness * w.threatCaution;
      }
    }

    // Camp strategic bonus (adapts to opponent's camp/bomb aggression)
    if (isSafeCamp) {
      const highValBonus =
        attacker.rank >= PieceRank.Division || canClearMine ? 15 : 5;
      baseScore += (16 + highValBonus) * w.campSafety * (1 + opp.bombAggression * 0.2);
    } else if (wasInCamp && (!defender || !defender.isAlive)) {
      baseScore -= 11 * w.campSafety;
    }

    // Combat outcome
    if (defender && defender.isAlive) {
      const outcome = resolveCombat(attacker, defender, canClearMine, canCaptureFlag, intel.enemyMinesLeft);
      const defCanClearMine = engine.canPieceCaptureSpecial(defender, engine.rules.mineCaptureRule);
      const defVal = this.effectiveValue(
        defender.rank,
        intel.myMinesLeft,
        intel.enemyEngineersLeft,
        intel.maxMyAliveSoldierRank,
        defCanClearMine,
        w
      );

      // Check if this combat eliminates our ONLY movable piece (instant loss unless enemy also loses its last!)
      const attackerDies = outcome === CombatOutcome.DefenderWins || outcome === CombatOutcome.BothDestroyed;
      if (attackerDies && intel.myAliveMovable <= 1) {
        const defenderIsMovable = isMovableRank(defender.rank);
        const enemyAlsoOut = outcome === CombatOutcome.BothDestroyed && defenderIsMovable && intel.enemyAliveMovable <= 1;
        if (!enemyAlsoOut) {
          return { action, baseScore: -90000, postThreatPenalty: 0, orderScore: -90000 };
        }
      }

      if (outcome === CombatOutcome.AttackerWins) {
        if (defender.rank === PieceRank.Flag) {
          return { action, baseScore: 100000, postThreatPenalty: 0, orderScore: 100000 };
        }
        // Eliminating enemy's last movable piece wins immediately!
        if (isMovableRank(defender.rank) && intel.enemyAliveMovable <= 1) {
          return { action, baseScore: 95000, postThreatPenalty: 0, orderScore: 95000 };
        }

        baseScore += 78 + defVal * 1.18;
        if (defender.rank === PieceRank.Landmine) {
          baseScore += 58 * w.mineHunt;
          if (intel.enemyMinesLeft === 1) baseScore += 50 * w.flagRush;
        }
        // Hunting the opponent's last surviving mine-clearer when we still have mines is huge!
        if (defCanClearMine && intel.enemyEngineersLeft <= 1 && intel.myMinesLeft > 0) {
          baseScore += 48 * w.engineerPriority;
        }
        // Bonus if capturing the exact enemy piece currently threatening our Flag!
        if (baselineThreat.fatalLoss && baselineThreat.bestReply && baselineThreat.bestReply.fromNode === action.toNode) {
          baseScore += 25000;
        }

        // Post-capture exposure check (don't blindly take a guarded bait with our Commander!)
        if (!isSafeCamp && !isProtectedHq) {
          const remainingEnemies = intel.revealedEnemies.filter((e) => e.id !== defender.id);
          const postThreat = this.worstThreatAgainst(
            engine,
            action.toNode,
            attacker.rank,
            attVal,
            remainingEnemies,
            action.fromNode
          );
          if (postThreat > 0) {
            postThreatPenalty = postThreat * 0.85 * params.threatAwareness * w.threatCaution;
          }
        }
      } else if (outcome === CombatOutcome.BothDestroyed) {
        // Eliminating enemy's last movable piece while we still have movable pieces wins immediately!
        if (isMovableRank(defender.rank) && intel.enemyAliveMovable <= 1 && intel.myAliveMovable > 1) {
          return { action, baseScore: 95000, postThreatPenalty: 0, orderScore: 95000 };
        }

        if (attacker.rank === PieceRank.Bomb) {
          // Dynamic top-piece check: bombing the enemy's current strongest living officer is huge!
          const isEnemyTopOfficer =
            defender.rank >= PieceRank.Division ||
            (defender.rank >= PieceRank.Brigade && defender.rank >= intel.maxMyAliveSoldierRank);
          if (isEnemyTopOfficer) {
            baseScore += (70 + (defVal - attVal)) / Math.max(0.7, w.bombConservation * 0.85);
          } else if (defender.rank === PieceRank.Landmine) {
            baseScore += intel.enemyMinesLeft <= 2 && intel.myEngineersLeft <= 1 ? 68 : 18;
          } else if (defender.rank === PieceRank.Brigade || defender.rank === PieceRank.Regiment) {
            baseScore += 6 - (w.bombConservation - 1) * 18;
          } else {
            baseScore -= 62 * w.bombConservation;
          }
        } else {
          baseScore += defVal - attVal + 14;
        }
        if (baselineThreat.fatalLoss && baselineThreat.bestReply && baselineThreat.bestReply.fromNode === action.toNode) {
          baseScore += 25000;
        }
      } else if (outcome === CombatOutcome.DefenderWins) {
        // Never suicide into a stronger piece or landmine
        baseScore -= attVal + 240;
      } else {
        baseScore -= 10000;
      }
    } else {
      // Quiet positional move
      baseScore += 4;

      // Emergency defense priority: blocking a fatal attack path or rescuing our last movable piece
      if (baselineThreat.fatalLoss && baselineThreat.bestReply) {
        if (fatalBlockNodes.has(action.toNode) || action.fromNode === baselineThreat.bestReply.toNode) {
          baseScore += 15000;
        }
      }

      // Dynamic unbeatable-officer aggression: if our soldier >= maxEnemyAliveSoldierRank, march boldly!
      if (
        attacker.rank >= PieceRank.Brigade &&
        attacker.rank <= PieceRank.Commander &&
        attacker.rank >= intel.maxEnemyAliveSoldierRank
      ) {
        baseScore += 12 * params.beliefPrecision;
      }

      // Flag rush: once all 3 enemy mines are cleared and Flag is exposed, drive eligible piece straight toward it
      if (
        intel.enemyMinesLeft === 0 &&
        intel.enemyRevealedFlagNode >= 0 &&
        attacker.rank !== PieceRank.Bomb &&
        canCaptureFlag
      ) {
        const dBefore = this.manhattanDist(action.fromNode, intel.enemyRevealedFlagNode);
        const dAfter = this.manhattanDist(action.toNode, intel.enemyRevealedFlagNode);
        if (dAfter < dBefore) baseScore += (dBefore - dAfter) * 32 * w.flagRush;
      }

      // Mine hunting (respects both EngineerOnly and SmallestMovable rules!)
      if (canClearMine && intel.enemyMinesLeft > 0) {
        const closestMine = this.findClosestRevealedMine(engine, enemySide, action.toNode);
        if (closestMine >= 0) {
          const dBefore = this.manhattanDist(action.fromNode, closestMine);
          const dAfter = this.manhattanDist(action.toNode, closestMine);
          if (dAfter < dBefore) baseScore += (dBefore - dAfter) * 18 * w.mineHunt;
        }
      }

      // Post-move exposure check (treats action.fromNode as vacated so uncovered railway threats are caught!)
      if (!isSafeCamp && !isProtectedHq) {
        const postThreat = this.worstThreatAgainst(
          engine,
          action.toNode,
          attacker.rank,
          attVal,
          intel.revealedEnemies,
          action.fromNode
        );
        if (postThreat > 0) {
          postThreatPenalty = postThreat * 0.88 * params.threatAwareness * w.threatCaution;
        }
      }
    }

    return {
      action,
      baseScore,
      postThreatPenalty,
      orderScore: baseScore - postThreatPenalty
    };
  }

  /**
   * Depth 2 / Depth 3 tactical lookahead:
   * - Accurately scores terminal Win / Loss / Draw phases
   * - Evaluates legal mobility & real attack threats (respecting Camp & HQ immunity + Flag/Mine rules)
   * - Simulates opponent's strongest immediate counter-capture (including Flag loss & last-movable elimination)
   * - At Depth 3, verifies whether we can immediately recapture
   */
  private evaluateLookahead(
    engine: JunqiGameEngine,
    action: MoveAction,
    brain: AIBrainState,
    params: AISearchParams,
    mySide: Side,
    enemySide: Side,
    myWinPhase: GamePhase,
    enemyWinPhase: GamePhase,
    currentNormalizedEval: number,
    includeRecapture: boolean
  ): number {
    const sim = new JunqiGameEngine(engine.rules, engine.graph);
    sim.importSnapshot(engine.exportSnapshot());
    const evt = sim.tryExecuteAction(action);
    if (!evt) return 0;

    if (evt.resultingPhase !== GamePhase.Playing) {
      if (evt.resultingPhase === myWinPhase) return 100000;
      if (evt.resultingPhase === enemyWinPhase) return -100000;
      // Draw: mildly good if behind, mildly bad if ahead
      return currentNormalizedEval < -0.15 ? 45 : -35;
    }

    const w = brain.weights;
    let delta = 0;

    // 1. Mobility & legal tempo threat pressure
    const movedPiece = sim.getPieceAt(action.toNode);
    const enemyMines = sim.countRemainingMines(enemySide);
    const myMines = sim.countRemainingMines(mySide);
    const enemyEngs = this.countAliveEngineers(sim, enemySide);

    if (movedPiece && movedPiece.isAlive && movedPiece.isRevealed && isMovableRank(movedPiece.rank)) {
      const canMovedMine = sim.canPieceCaptureSpecial(movedPiece, sim.rules.mineCaptureRule);
      const canMovedFlag =
        movedPiece.rank !== PieceRank.Bomb && sim.canPieceCaptureSpecial(movedPiece, sim.rules.flagCaptureRule);

      const reach = sim.graph.getReachableNodes(
        action.toNode,
        movedPiece.rank === PieceRank.Engineer,
        (idx) => {
          const occ = sim.getPieceAt(idx);
          return occ !== null && occ.isAlive;
        },
        (target) => {
          const occ = sim.getPieceAt(target);
          if (!occ || !occ.isAlive) return true;
          if (!occ.isRevealed || occ.side !== enemySide) return false;
          const nodeType = sim.graph.nodes[target].type;
          if (nodeType === NodeType.Camp) return false;
          if (
            nodeType === NodeType.Headquarters &&
            sim.rules.hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag &&
            occ.rank !== PieceRank.Landmine &&
            occ.rank !== PieceRank.Flag
          ) {
            return false;
          }
          return true;
        }
      );
      delta += Math.min(10, reach.length) * 1.45 * w.mobility;

      for (const target of reach) {
        const e = sim.getPieceAt(target);
        if (!e || !e.isAlive || !e.isRevealed || e.side !== enemySide) continue;
        if (e.rank === PieceRank.Flag && enemyMines === 0 && canMovedFlag) {
          delta += 120 * w.flagRush;
        } else if (e.rank === PieceRank.Commander && movedPiece.rank === PieceRank.Bomb) {
          delta += 34;
        } else if (e.rank === PieceRank.Engineer && enemyEngs <= 1 && myMines > 0 && movedPiece.rank > e.rank) {
          delta += 30 * w.engineerPriority;
        } else if (e.rank === PieceRank.Landmine && canMovedMine) {
          delta += 34 * w.mineHunt;
        }
      }
    }

    // 2. Opponent's strongest immediate counter-reply on `sim` (where it is now opponent's turn!)
    const myAliveMovable = this.countAliveMovable(sim, mySide);
    const enemyAliveMovable = this.countAliveMovable(sim, enemySide);
    const enemyThreat = this.scanImmediateEnemyThreatsOnEnemyTurn(sim, mySide, enemySide, myAliveMovable, enemyAliveMovable);
    if (enemyThreat.fatalLoss) return -50000;

    delta -= enemyThreat.worstLoss * params.threatAwareness * w.threatCaution;

    // 3. Depth 3 recapture check (can we immediately avenge the lost piece?)
    if (includeRecapture && enemyThreat.bestReply) {
      const sim2 = new JunqiGameEngine(sim.rules, sim.graph);
      sim2.importSnapshot(sim.exportSnapshot());
      const replyEvt = sim2.tryExecuteAction(enemyThreat.bestReply);
      if (replyEvt) {
        if (replyEvt.resultingPhase === enemyWinPhase) return -50000;
        if (replyEvt.resultingPhase === GamePhase.Playing) {
          const myRecaptures = sim2.getLegalActionsForCurrentTurn();
          let bestRecapture = 0;
          for (const rc of myRecaptures) {
            if (rc.type !== ActionType.Move || rc.toNode !== enemyThreat.bestReply.toNode) continue;
            const rAtt = sim2.getPieceAt(rc.fromNode);
            const rDef = sim2.getPieceAt(rc.toNode);
            if (!rAtt || !rDef || !rAtt.isRevealed || !rDef.isRevealed) continue;
            const out = resolveCombat(
              rAtt,
              rDef,
              sim2.canPieceCaptureSpecial(rAtt, sim2.rules.mineCaptureRule),
              sim2.canPieceCaptureSpecial(rAtt, sim2.rules.flagCaptureRule),
              sim2.countRemainingMines(enemySide)
            );
            if (out === CombatOutcome.AttackerWins) {
              const val = basePieceValue(rDef.rank) * 0.82;
              if (val > bestRecapture) bestRecapture = val;
            }
          }
          delta += bestRecapture * 0.58 * w.recaptureFocus;
        }
      }
    }

    return delta;
  }

  /**
   * Scans immediate enemy attacks on the CURRENT board (where it is still mySide's turn).
   * Used to score baseline threat for Flip actions and Flag-defense priority without mutating engine.
   */
  private scanImmediateEnemyThreats(
    engine: JunqiGameEngine,
    mySide: Side,
    enemySide: Side,
    myAliveMovable: number,
    enemyAliveMovable: number
  ): ImmediateThreatSummary {
    const sim = new JunqiGameEngine(engine.rules, engine.graph);
    const snap = engine.exportSnapshot();
    sim.importSnapshot({
      ...snap,
      currentTurn: snap.currentTurn === PlayerSlot.Player0 ? PlayerSlot.Player1 : PlayerSlot.Player0
    });
    return this.scanImmediateEnemyThreatsOnEnemyTurn(sim, mySide, enemySide, myAliveMovable, enemyAliveMovable);
  }

  private scanImmediateEnemyThreatsOnEnemyTurn(
    sim: JunqiGameEngine,
    mySide: Side,
    enemySide: Side,
    myAliveMovable: number,
    enemyAliveMovable: number
  ): ImmediateThreatSummary {
    const myMines = sim.countRemainingMines(mySide);
    const enemyLegal = sim.getLegalActionsForCurrentTurn();
    let worstLoss = 0;
    let bestReply: MoveAction | null = null;

    for (const reply of enemyLegal) {
      if (reply.type !== ActionType.Move) continue;
      const eAtt = sim.getPieceAt(reply.fromNode);
      const myDef = sim.getPieceAt(reply.toNode);
      if (!eAtt || !myDef || !eAtt.isRevealed || !myDef.isRevealed) continue;
      if (eAtt.side !== enemySide || myDef.side !== mySide) continue;

      const canMine = sim.canPieceCaptureSpecial(eAtt, sim.rules.mineCaptureRule);
      const canFlag = sim.canPieceCaptureSpecial(eAtt, sim.rules.flagCaptureRule);
      const outcome = resolveCombat(eAtt, myDef, canMine, canFlag, myMines);

      if (outcome === CombatOutcome.AttackerWins) {
        if (myDef.rank === PieceRank.Flag) {
          return { fatalLoss: true, worstLoss: 50000, bestReply: reply };
        }
        if (isMovableRank(myDef.rank) && myAliveMovable <= 1) {
          return { fatalLoss: true, worstLoss: 50000, bestReply: reply };
        }
        const loss = basePieceValue(myDef.rank) * 0.96;
        if (loss > worstLoss) {
          worstLoss = loss;
          bestReply = reply;
        }
      } else if (outcome === CombatOutcome.BothDestroyed) {
        if (isMovableRank(myDef.rank) && myAliveMovable <= 1 && enemyAliveMovable > 1) {
          return { fatalLoss: true, worstLoss: 50000, bestReply: reply };
        }
        const net = basePieceValue(myDef.rank) - basePieceValue(eAtt.rank) * 0.55;
        if (net > worstLoss) {
          worstLoss = net;
          bestReply = null;
        }
      }
    }

    return { fatalLoss: false, worstLoss, bestReply };
  }

  /**
   * Human-like Softmax selection over top non-blunder candidates.
   * Never picks an outright blunder (filters out anything far below best).
   */
  private sampleSoftmax(
    candidates: ReadonlyArray<{ action: MoveAction; score: number }>,
    temp: number,
    rng: () => number
  ): MoveAction {
    const topScore = candidates[0].score;
    const maxGap = Math.max(12, temp * 2.4);
    const pool = candidates.filter((c) => topScore - c.score <= maxGap).slice(0, 5);
    if (pool.length <= 1 || temp <= 1.5) return candidates[0].action;

    const weights: number[] = [];
    let sum = 0;
    for (const item of pool) {
      const w = Math.exp((item.score - topScore) / temp);
      weights.push(w);
      sum += w;
    }

    let r = rng() * sum;
    for (let i = 0; i < pool.length; i++) {
      r -= weights[i];
      if (r <= 0) return pool[i].action;
    }
    return pool[0].action;
  }

  private effectiveValue(
    rank: PieceRank,
    enemyMines: number,
    myEngineers: number,
    maxEnemySoldier: PieceRank,
    canClearMine: boolean,
    w: AIBrainState['weights']
  ): number {
    let base = basePieceValue(rank);
    if (rank === PieceRank.Engineer) {
      if (enemyMines === 0) base = 32;
      else if (myEngineers <= 1) base = 98 * w.engineerPriority;
      else base = base * w.engineerPriority;
    } else if (canClearMine && enemyMines > 0 && rank !== PieceRank.Bomb) {
      // Under SmallestMovable when all Engineers are dead, the smallest movable piece inherits mine-clearing value!
      base = Math.max(base, 66 * w.engineerPriority);
    } else if (rank >= PieceRank.Brigade && rank <= PieceRank.Commander && rank >= maxEnemySoldier) {
      // Dynamic effective rank promotion: this officer is currently unbeatable by any enemy soldier!
      base = Math.max(base, 118);
    }
    return base;
  }

  private worstThreatAgainst(
    engine: JunqiGameEngine,
    nodeIdx: number,
    rank: PieceRank,
    myEffectiveVal: number,
    revealedEnemies: ReadonlyArray<Piece>,
    vacatedNode: number
  ): number {
    const targetType = engine.graph.nodes[nodeIdx].type;
    if (targetType === NodeType.Camp) return 0;
    if (
      targetType === NodeType.Headquarters &&
      engine.rules.hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag
    ) {
      return 0;
    }

    let maxThreat = 0;

    for (const enemy of revealedEnemies) {
      if (!isMovableRank(enemy.rank)) continue;
      if (enemy.rank < rank && enemy.rank !== PieceRank.Bomb) continue;
      const path = engine.graph.findPath(
        enemy.nodeIndex,
        nodeIdx,
        enemy.rank === PieceRank.Engineer,
        (idx) => {
          if (idx === nodeIdx || idx === vacatedNode) return false;
          const occ = engine.getPieceAt(idx);
          return occ !== null && occ.isAlive;
        }
      );
      if (path) {
        let threat: number;
        if (enemy.rank === PieceRank.Bomb) {
          // Enemy Bomb is only a threat to valuable pieces (trading our Platoon for enemy Bomb is GREAT for us!)
          threat = Math.max(0, myEffectiveVal - 45);
        } else if (enemy.rank === rank) {
          // Equal-rank mutual trade: mild caution so big officers don't accidentally walk into mirrors
          threat = myEffectiveVal * 0.14;
        } else {
          threat = myEffectiveVal;
        }
        if (threat > maxThreat) maxThreat = threat;
      }
    }

    return maxThreat;
  }

  private countAdjacentBigPieces(
    engine: JunqiGameEngine,
    nodeIdx: number,
    pieces: ReadonlyArray<Piece>
  ): number {
    const edges = engine.graph.nodes[nodeIdx].edges;
    let count = 0;
    for (const e of edges) {
      const occ = pieces.find((p) => p.nodeIndex === e.to);
      if (occ && occ.rank >= PieceRank.Brigade) count++;
    }
    return count;
  }

  private findClosestRevealedMine(engine: JunqiGameEngine, enemySide: Side, fromNode: number): number {
    let best = -1;
    let bestDist = Infinity;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (p && p.isAlive && p.isRevealed && p.side === enemySide && p.rank === PieceRank.Landmine) {
        const d = this.manhattanDist(fromNode, i);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      }
    }
    return best;
  }

  private countAliveEngineers(engine: JunqiGameEngine, side: Side): number {
    let count = 0;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (p && p.isAlive && p.side === side && p.rank === PieceRank.Engineer) count++;
    }
    return count;
  }

  private countAliveMovable(engine: JunqiGameEngine, side: Side): number {
    let count = 0;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (p && p.isAlive && p.side === side && isMovableRank(p.rank)) count++;
    }
    return count;
  }

  private manhattanDist(a: number, b: number): number {
    return (
      Math.abs(BoardGraph.getRow(a) - BoardGraph.getRow(b)) +
      Math.abs(BoardGraph.getCol(a) - BoardGraph.getCol(b))
    );
  }
}
