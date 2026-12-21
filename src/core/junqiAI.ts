import { resolveCombat } from './combatResolver';
import {
  ActionType,
  AIDifficulty,
  CombatOutcome,
  isMovableRank,
  NodeType,
  oppositeSide,
  PieceRank,
  Side
} from './enums';
import { JunqiGameEngine } from './junqiEngine';
import { MoveAction, Piece } from './types';
import { BoardGraph } from './boardGraph';

function getPieceValue(rank: PieceRank): number {
  switch (rank) {
    case PieceRank.Flag: return 1200;
    case PieceRank.Commander: return 120;
    case PieceRank.Corps: return 98;
    case PieceRank.Division: return 80;
    case PieceRank.Brigade: return 62;
    case PieceRank.Regiment: return 48;
    case PieceRank.Battalion: return 36;
    case PieceRank.Company: return 26;
    case PieceRank.Platoon: return 19;
    case PieceRank.Engineer: return 68; // High strategic value while enemy mines exist
    case PieceRank.Bomb: return 86;
    case PieceRank.Landmine: return 42;
    default: return 0;
  }
}

export class JunqiAI {
  chooseAction(engine: JunqiGameEngine, difficulty: AIDifficulty): MoveAction | null {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) return null;

    if (difficulty === AIDifficulty.Beginner) {
      // Beginner: mostly random, with mild chance to pick a free capture
      if (Math.random() < 0.65) {
        return legal[Math.floor(Math.random() * legal.length)];
      }
    }

    const mySide = engine.getSideForPlayer(engine.currentTurn);
    const enemySide = oppositeSide(mySide);
    const revealedInfo = this.collectBoardIntel(engine, mySide, enemySide);

    let bestScore = -Infinity;
    let bestCandidates: MoveAction[] = [];

    if (difficulty === AIDifficulty.Grandmaster) {
      // Score all legal moves quickly first, then run 3-ply lookahead on the top candidates
      const scored: Array<{ action: MoveAction; score: number }> = [];
      for (const action of legal) {
        let score = this.evaluateAction(engine, action, difficulty, mySide, enemySide, revealedInfo);
        if (action.type === ActionType.Move && score > -500) {
          score += this.evaluateCounterReply(engine, action, mySide, enemySide);
        }
        scored.push({ action, score });
      }
      scored.sort((a, b) => b.score - a.score);

      const topK = scored.slice(0, Math.min(10, scored.length));
      for (const item of topK) {
        let finalScore = item.score;
        if (item.action.type === ActionType.Move && finalScore > -5000) {
          finalScore += this.evaluateGrandmasterBonus(engine, item.action, mySide, enemySide);
        }
        if (finalScore > bestScore + 0.05) {
          bestScore = finalScore;
          bestCandidates = [item.action];
        } else if (Math.abs(finalScore - bestScore) <= 0.05) {
          bestCandidates.push(item.action);
        }
      }
      return bestCandidates[Math.floor(Math.random() * bestCandidates.length)];
    }

    for (const action of legal) {
      let score = this.evaluateAction(engine, action, difficulty, mySide, enemySide, revealedInfo);

      // Master tier: 2-ply lookahead on promising move actions to avoid walking into counter-captures
      if (difficulty === AIDifficulty.Master && action.type === ActionType.Move && score > -500) {
        score += this.evaluateCounterReply(engine, action, mySide, enemySide);
      }

      if (score > bestScore + 0.05) {
        bestScore = score;
        bestCandidates = [action];
      } else if (Math.abs(score - bestScore) <= 0.05) {
        bestCandidates.push(action);
      }
    }

    return bestCandidates[Math.floor(Math.random() * bestCandidates.length)];
  }

  private collectBoardIntel(engine: JunqiGameEngine, mySide: Side, enemySide: Side) {
    let myRevealedMovable = 0;
    let enemyRevealedFlagNode = -1;
    let enemyMinesLeft = 0;
    let myEngineersLeft = 0;
    let unrevealedCount = 0;
    const revealedEnemies: Piece[] = [];

    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (!p || !p.isAlive) continue;
      if (!p.isRevealed) {
        unrevealedCount++;
        if (p.side === enemySide && p.rank === PieceRank.Landmine) enemyMinesLeft++;
        if (p.side === mySide && p.rank === PieceRank.Engineer) myEngineersLeft++;
        continue;
      }
      if (p.side === mySide) {
        if (isMovableRank(p.rank)) myRevealedMovable++;
        if (p.rank === PieceRank.Engineer) myEngineersLeft++;
      } else if (p.side === enemySide) {
        if (p.rank === PieceRank.Landmine) enemyMinesLeft++;
        if (p.rank === PieceRank.Flag) enemyRevealedFlagNode = i;
        if (isMovableRank(p.rank)) revealedEnemies.push(p);
      }
    }

    return {
      myRevealedMovable,
      enemyRevealedFlagNode,
      enemyMinesLeft,
      myEngineersLeft,
      unrevealedCount,
      revealedEnemies
    };
  }

  private evaluateAction(
    engine: JunqiGameEngine,
    action: MoveAction,
    difficulty: AIDifficulty,
    mySide: Side,
    enemySide: Side,
    intel: ReturnType<JunqiAI['collectBoardIntel']>
  ): number {
    // 1. Flip evaluation (strictly fair — NEVER peeks at the hidden piece's true rank/side!)
    if (action.type === ActionType.Flip) {
      let score = intel.myRevealedMovable <= 2 ? 28 : 16;
      if (intel.unrevealedCount > 30) score += 8;
      if (mySide === Side.None) score = 20; // Opening flip

      if (difficulty >= AIDifficulty.Intermediate && mySide !== Side.None) {
        // Slightly prefer flipping nodes NOT directly adjacent to a big revealed enemy piece
        const adjThreat = this.countAdjacentBigEnemies(engine, action.fromNode, intel.revealedEnemies);
        score -= adjThreat * 6;
        // Slightly prefer flipping nodes away from back-rank HQ to avoid exposing own flag early
        const r = BoardGraph.getRow(action.fromNode);
        if (r === 1 || r === 2 || r === 9 || r === 10) score += 2.5;
      }

      const jitter =
        difficulty === AIDifficulty.Grandmaster
          ? 0.6
          : difficulty === AIDifficulty.Master
          ? 1.5
          : difficulty === AIDifficulty.Intermediate
          ? 4.0
          : 8.0;
      return score + Math.random() * jitter;
    }

    // 2. Move evaluation
    const attacker = engine.getPieceAt(action.fromNode);
    const defender = engine.getPieceAt(action.toNode);
    if (!attacker) return -9999;

    const targetNode = engine.graph.nodes[action.toNode];
    const fromNode = engine.graph.nodes[action.fromNode];
    const isSafeCamp = targetNode.type === NodeType.Camp;
    const wasInCamp = fromNode.type === NodeType.Camp;

    const enemyMines = engine.countRemainingMines(enemySide);
    const attVal = this.effectiveValue(attacker.rank, enemyMines, intel.myEngineersLeft);

    let score = 0;

    // Escape bonus if attacker is currently threatened right where it stands
    if (difficulty >= AIDifficulty.Intermediate && !wasInCamp) {
      const threatNow = this.worstThreatAgainst(engine, action.fromNode, attacker.rank, mySide, intel.revealedEnemies);
      if (threatNow > 0) {
        score += threatNow * 0.72; // Strong incentive to dodge danger!
      }
    }

    // Camp strategic bonus (protecting strong pieces or engineers inside a safe island)
    if (isSafeCamp) {
      score += 18 + (attacker.rank >= PieceRank.Division || attacker.rank === PieceRank.Engineer ? 14 : 4);
    } else if (wasInCamp && (!defender || !defender.isAlive)) {
      // Don't leave a safe camp without a good reason!
      score -= 10;
    }

    // Combat outcome
    if (defender && defender.isAlive) {
      const canMine = engine.canPieceCaptureSpecial(attacker, engine.rules.mineCaptureRule);
      const canFlag = engine.canPieceCaptureSpecial(attacker, engine.rules.flagCaptureRule);
      const outcome = resolveCombat(attacker, defender, canMine, canFlag, enemyMines);
      const defVal = this.effectiveValue(defender.rank, enemyMines, intel.myEngineersLeft);

      if (outcome === CombatOutcome.AttackerWins) {
        if (defender.rank === PieceRank.Flag) return 100000;
        score += 75 + defVal * 1.15;
        if (defender.rank === PieceRank.Landmine) {
          score += 55; // Clearing a mine is huge!
          if (enemyMines === 1) score += 45; // Last mine cleared unlocks Flag capture!
        }
      } else if (outcome === CombatOutcome.BothDestroyed) {
        if (attacker.rank === PieceRank.Bomb) {
          if (defender.rank >= PieceRank.Division) {
            score += 65 + (defVal - attVal); // Great bomb trade!
          } else if (defender.rank === PieceRank.Landmine) {
            score += enemyMines <= 2 && intel.myEngineersLeft <= 1 ? 65 : 22;
          } else if (defender.rank === PieceRank.Brigade || defender.rank === PieceRank.Regiment) {
            score += 8;
          } else {
            // Avoid wasting a Bomb on tiny pieces!
            score -= 55;
          }
        } else {
          // Equal-rank trade: slightly good if defending or trading equally under pressure
          score += (defVal - attVal) + 12;
        }
      } else if (outcome === CombatOutcome.DefenderWins) {
        // Never suicide into a stronger piece or landmine!
        score -= attVal + 180;
      } else {
        score -= 10000;
      }
    } else {
      // Quiet positional move
      score += 4;

      // Once all 3 enemy mines are cleared and the enemy Flag is exposed, march the Engineer toward it!
      if (
        difficulty >= AIDifficulty.Intermediate &&
        intel.enemyMinesLeft === 0 &&
        intel.enemyRevealedFlagNode >= 0 &&
        attacker.rank === PieceRank.Engineer
      ) {
        const dBefore = this.manhattanDist(action.fromNode, intel.enemyRevealedFlagNode);
        const dAfter = this.manhattanDist(action.toNode, intel.enemyRevealedFlagNode);
        if (dAfter < dBefore) score += (dBefore - dAfter) * 26;
      }

      // Mildly encourage Engineers to approach revealed enemy mines
      if (difficulty >= AIDifficulty.Master && attacker.rank === PieceRank.Engineer && enemyMines > 0) {
        const closestMine = this.findClosestRevealedMine(engine, enemySide, action.toNode);
        if (closestMine >= 0) {
          const dBefore = this.manhattanDist(action.fromNode, closestMine);
          const dAfter = this.manhattanDist(action.toNode, closestMine);
          if (dAfter < dBefore) score += (dBefore - dAfter) * (difficulty === AIDifficulty.Grandmaster ? 20 : 14);
        }
      }

      // Don't park a non-engineer on railway junctions needlessly if threatened
      if (difficulty >= AIDifficulty.Master && !isSafeCamp) {
        const postThreat = this.worstThreatAgainst(engine, action.toNode, attacker.rank, mySide, intel.revealedEnemies);
        if (postThreat > 0) {
          score -= postThreat * 0.85;
        }
      }
    }

    return score;
  }

  /**
   * 2-ply lookahead: simulates this move on a cloned snapshot and evaluates the BEST immediate
   * counter-capture available to the opponent on the very next turn!
   */
  private evaluateCounterReply(
    engine: JunqiGameEngine,
    action: MoveAction,
    mySide: Side,
    enemySide: Side
  ): number {
    const snap = engine.exportSnapshot();
    const sim = new JunqiGameEngine(engine.rules, engine.graph);
    sim.importSnapshot(snap);
    const evt = sim.tryExecuteAction(action);
    if (!evt) return 0;
    if (evt.resultingPhase !== 0) return 0; // Game ended (win/draw handled elsewhere)

    const enemyLegal = sim.getLegalActionsForCurrentTurn();
    const myMines = sim.countRemainingMines(mySide);
    const myEngs = this.countAliveEngineers(sim, mySide);
    let worstLoss = 0;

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
        if (myDef.rank === PieceRank.Flag) return -50000;
        const loss = this.effectiveValue(myDef.rank, myMines, myEngs) * 0.95;
        if (loss > worstLoss) worstLoss = loss;
      } else if (outcome === CombatOutcome.BothDestroyed) {
        const net =
          this.effectiveValue(myDef.rank, myMines, myEngs) -
          this.effectiveValue(eAtt.rank, myMines, myEngs) * 0.55;
        if (net > worstLoss) worstLoss = net;
      }
    }

    return -worstLoss;
  }

  /**
   * Grandmaster 3-ply tactical bonus:
   * - Evaluates mobility/open-lane control after the move
   * - Checks if we create direct winning pressure on enemy Commander / last Engineer / Flag
   * - Verifies recaptures after the opponent's best reply (distinguishes real blunders from defended trades!)
   */
  private evaluateGrandmasterBonus(
    engine: JunqiGameEngine,
    action: MoveAction,
    mySide: Side,
    enemySide: Side
  ): number {
    const sim = new JunqiGameEngine(engine.rules, engine.graph);
    sim.importSnapshot(engine.exportSnapshot());
    const evt = sim.tryExecuteAction(action);
    if (!evt) return 0;
    if (evt.resultingPhase !== 0) {
      return evt.actor === engine.currentTurn ? 100000 : -100000;
    }

    let bonus = 0;
    const movedPiece = sim.getPieceAt(action.toNode);
    const enemyMines = sim.countRemainingMines(enemySide);
    const enemyEngs = this.countAliveEngineers(sim, enemySide);

    // 1. Mobility & open-lane control
    if (movedPiece && movedPiece.isAlive && movedPiece.isRevealed && isMovableRank(movedPiece.rank)) {
      const reach = sim.graph.getReachableNodes(
        action.toNode,
        movedPiece.rank === PieceRank.Engineer,
        (idx) => {
          const occ = sim.getPieceAt(idx);
          return occ !== null && occ.isAlive;
        },
        () => true
      );
      bonus += Math.min(10, reach.length) * 1.4;

      // Threatening high-value revealed enemy pieces creates strong tempo!
      for (const target of reach) {
        const e = sim.getPieceAt(target);
        if (!e || !e.isAlive || !e.isRevealed || e.side !== enemySide) continue;
        if (e.rank === PieceRank.Flag && enemyMines === 0) bonus += 120;
        else if (e.rank === PieceRank.Commander && (movedPiece.rank === PieceRank.Bomb)) bonus += 32;
        else if (e.rank === PieceRank.Engineer && enemyEngs <= 1 && enemyMines > 0 && movedPiece.rank > e.rank) {
          bonus += 28;
        } else if (e.rank === PieceRank.Landmine && movedPiece.rank === PieceRank.Engineer) {
          bonus += 34;
        }
      }
    }

    // 2. 3-ply recapture verification on opponent's strongest immediate capture
    const enemyLegal = sim.getLegalActionsForCurrentTurn();
    const myMines = sim.countRemainingMines(mySide);
    const myEngs = this.countAliveEngineers(sim, mySide);
    let bestEnemyReply: MoveAction | null = null;
    let worstEnemyGain = 0;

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
        const gain = this.effectiveValue(myDef.rank, myMines, myEngs);
        if (gain > worstEnemyGain) {
          worstEnemyGain = gain;
          bestEnemyReply = reply;
        }
      }
    }

    if (bestEnemyReply) {
      const sim2 = new JunqiGameEngine(sim.rules, sim.graph);
      sim2.importSnapshot(sim.exportSnapshot());
      if (sim2.tryExecuteAction(bestEnemyReply)) {
        const myRecaptures = sim2.getLegalActionsForCurrentTurn();
        let bestRecapture = 0;
        for (const rc of myRecaptures) {
          if (rc.type !== ActionType.Move || rc.toNode !== bestEnemyReply.toNode) continue;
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
            const val = this.effectiveValue(rDef.rank, enemyMines, myEngs) * 0.8;
            if (val > bestRecapture) bestRecapture = val;
          }
        }
        // Defended piece recapture reduces perceived danger
        bonus += bestRecapture * 0.55;
      }
    }

    return bonus;
  }

  private effectiveValue(rank: PieceRank, enemyMines: number, myEngineers: number): number {
    let base = getPieceValue(rank);
    if (rank === PieceRank.Engineer) {
      if (enemyMines === 0) base = 30;
      else if (myEngineers <= 1) base = 95; // Last surviving engineer is priceless!
    }
    return base;
  }

  private worstThreatAgainst(
    engine: JunqiGameEngine,
    nodeIdx: number,
    rank: PieceRank,
    mySide: Side,
    revealedEnemies: ReadonlyArray<Piece>
  ): number {
    if (engine.graph.nodes[nodeIdx].type === NodeType.Camp) return 0;
    const myVal = getPieceValue(rank);
    let maxThreat = 0;

    for (const enemy of revealedEnemies) {
      if (enemy.rank <= rank && enemy.rank !== PieceRank.Bomb) continue;
      const path = engine.graph.findPath(
        enemy.nodeIndex,
        nodeIdx,
        enemy.rank === PieceRank.Engineer,
        (idx) => {
          if (idx === nodeIdx) return false;
          const occ = engine.getPieceAt(idx);
          return occ !== null && occ.isAlive;
        }
      );
      if (path) {
        const threat = enemy.rank === PieceRank.Bomb ? myVal * 0.5 : myVal;
        if (threat > maxThreat) maxThreat = threat;
      }
    }

    // Avoid unused param lint
    void mySide;
    return maxThreat;
  }

  private countAdjacentBigEnemies(
    engine: JunqiGameEngine,
    nodeIdx: number,
    revealedEnemies: ReadonlyArray<Piece>
  ): number {
    const edges = engine.graph.nodes[nodeIdx].edges;
    let count = 0;
    for (const e of edges) {
      const occ = revealedEnemies.find((p) => p.nodeIndex === e.to);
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

  private manhattanDist(a: number, b: number): number {
    return (
      Math.abs(BoardGraph.getRow(a) - BoardGraph.getRow(b)) +
      Math.abs(BoardGraph.getCol(a) - BoardGraph.getCol(b))
    );
  }
}
