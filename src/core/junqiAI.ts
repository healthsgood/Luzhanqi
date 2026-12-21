import { resolveCombat } from './combatResolver';
import { ActionType, AIDifficulty, CombatOutcome, NodeType, PieceRank } from './enums';
import { JunqiGameEngine } from './junqiEngine';
import { MoveAction } from './types';

function getPieceValue(rank: PieceRank): number {
  switch (rank) {
    case PieceRank.Flag: return 1000;
    case PieceRank.Commander: return 90;
    case PieceRank.Corps: return 80;
    case PieceRank.Division: return 70;
    case PieceRank.Brigade: return 55;
    case PieceRank.Regiment: return 45;
    case PieceRank.Battalion: return 35;
    case PieceRank.Company: return 28;
    case PieceRank.Platoon: return 22;
    case PieceRank.Engineer: return 48;
    case PieceRank.Bomb: return 65;
    case PieceRank.Landmine: return 40;
    default: return 0;
  }
}

export class JunqiAI {
  chooseAction(engine: JunqiGameEngine, difficulty: AIDifficulty): MoveAction | null {
    const legal = engine.getLegalActionsForCurrentTurn();
    if (legal.length === 0) return null;

    if (difficulty === AIDifficulty.Beginner) {
      return legal[Math.floor(Math.random() * legal.length)];
    }

    let bestScore = -Infinity;
    let bestCandidates: MoveAction[] = [];

    for (const action of legal) {
      const score = this.evaluateAction(engine, action, difficulty);
      if (score > bestScore + 0.01) {
        bestScore = score;
        bestCandidates = [action];
      } else if (Math.abs(score - bestScore) <= 0.01) {
        bestCandidates.push(action);
      }
    }

    return bestCandidates[Math.floor(Math.random() * bestCandidates.length)];
  }

  private evaluateAction(engine: JunqiGameEngine, action: MoveAction, difficulty: AIDifficulty): number {
    if (action.type === ActionType.Flip) {
      return 12 + Math.random() * (difficulty === AIDifficulty.Master ? 1 : 4);
    }

    const attacker = engine.getPieceAt(action.fromNode);
    const defender = engine.getPieceAt(action.toNode);
    if (!attacker) return -1000;

    let score = 0;
    if (engine.graph.nodes[action.toNode].type === NodeType.Camp) {
      score += 18;
    }

    if (!defender || !defender.isAlive) {
      score += 4;
      if (difficulty === AIDifficulty.Master && attacker.rank === PieceRank.Engineer) {
        score += 2;
      }
      return score;
    }

    const canMine = engine.canPieceCaptureSpecial(attacker, engine.rules.mineCaptureRule);
    const canFlag = engine.canPieceCaptureSpecial(attacker, engine.rules.flagCaptureRule);
    const enemyMines = engine.countRemainingMines(defender.side);

    const outcome = resolveCombat(attacker, defender, canMine, canFlag, enemyMines);
    const attVal = getPieceValue(attacker.rank);
    const defVal = getPieceValue(defender.rank);

    switch (outcome) {
      case CombatOutcome.AttackerWins:
        if (defender.rank === PieceRank.Flag) return 10000;
        score += 50 + defVal;
        if (defender.rank === PieceRank.Landmine) score += 35;
        break;
      case CombatOutcome.BothDestroyed:
        score += (defVal - attVal) * 1.2 + 10;
        if (attacker.rank === PieceRank.Bomb && defender.rank >= PieceRank.Division) score += 40;
        if (defender.rank === PieceRank.Landmine) score += 25;
        break;
      case CombatOutcome.DefenderWins:
        score -= attVal + 60;
        break;
      default:
        score -= 1000;
        break;
    }

    return score;
  }
}
