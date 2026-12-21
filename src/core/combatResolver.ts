import { CombatOutcome, isMovableRank, PieceRank } from './enums';
import { Piece } from './types';

export function resolveCombat(
  attacker: Piece,
  defender: Piece,
  attackerCanCaptureMine: boolean,
  attackerCanCaptureFlag: boolean,
  defenderRemainingMines: number
): CombatOutcome {
  if (!attacker.isRevealed || !defender.isRevealed) return CombatOutcome.Illegal;
  if (attacker.side === defender.side) return CombatOutcome.Illegal;
  if (!isMovableRank(attacker.rank)) return CombatOutcome.Illegal;

  // Flag rules: must clear all 3 enemy mines first; bomb can NEVER capture/destroy flag
  if (defender.rank === PieceRank.Flag) {
    if (defenderRemainingMines > 0) return CombatOutcome.Illegal;
    if (attacker.rank === PieceRank.Bomb) return CombatOutcome.Illegal;
    return attackerCanCaptureFlag ? CombatOutcome.AttackerWins : CombatOutcome.Illegal;
  }

  // Bomb vs any non-flag piece (including Landmine & Bomb)
  if (attacker.rank === PieceRank.Bomb || defender.rank === PieceRank.Bomb) {
    return CombatOutcome.BothDestroyed;
  }

  // Landmine
  if (defender.rank === PieceRank.Landmine) {
    return attackerCanCaptureMine ? CombatOutcome.AttackerWins : CombatOutcome.DefenderWins;
  }

  // Standard soldier vs soldier
  if (attacker.rank > defender.rank) return CombatOutcome.AttackerWins;
  if (attacker.rank < defender.rank) return CombatOutcome.DefenderWins;
  return CombatOutcome.BothDestroyed;
}
