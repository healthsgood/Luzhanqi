import { EndReason, GamePhase, PlayerSlot, Side } from './enums';
import { clonePiece, MatchStats, Piece } from './types';

export interface GameSnapshot {
  readonly board: (Piece | null)[];
  readonly currentTurn: PlayerSlot;
  readonly player0Side: Side;
  readonly player1Side: Side;
  readonly phase: GamePhase;
  readonly endReason: EndReason;
  readonly stats: MatchStats;
}

export function createSnapshot(
  board: ReadonlyArray<Piece | null>,
  currentTurn: PlayerSlot,
  player0Side: Side,
  player1Side: Side,
  phase: GamePhase,
  endReason: EndReason,
  stats: MatchStats
): GameSnapshot {
  return {
    board: board.map((p) => (p ? clonePiece(p) : null)),
    currentTurn,
    player0Side,
    player1Side,
    phase,
    endReason,
    stats: { ...stats }
  };
}

export class UndoStack {
  private readonly stack: GameSnapshot[] = [];

  get count(): number {
    return this.stack.length;
  }

  push(snapshot: GameSnapshot): void {
    this.stack.push(snapshot);
  }

  pop(): GameSnapshot | null {
    return this.stack.pop() ?? null;
  }

  clear(): void {
    this.stack.length = 0;
  }
}
