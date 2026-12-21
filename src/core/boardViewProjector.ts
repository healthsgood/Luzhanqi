import { BoardGraph } from './boardGraph';
import { Piece, PieceViewState } from './types';

export function projectBoardView(board: ReadonlyArray<Piece | null>): PieceViewState[] {
  const result: PieceViewState[] = new Array(BoardGraph.NODE_COUNT);
  for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
    const p = board[i];
    if (!p || !p.isAlive) {
      result[i] = {
        nodeIndex: i,
        isOccupied: false,
        pieceId: -1,
        isRevealed: false,
        visibleSide: null,
        visibleRank: null
      };
    } else if (!p.isRevealed) {
      // Strictly hide side and rank for face-down pieces
      result[i] = {
        nodeIndex: i,
        isOccupied: true,
        pieceId: p.id,
        isRevealed: false,
        visibleSide: null,
        visibleRank: null
      };
    } else {
      result[i] = {
        nodeIndex: i,
        isOccupied: true,
        pieceId: p.id,
        isRevealed: true,
        visibleSide: p.side,
        visibleRank: p.rank
      };
    }
  }
  return result;
}
