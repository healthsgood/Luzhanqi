import { BoardGraph } from '../core/boardGraph';

export const BOARD_LAYOUT = {
  colSpacing: 1.52,
  rowSpacing: 0.94,
  mountainExtraGap: 0.56,
  paperWidth: 8.3,
  paperDepth: 12.9,
  paperBaseY: 0.022,
  tableWidth: 14.0,
  tableDepth: 16.0,
  tableThickness: 0.56,
  pieceWidth: 1.24,
  pieceDepth: 0.76,
  pieceHeight: 0.25,
  hitboxWidth: 1.44,
  hitboxDepth: 0.90,
  hitboxHeight: 0.48
} as const;

export interface WorldPos2D {
  x: number;
  z: number;
}

export function getNodeWorldPos(nodeIndex: number): WorldPos2D {
  const row = BoardGraph.getRow(nodeIndex);
  const col = BoardGraph.getCol(nodeIndex);
  return getRowColWorldPos(row, col);
}

export function getRowColWorldPos(row: number, col: number): WorldPos2D {
  const { colSpacing, rowSpacing, mountainExtraGap } = BOARD_LAYOUT;
  const x = (col - 2) * colSpacing;

  const totalDepthSpan = 11 * rowSpacing + mountainExtraGap;
  const southZ = totalDepthSpan * 0.5;
  const gapOffset = row >= 6 ? mountainExtraGap : 0;
  const z = southZ - (row * rowSpacing + gapOffset);

  return { x, z };
}

/**
 * Subtle, physically believable folded paper height field.
 * Always stays >= 0.016 so it never intersects the wooden table surface at y = 0.
 */
export function getPaperHeightAt(_x: number, _z: number): number {
  return BOARD_LAYOUT.paperBaseY;
}

export function worldToPaperCanvas(x: number, z: number, width: number, height: number): { cx: number; cy: number } {
  const u = (x + BOARD_LAYOUT.paperWidth * 0.5) / BOARD_LAYOUT.paperWidth;
  const v = (z + BOARD_LAYOUT.paperDepth * 0.5) / BOARD_LAYOUT.paperDepth;
  return { cx: u * width, cy: v * height };
}
