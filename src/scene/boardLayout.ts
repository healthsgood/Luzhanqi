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
export function getPaperHeightAt(x: number, z: number): number {
  const hw = BOARD_LAYOUT.paperWidth * 0.5;
  const hd = BOARD_LAYOUT.paperDepth * 0.5;
  const nx = Math.max(-1, Math.min(1, x / hw));
  const nz = Math.max(-1, Math.min(1, z / hd));

  // Gentle corner curl (outer corners lift subtly off the walnut table)
  const edgeX = Math.max(0, Math.abs(nx) - 0.72) / 0.28;
  const edgeZ = Math.max(0, Math.abs(nz) - 0.76) / 0.24;
  const cornerCurl = edgeX * edgeX * edgeZ * edgeZ * 0.036;

  // Very gentle center horizontal fold ridge (along mountain boundary z = 0)
  const hFold = Math.exp(-(z * z) / 0.09) * 0.008;
  // Very gentle vertical center fold valley/ridge (along x = 0)
  const vFold = Math.exp(-(x * x) / 0.11) * 0.005;

  // Subtle organic paper relaxation wave
  const wave = Math.sin(nx * Math.PI * 1.4) * Math.cos(nz * Math.PI * 1.3) * 0.003;

  return BOARD_LAYOUT.paperBaseY + hFold + vFold + cornerCurl + wave;
}

export function worldToPaperCanvas(x: number, z: number, width: number, height: number): { cx: number; cy: number } {
  const u = (x + BOARD_LAYOUT.paperWidth * 0.5) / BOARD_LAYOUT.paperWidth;
  const v = (z + BOARD_LAYOUT.paperDepth * 0.5) / BOARD_LAYOUT.paperDepth;
  return { cx: u * width, cy: v * height };
}
