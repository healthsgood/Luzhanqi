import {
  CanvasTexture,
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  SRGBColorSpace
} from 'three';
import { BoardGraph } from '../core/boardGraph';
import { EdgeType, NodeType, PieceRank, RANK_LABELS, Side } from '../core/enums';
import { BOARD_LAYOUT, getNodeWorldPos, worldToPaperCanvas } from './boardLayout';

export function releaseCanvas(canvas: HTMLCanvasElement): void {
  canvas.width = 0;
  canvas.height = 0;
}

function makeCanvas(width: number, height: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  return c;
}

function hash2D(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2D(ix, iy);
  const b = hash2D(ix + 1, iy);
  const c = hash2D(ix, iy + 1);
  const d = hash2D(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm(x: number, y: number, octaves = 2): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    val += valueNoise(x * freq, y * freq) * amp;
    freq *= 2.02;
    amp *= 0.5;
  }
  return val;
}

export interface PaperBoardTextureSet {
  map: CanvasTexture;
  dispose: () => void;
}

export function createPaperBoardTextures(graph: BoardGraph): PaperBoardTextureSet {
  // Exact 1:1 aspect ratio matching board plane (paperWidth / paperDepth)
  const height = 2048;
  const width = Math.round(height * (BOARD_LAYOUT.paperWidth / BOARD_LAYOUT.paperDepth));
  const diffCanvas = makeCanvas(width, height);
  const ctx = diffCanvas.getContext('2d')!;

  // 1. Clean wooden/tan board matching tmp/背景和底盘示意图png.png
  const frameOuter = '#594d3b';
  const frameFill = '#8c7f64';
  const frameInner = '#695a47';
  const boardBg = '#c7b186';
  const framePad = 24;

  ctx.fillStyle = frameFill;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = frameOuter;
  ctx.lineWidth = 10;
  ctx.strokeRect(5, 5, width - 10, height - 10);

  ctx.fillStyle = boardBg;
  ctx.fillRect(framePad, framePad, width - framePad * 2, height - framePad * 2);

  // Subtle clean vertical wood-tone grain (very gentle, matches schematic without noise)
  ctx.save();
  ctx.beginPath();
  ctx.rect(framePad, framePad, width - framePad * 2, height - framePad * 2);
  ctx.clip();
  for (let i = 0; i < 64; i++) {
    const gx = framePad + hash2D(i, 1.7) * (width - framePad * 2);
    const gw = 14 + hash2D(i, 4.3) * 44;
    const darker = hash2D(i, 7.1) > 0.5;
    ctx.fillStyle = darker ? 'rgba(128,104,68,0.055)' : 'rgba(232,216,184,0.065)';
    ctx.fillRect(gx, framePad, gw, height - framePad * 2);
  }
  ctx.restore();

  ctx.strokeStyle = frameInner;
  ctx.lineWidth = 5;
  ctx.strokeRect(framePad, framePad, width - framePad * 2, height - framePad * 2);

  // 2. Road edges (double-bevel dark outline + light tan center, matching schematic)
  const drawnEdges = new Set<string>();
  const roadList: Array<{ c1: { cx: number; cy: number }; c2: { cx: number; cy: number } }> = [];
  for (const node of graph.nodes) {
    const p1 = getNodeWorldPos(node.index);
    const c1 = worldToPaperCanvas(p1.x, p1.z, width, height);
    for (const e of node.edges) {
      if (e.type !== EdgeType.Road) continue;
      const key = node.index < e.to ? `${node.index}-${e.to}` : `${e.to}-${node.index}`;
      if (drawnEdges.has(key)) continue;
      drawnEdges.add(key);
      const p2 = getNodeWorldPos(e.to);
      const c2 = worldToPaperCanvas(p2.x, p2.z, width, height);
      roadList.push({ c1, c2 });
    }
  }
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#3d3020';
  ctx.lineWidth = 15;
  for (const { c1, c2 } of roadList) {
    ctx.beginPath();
    ctx.moveTo(c1.cx, c1.cy);
    ctx.lineTo(c2.cx, c2.cy);
    ctx.stroke();
  }
  ctx.strokeStyle = '#d4be92';
  ctx.lineWidth = 7;
  for (const { c1, c2 } of roadList) {
    ctx.beginPath();
    ctx.moveTo(c1.cx, c1.cy);
    ctx.lineTo(c2.cx, c2.cy);
    ctx.stroke();
  }

  // 3. Railway edges (crisp black & white alternating dashed lines)
  for (const node of graph.nodes) {
    const p1 = getNodeWorldPos(node.index);
    const c1 = worldToPaperCanvas(p1.x, p1.z, width, height);
    for (const e of node.edges) {
      if (e.type !== EdgeType.Railway) continue;
      const key = node.index < e.to ? `${node.index}-${e.to}` : `${e.to}-${node.index}`;
      if (drawnEdges.has(key)) continue;
      drawnEdges.add(key);
      const p2 = getNodeWorldPos(e.to);
      const c2 = worldToPaperCanvas(p2.x, p2.z, width, height);

      ctx.save();
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 26;
      ctx.lineCap = 'butt';
      ctx.beginPath();
      ctx.moveTo(c1.cx, c1.cy);
      ctx.lineTo(c2.cx, c2.cy);
      ctx.stroke();

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 16;
      ctx.setLineDash([28, 28]);
      ctx.beginPath();
      ctx.moveTo(c1.cx, c1.cy);
      ctx.lineTo(c2.cx, c2.cy);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 4. 60 Nodes (exact schematic shapes: olive stations, green ring camps, amber-tabbed HQs)
  for (const node of graph.nodes) {
    const pos = getNodeWorldPos(node.index);
    const { cx, cy } = worldToPaperCanvas(pos.x, pos.z, width, height);

    if (node.type === NodeType.Normal) {
      const rw = 122;
      const rh = 72;
      ctx.fillStyle = '#799b2e';
      ctx.fillRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
      ctx.strokeStyle = '#2c3815';
      ctx.lineWidth = 4;
      ctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);

      const iw = 86;
      const ih = 44;
      ctx.fillStyle = '#545a3d';
      ctx.fillRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
      ctx.strokeStyle = '#252d14';
      ctx.lineWidth = 3;
      ctx.strokeRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
    } else if (node.type === NodeType.Camp) {
      // Crisp hollow olive-green ring matching schematic
      ctx.fillStyle = boardBg;
      ctx.beginPath();
      ctx.arc(cx, cy, 62, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#2f3a18';
      ctx.lineWidth = 36;
      ctx.beginPath();
      ctx.arc(cx, cy, 46, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = '#9ac047';
      ctx.lineWidth = 26;
      ctx.beginPath();
      ctx.arc(cx, cy, 46, 0, Math.PI * 2);
      ctx.stroke();
    } else if (node.type === NodeType.Headquarters) {
      // Amber-orange flanking tabs on left & right of HQ matching schematic
      const tabW = 24;
      const tabH = 44;
      const rw = 122;
      const rh = 72;
      for (const side of [-1, 1]) {
        const tx = side < 0 ? cx - rw * 0.5 - tabW + 2 : cx + rw * 0.5 - 2;
        ctx.fillStyle = '#e3a049';
        ctx.fillRect(tx, cy - tabH * 0.5, tabW, tabH);
        ctx.strokeStyle = '#4a3316';
        ctx.lineWidth = 4;
        ctx.strokeRect(tx, cy - tabH * 0.5, tabW, tabH);
      }
      ctx.fillStyle = '#799b2e';
      ctx.fillRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
      ctx.strokeStyle = '#2c3815';
      ctx.lineWidth = 4;
      ctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);

      const iw = 86;
      const ih = 44;
      ctx.fillStyle = '#545a3d';
      ctx.fillRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
      ctx.strokeStyle = '#252d14';
      ctx.lineWidth = 3;
      ctx.strokeRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
    }
  }

  const map = new CanvasTexture(diffCanvas);
  map.colorSpace = SRGBColorSpace;
  map.wrapS = ClampToEdgeWrapping;
  map.wrapT = ClampToEdgeWrapping;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.anisotropy = 4;

  return {
    map,
    dispose: () => {
      map.dispose();
      releaseCanvas(diffCanvas);
    }
  };
}

/**
 * Safari-safe piece texture cache: strictly capped at 24 front textures + 1 unified back texture = 25 max.
 */
export class PieceTextureCache {
  private readonly frontTextures = new Map<string, { tex: CanvasTexture; canvas: HTMLCanvasElement }>();
  private backEntry: { tex: CanvasTexture; canvas: HTMLCanvasElement } | null = null;

  getFrontTexture(side: Side, rank: PieceRank): CanvasTexture {
    const key = `${side}_${rank}`;
    const existing = this.frontTextures.get(key);
    if (existing) return existing.tex;

    const w = 512;
    const h = 320;
    const canvas = makeCanvas(w, h);
    const ctx = canvas.getContext('2d')!;

    const isRed = side === Side.Red;
    const bgColor = isRed ? '#c91e18' : '#1452b8';

    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255,255,255,0.92)';
    ctx.lineWidth = 20;
    ctx.strokeRect(16, 16, w - 32, h - 32);

    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.lineWidth = 6;
    ctx.strokeRect(38, 38, w - 76, h - 76);

    const label = RANK_LABELS[rank];
    ctx.fillStyle = '#ffffff';
    ctx.font = '900 176px "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Songti SC", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, w * 0.5, h * 0.5 + 8);

    const tex = new CanvasTexture(canvas);
    tex.colorSpace = SRGBColorSpace;
    tex.minFilter = LinearMipmapLinearFilter;
    tex.magFilter = LinearFilter;
    tex.anisotropy = 4;

    this.frontTextures.set(key, { tex, canvas });
    return tex;
  }

  getBackTexture(): CanvasTexture {
    if (this.backEntry) return this.backEntry.tex;

    const w = 320;
    const h = 200;
    const canvas = makeCanvas(w, h);
    const ctx = canvas.getContext('2d')!;

    // Pure flat solid color for unrevealed piece backs: rgb(121, 155, 46)
    ctx.fillStyle = '#799b2e';
    ctx.fillRect(0, 0, w, h);

    const tex = new CanvasTexture(canvas);
    tex.colorSpace = SRGBColorSpace;
    tex.minFilter = LinearMipmapLinearFilter;
    tex.magFilter = LinearFilter;
    tex.anisotropy = 4;

    this.backEntry = { tex, canvas };
    return tex;
  }

  dispose(): void {
    for (const entry of this.frontTextures.values()) {
      entry.tex.dispose();
      releaseCanvas(entry.canvas);
    }
    this.frontTextures.clear();

    if (this.backEntry) {
      this.backEntry.tex.dispose();
      releaseCanvas(this.backEntry.canvas);
      this.backEntry = null;
    }
  }
}
