import {
  CanvasTexture,
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RepeatWrapping,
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

function fbm(x: number, y: number, octaves = 3): number {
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

export interface TableTextureSet {
  map: CanvasTexture;
  normalMap: CanvasTexture;
  roughnessMap: CanvasTexture;
  dispose: () => void;
}

export function createWoodenTableTextures(): TableTextureSet {
  const w = 1024;
  const h = 1024;
  const diffCanvas = makeCanvas(w, h);
  const ctx = diffCanvas.getContext('2d')!;

  const plankCount = 7;
  const plankH = h / plankCount;

  // Rough, weathered, lighter warm yellow-ochre rural pine/elm planks
  for (let p = 0; p < plankCount; p++) {
    const py = p * plankH;
    const toneShift = (hash2D(p, 1.3) - 0.5) * 32;
    const baseR = Math.round(186 + toneShift);
    const baseG = Math.round(145 + toneShift * 0.82);
    const baseB = Math.round(92 + toneShift * 0.62);

    ctx.fillStyle = `rgb(${baseR},${baseG},${baseB})`;
    ctx.fillRect(0, py, w, plankH);

    // Broad weathered wood grain bands
    for (let i = 0; i < 48; i++) {
      const gy = py + (i / 48) * plankH;
      const bandAlpha = 0.06 + hash2D(p + 3, i) * 0.12;
      ctx.strokeStyle = i % 2 === 0 ? `rgba(108,74,38,${bandAlpha})` : `rgba(224,192,138,${bandAlpha * 0.85})`;
      ctx.lineWidth = 4 + hash2D(i, p * 4) * 11;
      ctx.beginPath();
      const waveAmp = 3.5 + hash2D(p, i * 2.1) * 9;
      const freq = 0.0045 + hash2D(i, 7.3) * 0.006;
      const phase = hash2D(p + 2, i) * Math.PI * 2;
      for (let x = 0; x <= w; x += 22) {
        const yy = gy + Math.sin(x * freq + phase) * waveAmp;
        if (x === 0) ctx.moveTo(x, yy);
        else ctx.lineTo(x, yy);
      }
      ctx.stroke();
    }

    // Rough wood fibers, splits & dark dry pores
    for (let i = 0; i < 360; i++) {
      const gy = py + hash2D(p * 17, i) * plankH;
      const alpha = 0.08 + hash2D(i, p + 5.1) * 0.18;
      ctx.strokeStyle = i % 4 === 0 ? `rgba(232,202,150,${alpha * 0.65})` : `rgba(76,50,24,${alpha})`;
      ctx.lineWidth = 0.8 + hash2D(i, p * 3) * 2.4;
      ctx.beginPath();
      const waveAmp = 1.8 + hash2D(p, i * 2) * 5.2;
      const freq = 0.007 + hash2D(i, 7) * 0.012;
      const phase = hash2D(p + 2, i) * Math.PI * 2;
      for (let x = 0; x <= w; x += 18) {
        const yy = gy + Math.sin(x * freq + phase) * waveAmp;
        if (x === 0) ctx.moveTo(x, yy);
        else ctx.lineTo(x, yy);
      }
      ctx.stroke();
    }

    // Dry weathering knots & aged dark spots
    const knotCount = hash2D(p, 9.7) > 0.2 ? 2 : 1;
    for (let k = 0; k < knotCount; k++) {
      const kx = 90 + hash2D(p, 2.2 + k * 3.1) * (w - 180);
      const ky = py + plankH * (0.22 + hash2D(p, 4.4 + k * 2.7) * 0.56);
      const grad = ctx.createRadialGradient(kx, ky, 2, kx, ky, 32);
      grad.addColorStop(0, 'rgba(72,46,20,0.58)');
      grad.addColorStop(0.55, 'rgba(104,70,34,0.26)');
      grad.addColorStop(1, 'rgba(104,70,34,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(kx, ky, 38, 16, 0.08, 0, Math.PI * 2);
      ctx.fill();
    }

    // Deep weathered plank seam crack
    ctx.fillStyle = 'rgba(42,26,12,0.82)';
    ctx.fillRect(0, py, w, 5);
    ctx.fillStyle = 'rgba(228,198,144,0.26)';
    ctx.fillRect(0, py + 5, w, 2);
  }

  // Abundant worn usage scratches, gouges & weathered patches
  for (let i = 0; i < 160; i++) {
    const sx = hash2D(i, 12.3) * w;
    const sy = hash2D(i, 15.7) * h;
    const len = 24 + hash2D(i, 18.1) * 115;
    const ang = (hash2D(i, 21.4) - 0.5) * 0.6;
    ctx.strokeStyle = i % 2 === 0 ? 'rgba(232,208,162,0.22)' : 'rgba(68,44,20,0.18)';
    ctx.lineWidth = 1 + hash2D(i, 9.1) * 1.4;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx + Math.cos(ang) * len, sy + Math.sin(ang) * len);
    ctx.stroke();
  }

  // Subtle dusty grey-brown patina around the edges
  const vig = ctx.createRadialGradient(w * 0.5, h * 0.5, w * 0.18, w * 0.5, h * 0.5, w * 0.72);
  vig.addColorStop(0, 'rgba(255,244,214,0.06)');
  vig.addColorStop(1, 'rgba(58,40,22,0.28)');
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, w, h);

  // Normal map (512x512) encoding deeper plank cracks + coarse wood grain relief
  const nw = 512;
  const nh = 512;
  const normCanvas = makeCanvas(nw, nh);
  const nctx = normCanvas.getContext('2d')!;
  const nImg = nctx.createImageData(nw, nh);
  const nd = nImg.data;

  const woodHeight = (px: number, py: number): number => {
    const seamDist = (py / (nh / plankCount)) % 1;
    let groove = 0;
    if (seamDist < 0.036) groove = -2.2 * (1 - seamDist / 0.036);
    else if (seamDist > 0.964) groove = -2.2 * ((seamDist - 0.964) / 0.036);
    const grain = (fbm(px * 0.035, py * 0.34, 3) - 0.5) * 0.95;
    const coarse = (hash2D(px, py) - 0.5) * 0.2;
    return groove + grain + coarse;
  };

  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const hL = woodHeight(x - 1, y);
      const hR = woodHeight(x + 1, y);
      const hD = woodHeight(x, y - 1);
      const hU = woodHeight(x, y + 1);
      let nx = (hL - hR) * 1.6;
      let ny = (hD - hU) * 1.6;
      let nz = 1;
      const inv = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= inv;
      ny *= inv;
      nz *= inv;
      const idx = (y * nw + x) * 4;
      nd[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      nd[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      nd[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      nd[idx + 3] = 255;
    }
  }
  nctx.putImageData(nImg, 0, 0);

  // Roughness map (512x512): rough, dry, unvarnished aged wood
  const roughCanvas = makeCanvas(nw, nh);
  const rctx = roughCanvas.getContext('2d')!;
  rctx.fillStyle = '#e0e0e0'; // ~0.88 rough dry weathered wood
  rctx.fillRect(0, 0, nw, nh);
  for (let p = 0; p < plankCount; p++) {
    const py = (p / plankCount) * nh;
    rctx.fillStyle = 'rgba(255,255,255,0.85)';
    rctx.fillRect(0, py, nw, 4);
  }
  for (let i = 0; i < 900; i++) {
    const x = hash2D(i, 1.1) * nw;
    const y = hash2D(i, 3.7) * nh;
    const len = 25 + hash2D(i, 6.2) * 85;
    const bright = hash2D(i, 8.9) > 0.45 ? 245 : 185;
    rctx.strokeStyle = `rgba(${bright},${bright},${bright},0.28)`;
    rctx.lineWidth = 2.2;
    rctx.beginPath();
    rctx.moveTo(x, y);
    rctx.lineTo(x + len, y + (hash2D(i, 2.3) - 0.5) * 2);
    rctx.stroke();
  }

  const map = new CanvasTexture(diffCanvas);
  map.colorSpace = SRGBColorSpace;
  map.wrapS = RepeatWrapping;
  map.wrapT = RepeatWrapping;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.anisotropy = 8;

  const normalMap = new CanvasTexture(normCanvas);
  normalMap.colorSpace = NoColorSpace;
  normalMap.wrapS = RepeatWrapping;
  normalMap.wrapT = RepeatWrapping;
  normalMap.minFilter = LinearMipmapLinearFilter;
  normalMap.magFilter = LinearFilter;

  const roughnessMap = new CanvasTexture(roughCanvas);
  roughnessMap.colorSpace = NoColorSpace;
  roughnessMap.wrapS = RepeatWrapping;
  roughnessMap.wrapT = RepeatWrapping;
  roughnessMap.minFilter = LinearMipmapLinearFilter;
  roughnessMap.magFilter = LinearFilter;

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      releaseCanvas(diffCanvas);
      releaseCanvas(normCanvas);
      releaseCanvas(roughCanvas);
    }
  };
}

export interface PaperBoardTextureSet {
  map: CanvasTexture;
  normalMap: CanvasTexture;
  roughnessMap: CanvasTexture;
  dispose: () => void;
}

export function createPaperBoardTextures(graph: BoardGraph): PaperBoardTextureSet {
  // Match canvas aspect ratio 1:1 to physical paper sheet (paperWidth / paperDepth)
  // so circles (行营), borders, and Chinese typography are NEVER stretched!
  const height = 2048;
  const width = Math.round(height * (BOARD_LAYOUT.paperWidth / BOARD_LAYOUT.paperDepth));
  const diffCanvas = makeCanvas(width, height);
  const ctx = diffCanvas.getContext('2d')!;

  // Organic worn paper perimeter mask (irregular frayed edges & slightly dog-eared corners, no crisp fake border!)
  const borderMargin = 14;
  const edgePath = new Path2D();
  const edgePoints: Array<{ x: number; y: number }> = [];
  const step = 18;
  // Top edge (left -> right)
  for (let x = borderMargin; x <= width - borderMargin; x += step) {
    const n = (fbm(x * 0.018, 1.3, 3) - 0.5) * 14 + (hash2D(x, 0.7) - 0.5) * 6;
    const cornerDip = Math.max(0, 1 - Math.min(x, width - x) / 60) * 16;
    edgePoints.push({ x, y: borderMargin + Math.max(0, n + cornerDip) });
  }
  // Right edge (top -> bottom)
  for (let y = borderMargin; y <= height - borderMargin; y += step) {
    const n = (fbm(2.7, y * 0.018, 3) - 0.5) * 14 + (hash2D(3.1, y) - 0.5) * 6;
    const cornerDip = Math.max(0, 1 - Math.min(y, height - y) / 60) * 16;
    edgePoints.push({ x: width - borderMargin - Math.max(0, n + cornerDip), y });
  }
  // Bottom edge (right -> left)
  for (let x = width - borderMargin; x >= borderMargin; x -= step) {
    const n = (fbm(x * 0.018, 5.9, 3) - 0.5) * 14 + (hash2D(x, 8.2) - 0.5) * 6;
    const cornerDip = Math.max(0, 1 - Math.min(x, width - x) / 60) * 16;
    edgePoints.push({ x, y: height - borderMargin - Math.max(0, n + cornerDip) });
  }
  // Left edge (bottom -> top)
  for (let y = height - borderMargin; y >= borderMargin; y -= step) {
    const n = (fbm(7.4, y * 0.018, 3) - 0.5) * 14 + (hash2D(9.3, y) - 0.5) * 6;
    const cornerDip = Math.max(0, 1 - Math.min(y, height - y) / 60) * 16;
    edgePoints.push({ x: borderMargin + Math.max(0, n + cornerDip), y });
  }
  edgePath.moveTo(edgePoints[0].x, edgePoints[0].y);
  for (let i = 1; i < edgePoints.length; i++) edgePath.lineTo(edgePoints[i].x, edgePoints[i].y);
  edgePath.closePath();

  // Clear canvas to transparent, then clip everything to the authentic worn paper shape
  ctx.clearRect(0, 0, width, height);
  ctx.save();
  ctx.clip(edgePath);

  // 1. Aged warm 1970s newsprint paper base
  const baseGrad = ctx.createRadialGradient(
    width * 0.5,
    height * 0.5,
    width * 0.1,
    width * 0.5,
    height * 0.5,
    height * 0.65
  );
  baseGrad.addColorStop(0, '#efe1c2');
  baseGrad.addColorStop(0.58, '#e3cfa4');
  baseGrad.addColorStop(1, '#c9ae7a');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, width, height);

  // Subtle organic paper mottling / aging clouds / water-ring patina
  for (let i = 0; i < 64; i++) {
    const cx = hash2D(i, 3.1) * width;
    const cy = hash2D(i, 7.9) * height;
    const r = 90 + hash2D(i, 11.4) * 240;
    const g = ctx.createRadialGradient(cx, cy, 10, cx, cy, r);
    const warm = i % 3 !== 0;
    g.addColorStop(0, warm ? 'rgba(154,114,58,0.085)' : 'rgba(255,246,224,0.075)');
    g.addColorStop(1, 'rgba(154,114,58,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Fine tactile paper fibers & aged foxing specks
  for (let i = 0; i < 12000; i++) {
    const x = hash2D(i * 0.73, 1.9) * width;
    const y = hash2D(i * 0.37, 4.1) * height;
    const fw = 1 + hash2D(i, 7.2) * 3.5;
    const fh = 0.7 + hash2D(i, 2.8) * 1.5;
    const light = hash2D(i, 9.4) > 0.48;
    ctx.fillStyle = light ? 'rgba(255,249,232,0.22)' : 'rgba(116,84,46,0.14)';
    ctx.fillRect(x, y, fw, fh);
  }

  // Subtle scattered foxing dots near margins
  for (let i = 0; i < 180; i++) {
    const nearEdge = i % 3 !== 0;
    const fx = nearEdge
      ? (hash2D(i, 2.1) > 0.5 ? hash2D(i, 4.3) * 140 : width - hash2D(i, 4.3) * 140)
      : hash2D(i, 6.5) * width;
    const fy = hash2D(i, 8.7) * height;
    const fr = 1.5 + hash2D(i, 1.2) * 4.5;
    ctx.fillStyle = `rgba(128,88,44,${0.08 + hash2D(i, 3.8) * 0.14})`;
    ctx.beginPath();
    ctx.arc(fx, fy, fr, 0, Math.PI * 2);
    ctx.fill();
  }

  // Soft natural edge darkening along the irregular frayed perimeter
  ctx.strokeStyle = 'rgba(104,72,36,0.34)';
  ctx.lineWidth = 24;
  ctx.stroke(edgePath);
  ctx.strokeStyle = 'rgba(72,48,22,0.22)';
  ctx.lineWidth = 8;
  ctx.stroke(edgePath);

  // 2. Crisp vintage offset printing ink
  const inkBlack = '#1d1915';
  const inkRed = '#92281e';
  const inkBorder = '#26201a';

  // Outer printed double border frame
  ctx.strokeStyle = inkBorder;
  ctx.lineWidth = 10;
  ctx.strokeRect(46, 46, width - 92, height - 92);
  ctx.lineWidth = 3.5;
  ctx.strokeRect(66, 66, width - 132, height - 132);

  // Road edges (thin crisp ink lines)
  const drawnEdges = new Set<string>();
  ctx.strokeStyle = inkBlack;
  ctx.lineWidth = 6.5;
  ctx.lineCap = 'round';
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
      ctx.beginPath();
      ctx.moveTo(c1.cx, c1.cy);
      ctx.lineTo(c2.cx, c2.cy);
      ctx.stroke();
    }
  }

  // Railway edges (classic high-contrast black/cream alternating dashed tracks)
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
      ctx.strokeStyle = inkBlack;
      ctx.lineWidth = 22;
      ctx.lineCap = 'butt';
      ctx.beginPath();
      ctx.moveTo(c1.cx, c1.cy);
      ctx.lineTo(c2.cx, c2.cy);
      ctx.stroke();

      ctx.strokeStyle = '#efe2c3';
      ctx.lineWidth = 12;
      ctx.setLineDash([22, 22]);
      ctx.beginPath();
      ctx.moveTo(c1.cx, c1.cy);
      ctx.lineTo(c2.cx, c2.cy);
      ctx.stroke();
      ctx.restore();
    }
  }

  // Mountain boundary ("山界") clearly printed across the center gap
  const mountainY = height * 0.5;
  ctx.save();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = 'bold 48px "PingFang SC", "Hiragino Sans GB", "Songti SC", serif';
  const mLeft = worldToPaperCanvas(-BOARD_LAYOUT.colSpacing, 0, width, height);
  const mRight = worldToPaperCanvas(BOARD_LAYOUT.colSpacing, 0, width, height);
  for (const mx of [mLeft.cx, mRight.cx]) {
    ctx.fillStyle = '#ead9b5';
    ctx.fillRect(mx - 102, mountainY - 34, 204, 68);
    ctx.strokeStyle = inkRed;
    ctx.lineWidth = 4;
    ctx.strokeRect(mx - 98, mountainY - 30, 196, 60);
    ctx.fillStyle = inkRed;
    ctx.fillText('山 界', mx, mountainY + 2);
  }
  ctx.restore();

  // 60 Nodes: Normal stations, TRUE circular Camps, crested Headquarters
  for (const node of graph.nodes) {
    const pos = getNodeWorldPos(node.index);
    const { cx, cy } = worldToPaperCanvas(pos.x, pos.z, width, height);

    if (node.type === NodeType.Normal) {
      const rw = 104;
      const rh = 64;
      ctx.fillStyle = '#f2e6cb';
      ctx.fillRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
      ctx.strokeStyle = inkBlack;
      ctx.lineWidth = 5;
      ctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
    } else if (node.type === NodeType.Camp) {
      ctx.fillStyle = '#f5ead1';
      ctx.beginPath();
      ctx.arc(cx, cy, 52, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = inkBlack;
      ctx.lineWidth = 6.5;
      ctx.stroke();

      ctx.strokeStyle = inkRed;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, 41, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = inkRed;
      ctx.font = 'bold 28px "PingFang SC", "Songti SC", serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('行营', cx, cy + 1);
    } else if (node.type === NodeType.Headquarters) {
      const rw = 122;
      const rh = 76;
      ctx.fillStyle = '#f6ebd0';
      ctx.beginPath();
      ctx.roundRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh, 18);
      ctx.fill();
      ctx.strokeStyle = inkBlack;
      ctx.lineWidth = 6.5;
      ctx.stroke();
      ctx.strokeStyle = inkRed;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.roundRect(cx - rw * 0.5 + 8, cy - rh * 0.5 + 8, rw - 16, rh - 16, 12);
      ctx.stroke();

      ctx.fillStyle = inkRed;
      ctx.font = 'bold 26px "PingFang SC", "Songti SC", serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('大本营', cx, cy + 1);
    }
  }

  // 3. Restrained, authentic paper fold creases (soft warm/cool shading without obscuring ink)
  const drawCreaseShadow = (isHorizontal: boolean, pos: number, strength: number, spread: number) => {
    ctx.save();
    if (isHorizontal) {
      const g = ctx.createLinearGradient(0, pos - spread, 0, pos + spread);
      g.addColorStop(0, 'rgba(85,60,34,0)');
      g.addColorStop(0.45, `rgba(72,50,26,${strength})`);
      g.addColorStop(0.5, `rgba(255,248,228,${strength * 0.45})`);
      g.addColorStop(0.55, `rgba(72,50,26,${strength * 0.9})`);
      g.addColorStop(1, 'rgba(85,60,34,0)');
      ctx.fillStyle = g;
      ctx.fillRect(0, pos - spread, width, spread * 2);
    } else {
      const g = ctx.createLinearGradient(pos - spread, 0, pos + spread, 0);
      g.addColorStop(0, 'rgba(85,60,34,0)');
      g.addColorStop(0.45, `rgba(72,50,26,${strength * 0.85})`);
      g.addColorStop(0.5, `rgba(255,248,228,${strength * 0.4})`);
      g.addColorStop(0.55, `rgba(72,50,26,${strength * 0.85})`);
      g.addColorStop(1, 'rgba(85,60,34,0)');
      ctx.fillStyle = g;
      ctx.fillRect(pos - spread, 0, spread * 2, height);
    }
    ctx.restore();
  };

  drawCreaseShadow(true, height * 0.5, 0.16, 30);
  drawCreaseShadow(false, width * 0.5, 0.14, 22);
  drawCreaseShadow(true, height * 0.25, 0.08, 22);
  drawCreaseShadow(true, height * 0.75, 0.08, 22);

  // Subtle worn ink scuffing along the fold creases & close organic clip
  ctx.restore();

  // 4. Soft Normal Map (1024x1024) encoding fine paper grain + restrained fold creases
  const nSize = 1024;
  const normCanvas = makeCanvas(nSize, nSize);
  const nctx = normCanvas.getContext('2d')!;
  const imgData = nctx.createImageData(nSize, nSize);
  const data = imgData.data;

  const heightAt = (px: number, py: number): number => {
    const u = px / nSize;
    const v = py / nSize;
    // Fine matte paper tooth
    let height = (fbm(px * 0.09, py * 0.09, 2) - 0.5) * 0.24;
    height += (hash2D(px * 0.7, py * 0.7) - 0.5) * 0.14;
    // Soft center fold creases
    const dyMid = (v - 0.5) * 26;
    height += Math.exp(-dyMid * dyMid) * 0.55;
    const dxMid = (u - 0.5) * 28;
    height -= Math.exp(-dxMid * dxMid) * 0.45;
    const dyQ1 = (v - 0.25) * 34;
    const dyQ3 = (v - 0.75) * 34;
    height += Math.exp(-dyQ1 * dyQ1) * 0.22;
    height += Math.exp(-dyQ3 * dyQ3) * 0.22;
    return height;
  };

  for (let y = 0; y < nSize; y++) {
    for (let x = 0; x < nSize; x++) {
      const hL = heightAt(x - 1, y);
      const hR = heightAt(x + 1, y);
      const hD = heightAt(x, y - 1);
      const hU = heightAt(x, y + 1);
      let nx = (hL - hR) * 1.1;
      let ny = (hD - hU) * 1.1;
      let nz = 1.0;
      const invLen = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;
      const idx = (y * nSize + x) * 4;
      data[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      data[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      data[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      data[idx + 3] = 255;
    }
  }
  nctx.putImageData(imgData, 0, 0);

  // 5. Roughness Map (1024x1024): matte paper fiber
  const roughCanvas = makeCanvas(nSize, nSize);
  const rctx = roughCanvas.getContext('2d')!;
  rctx.fillStyle = '#efefef'; // ~0.94 matte paper
  rctx.fillRect(0, 0, nSize, nSize);
  for (let i = 0; i < 3000; i++) {
    const x = hash2D(i, 5.1) * nSize;
    const y = hash2D(i, 2.7) * nSize;
    rctx.fillStyle = hash2D(i, 8.1) > 0.5 ? 'rgba(255,255,255,0.3)' : 'rgba(210,210,210,0.35)';
    rctx.fillRect(x, y, 3, 3);
  }

  const map = new CanvasTexture(diffCanvas);
  map.colorSpace = SRGBColorSpace;
  map.wrapS = ClampToEdgeWrapping;
  map.wrapT = ClampToEdgeWrapping;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.anisotropy = 8;

  const normalMap = new CanvasTexture(normCanvas);
  normalMap.colorSpace = NoColorSpace;
  normalMap.wrapS = ClampToEdgeWrapping;
  normalMap.wrapT = ClampToEdgeWrapping;
  normalMap.minFilter = LinearMipmapLinearFilter;
  normalMap.magFilter = LinearFilter;

  const roughnessMap = new CanvasTexture(roughCanvas);
  roughnessMap.colorSpace = NoColorSpace;
  roughnessMap.wrapS = ClampToEdgeWrapping;
  roughnessMap.wrapT = ClampToEdgeWrapping;
  roughnessMap.minFilter = LinearMipmapLinearFilter;
  roughnessMap.magFilter = LinearFilter;

  return {
    map,
    normalMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      releaseCanvas(diffCanvas);
      releaseCanvas(normCanvas);
      releaseCanvas(roughCanvas);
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

    const w = 320;
    const h = 200;
    const canvas = makeCanvas(w, h);
    const ctx = canvas.getContext('2d')!;

    const isRed = side === Side.Red;
    const primary = isRed ? '#b6241a' : '#184b8c';
    const subtleBg = isRed ? '#fdf6ea' : '#f3f7fb';

    ctx.fillStyle = subtleBg;
    ctx.fillRect(0, 0, w, h);

    // Crisp vintage outer & inner borders (no tiny corner speck dots)
    ctx.strokeStyle = primary;
    ctx.lineWidth = 14;
    ctx.strokeRect(10, 10, w - 20, h - 20);

    ctx.strokeStyle = isRed ? 'rgba(182,36,26,0.38)' : 'rgba(24,75,140,0.38)';
    ctx.lineWidth = 3;
    ctx.strokeRect(24, 24, w - 48, h - 48);

    // Large, bold, ultra-legible Chinese rank label
    const label = RANK_LABELS[rank];
    ctx.fillStyle = primary;
    ctx.font = '900 100px "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Songti SC", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, w * 0.5, h * 0.5 + 5);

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

    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, '#475643');
    grad.addColorStop(1, '#313d2e');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(225,212,175,0.46)';
    ctx.lineWidth = 8;
    ctx.strokeRect(18, 18, w - 36, h - 36);
    ctx.strokeStyle = 'rgba(225,212,175,0.24)';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(32, 32, w - 64, h - 64);

    ctx.strokeStyle = 'rgba(230,214,174,0.36)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 52);
    ctx.lineTo(w - 78, h * 0.5);
    ctx.lineTo(w * 0.5, h - 52);
    ctx.lineTo(78, h * 0.5);
    ctx.closePath();
    ctx.stroke();

    ctx.fillStyle = 'rgba(230,214,174,0.58)';
    ctx.font = 'bold 48px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('★', w * 0.5, h * 0.5 + 3);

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
