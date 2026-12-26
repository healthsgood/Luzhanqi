import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  ARCH_EDGES,
  ARCH_NODES,
  type ArchEdgeSpec,
  type ArchNodeSpec,
  type ArchSimParams,
} from './modelSpec';

export interface SceneGraphBundle {
  id: 'doudizhu' | 'junqi';
  nodes: ArchNodeSpec[];
  edges: ArchEdgeSpec[];
  loopZonePos: [number, number, number];
  loopZoneSize: [number, number, number];
  banners: [string, string, [number, number, number]][];
  hasGodWall: boolean;
}

export interface SceneCallbacks {
  onBackendReady: (backend: 'WebGPU' | 'WebGL2') => void;
  onSelectNode: (node: ArchNodeSpec | null) => void;
  onStageTick: (stage: number, loopIdx: number, totalLoops: number) => void;
}

interface NodeVisual {
  spec: ArchNodeSpec;
  group: THREE.Group;
  bodyMesh: THREE.Mesh;
  bodyMat: THREE.MeshStandardMaterial;
  rimMat: THREE.LineBasicMaterial;
  labelSprite: THREE.Sprite;
  labelCanvas: HTMLCanvasElement;
  labelTex: THREE.CanvasTexture;
  headGroup?: THREE.Group;
  tokenGroup?: THREE.Group;
  basePos: THREE.Vector3;
  explodeOffset: THREE.Vector3;
}

interface EdgeVisual {
  spec: ArchEdgeSpec;
  curve: THREE.CatmullRomCurve3;
  tube: THREE.Mesh;
  tubeMat: THREE.MeshBasicMaterial;
  pulses: THREE.Mesh[];
  pulseMat: THREE.MeshBasicMaterial;
  baseColor: THREE.Color;
}

const EDGE_COLORS: Record<ArchEdgeSpec['kind'], string> = {
  event: '#4cc9f0',
  cond: '#c77dff',
  loop: '#ffb703',
  cross: '#72efdd',
  action: '#ff6b6b',
  out: '#80ffdb',
  god: '#9aa5b1',
};

function drawLabelCanvas(
  canvas: HTMLCanvasElement,
  title: string,
  shape: string,
  accent: string,
  isSubtle = false,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Pill background
  ctx.fillStyle = isSubtle ? 'rgba(13, 19, 31, 0.72)' : 'rgba(10, 16, 28, 0.88)';
  ctx.strokeStyle = accent;
  ctx.lineWidth = isSubtle ? 2 : 3;
  const r = 18;
  ctx.beginPath();
  ctx.roundRect(6, 6, w - 12, h - 12, r);
  ctx.fill();
  ctx.stroke();

  // Title
  ctx.fillStyle = '#f1f5f9';
  ctx.font = 'bold 28px "SF Mono", "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(title, w / 2, h * 0.36);

  // Shape subtitle
  ctx.fillStyle = accent;
  ctx.font = '600 20px "SF Mono", "JetBrains Mono", Menlo, monospace';
  ctx.fillText(shape, w / 2, h * 0.70);
}

function makeZoneBanner(text: string, color: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 480;
  canvas.height = 68;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = 'rgba(8, 12, 20, 0.65)';
    ctx.beginPath();
    ctx.roundRect(8, 8, canvas.width - 16, canvas.height - 16, 12);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.font = '700 24px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(5.4, 0.76, 1);
  sp.renderOrder = 2;
  return sp;
}

function makeHeatmapTexture(kind: 'rel' | 'bilinear'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  if (ctx) {
    const pal = ['#fde047', '#38bdf8', '#4ade80', '#f97316', '#c084fc', '#ef4444', '#64748b', '#1e293b'];
    const cells = 12;
    const step = c.width / cells;
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        if (kind === 'rel') {
          const id = x === y ? 0 : (Math.abs(x - y) === 1 ? 2 : (Math.abs(x - y) === 2 ? 3 : ((x + y) % 5 === 0 ? 4 : (x + y === 11 ? 5 : (Math.abs(x - y) <= 3 ? 6 : 7)))));
          ctx.fillStyle = pal[id];
        } else {
          const diag = x === y;
          const v = diag ? 0.95 : Math.max(0.08, 0.72 * Math.exp(-Math.abs(x - y) * 0.45) + ((x * 7 + y * 13) % 10) * 0.025);
          ctx.fillStyle = diag ? '#72efdd' : `rgba(255, 107, 107, ${v.toFixed(2)})`;
        }
        ctx.fillRect(x * step + 1, y * step + 1, step - 2, step - 2);
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class ArchSceneController {
  private container: HTMLElement;
  private callbacks: SceneCallbacks;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGPURenderer;
  private controls: OrbitControls;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2(-10, -10);

  private graphGroup = new THREE.Group();
  private bannerGroup = new THREE.Group();
  private nodeVisuals = new Map<string, NodeVisual>();
  private edgeVisuals: EdgeVisual[] = [];
  private hitMeshes: THREE.Object3D[] = [];
  private loopRings: THREE.Mesh[] = [];
  private loopZoneGroup = new THREE.Group();
  private godWallGroup = new THREE.Group();

  private bundle: SceneGraphBundle;
  private params: ArchSimParams;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;

  private playing = true;
  private speed = 1.0;
  private lockedStage: number | null = null;
  private simTime = 0;
  private rafId = 0;
  private lastTs = 0;
  private disposed = false;
  private initialized = false;
  private lastReportedKey = '';

  constructor(container: HTMLElement, initialBundle: SceneGraphBundle, initialParams: ArchSimParams, callbacks: SceneCallbacks) {
    this.container = container;
    this.bundle = initialBundle;
    this.params = initialParams;
    this.callbacks = callbacks;

    this.scene.background = new THREE.Color('#070b14');
    this.scene.fog = new THREE.FogExp2('#070b14', 0.0155);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 180);
    this.camera.position.set(0.0, 9.0, 35.5);

    this.renderer = new THREE.WebGPURenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(-0.4, 0.0, 0.5);
    this.controls.minDistance = 8;
    this.controls.maxDistance = 60;
    this.controls.maxPolarAngle = Math.PI * 0.62;
    this.controls.update();

    this.scene.add(this.graphGroup);
    this.scene.add(this.bannerGroup);
    this.buildLightsAndFloor();
    this.loadBundle(initialBundle, initialParams);

    this.bindEvents();
    void this.initRenderer();
  }

  private async initRenderer(): Promise<void> {
    try {
      await this.renderer.init();
      if (this.disposed) return;
      this.initialized = true;
      const backendObj = (this.renderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend;
      this.callbacks.onBackendReady(backendObj?.isWebGPUBackend ? 'WebGPU' : 'WebGL2');
      this.lastTs = performance.now();
      this.tick(this.lastTs);
    } catch (err) {
      console.error('[ArchScene] WebGPURenderer init failed:', err);
      this.callbacks.onBackendReady('WebGL2');
    }
  }

  private buildLightsAndFloor(): void {
    const hemi = new THREE.HemisphereLight('#a5d8ff', '#161b2e', 0.9);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight('#f8fafc', 1.8);
    key.position.set(14, 22, 18);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight('#4cc9f0', 0.95);
    rim.position.set(-18, 10, -14);
    this.scene.add(rim);

    const loopGlow = new THREE.PointLight('#f9a825', 2.2, 16, 1.5);
    loopGlow.position.set(0.1, 1.8, 1.4);
    this.scene.add(loopGlow);

    const actionGlow = new THREE.PointLight('#ff6b6b', 1.4, 16, 1.6);
    actionGlow.position.set(1.2, -3.5, 5.2);
    this.scene.add(actionGlow);

    // Subtle radial architectural floor grid
    const grid = new THREE.GridHelper(56, 56, '#1f2d47', '#111a2b');
    grid.position.y = -6.7;
    this.scene.add(grid);

    const floorGeo = new THREE.CircleGeometry(28, 64);
    const floorMat = new THREE.MeshBasicMaterial({
      color: '#0b1220',
      transparent: true,
      opacity: 0.72,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -6.75;
    this.scene.add(floor);
  }

  private clearGroup(g: THREE.Group): void {
    g.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => m?.dispose());
      } else if (obj instanceof THREE.Sprite) {
        obj.material.map?.dispose();
        obj.material.dispose();
      }
    });
    while (g.children.length > 0) g.remove(g.children[0]);
  }

  public loadBundle(bundle: SceneGraphBundle, params: ArchSimParams): void {
    this.bundle = bundle;
    this.selectedId = null;
    this.hoveredId = null;
    this.lastReportedKey = '';
    this.callbacks.onSelectNode(null);

    this.clearGroup(this.graphGroup);
    this.clearGroup(this.bannerGroup);
    this.clearGroup(this.loopZoneGroup);
    this.clearGroup(this.godWallGroup);
    this.nodeVisuals.clear();
    this.edgeVisuals = [];
    this.hitMeshes = [];
    this.loopRings = [];

    for (const [text, color, pos] of bundle.banners) {
      const sp = makeZoneBanner(text, color);
      sp.position.set(...pos);
      this.bannerGroup.add(sp);
    }

    this.buildLoopZoneAndGodWall();
    this.buildNodes();
    this.buildEdges();
    this.applyParams(params, true);
  }

  private buildLoopZoneAndGodWall(): void {
    const [lx, ly, lz] = this.bundle.loopZonePos;
    const [lsx, lsy, lsz] = this.bundle.loopZoneSize;
    // Glass containment shell around the shared-weight Loop Core
    const boxGeo = new THREE.BoxGeometry(lsx, lsy, lsz);
    const shellMat = new THREE.MeshStandardMaterial({
      color: '#f9a825',
      emissive: '#f9a825',
      emissiveIntensity: 0.08,
      transparent: true,
      opacity: 0.06,
      roughness: 0.15,
      metalness: 0.2,
      depthWrite: false,
    });
    const shell = new THREE.Mesh(boxGeo, shellMat);
    shell.position.set(lx, ly, lz);
    this.loopZoneGroup.add(shell);

    const edges = new THREE.EdgesGeometry(boxGeo);
    const edgeMat = new THREE.LineBasicMaterial({ color: '#f9a825', transparent: true, opacity: 0.45 });
    const wire = new THREE.LineSegments(edges, edgeMat);
    wire.position.copy(shell.position);
    this.loopZoneGroup.add(wire);

    // 6 stacked loop depth indicator rings (first K glow amber)
    const baseRad = Math.max(lsx, lsz) * 0.44;
    for (let i = 0; i < 6; i++) {
      const ringGeo = new THREE.TorusGeometry(baseRad + i * 0.15, 0.045, 10, 64);
      const ringMat = new THREE.MeshBasicMaterial({
        color: '#ffb703',
        transparent: true,
        opacity: i < this.params.kLoops ? 0.55 : 0.08,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.set(lx, ly - lsy * 0.5 + i * 0.16, lz);
      this.loopRings.push(ring);
      this.loopZoneGroup.add(ring);
    }
    this.graphGroup.add(this.loopZoneGroup);

    if (this.bundle.hasGodWall) {
      const wallGeo = new THREE.PlaneGeometry(18.5, 0.06);
      const wallLineGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(18.5, 2.2, 2.6));
      const wallLine = new THREE.LineSegments(
        wallLineGeo,
        new THREE.LineBasicMaterial({ color: '#ef4444', transparent: true, opacity: 0.42 }),
      );
      wallLine.position.set(2.5, 5.4, -4.4);
      this.godWallGroup.add(wallLine);

      const bar = new THREE.Mesh(
        wallGeo,
        new THREE.MeshBasicMaterial({ color: '#ef4444', transparent: true, opacity: 0.55, side: THREE.DoubleSide }),
      );
      bar.position.set(2.5, 4.15, -3.1);
      this.godWallGroup.add(bar);

      const banner = makeZoneBanner('特权隔离墙（推理期彻底断开）', '#f87171');
      banner.position.set(2.5, 6.95, -4.4);
      banner.scale.set(6.2, 0.78, 1);
      this.godWallGroup.add(banner);
      this.graphGroup.add(this.godWallGroup);
    }
  }

  private buildNodes(): void {
    for (const spec of this.bundle.nodes) {
      const group = new THREE.Group();
      const basePos = new THREE.Vector3(...spec.position);
      group.position.copy(basePos);

      const [sx, sy, sz] = spec.size;
      let geo: THREE.BufferGeometry;
      if (spec.kind === 'norm') {
        geo = new THREE.BoxGeometry(sx, sy, sz);
      } else if (spec.kind === 'anchor') {
        geo = new THREE.OctahedronGeometry(Math.min(sx, sy) * 0.85, 0);
      } else if (spec.kind === 'head') {
        geo = new THREE.CylinderGeometry(sz * 0.45, sz * 0.52, sy, 20);
      } else {
        geo = new THREE.BoxGeometry(sx, sy, sz);
      }

      const isTokenStack = spec.kind === 'token_h' || spec.kind === 'token_a' || spec.kind === 'board_60';
      const bodyMat = new THREE.MeshStandardMaterial({
        color: spec.color,
        emissive: spec.color,
        emissiveIntensity: spec.isGod ? 0.12 : isTokenStack ? 0.06 : 0.2,
        roughness: 0.28,
        metalness: 0.35,
        transparent: true,
        opacity: spec.isGod ? 0.4 : isTokenStack ? 0.12 : spec.hasHeads ? 0.22 : 0.86,
        depthWrite: !(isTokenStack || spec.hasHeads),
      });

      const bodyMesh = new THREE.Mesh(geo, bodyMat);
      bodyMesh.userData = { nodeId: spec.id };
      group.add(bodyMesh);
      this.hitMeshes.push(bodyMesh);

      // Subtle glowing wireframe outline for crisp architectural readability
      const edgeGeo = new THREE.EdgesGeometry(geo);
      const rimMat = new THREE.LineBasicMaterial({
        color: spec.color,
        transparent: true,
        opacity: spec.isGod ? 0.45 : 0.7,
      });
      const wire = new THREE.LineSegments(edgeGeo, rimMat);
      wire.scale.setScalar(1.01);
      group.add(wire);

      // Specialized visual details per model architecture
      if (spec.kind === 'board_60') {
        // Real 12x5 mini Junqi board grid!
        const tileGeo = new THREE.BoxGeometry(0.14, 0.17, 0.24);
        const bg = new THREE.Group();
        for (let r = 0; r < 12; r++) {
          for (let c = 0; c < 5; c++) {
            const isRail = r === 1 || r === 5 || r === 6 || r === 10 || ((c === 0 || c === 4) && r >= 1 && r <= 10);
            const mat = new THREE.MeshStandardMaterial({
              color: isRail ? '#ffd166' : '#4cc9f0',
              emissive: isRail ? '#f59e0b' : '#38bdf8',
              emissiveIntensity: isRail ? 0.45 : 0.32,
              roughness: 0.25,
            });
            const tile = new THREE.Mesh(tileGeo.clone(), mat);
            tile.position.set(0, -1.18 + r * 0.215, -0.7 + c * 0.35);
            bg.add(tile);
          }
        }
        tileGeo.dispose();
        group.add(bg);
      } else if (spec.kind === 'rel_matrix' || spec.kind === 'bilinear_grid') {
        const tex = makeHeatmapTexture(spec.kind === 'rel_matrix' ? 'rel' : 'bilinear');
        const plane = new THREE.Mesh(
          new THREE.PlaneGeometry(sx * 0.94, sz * 0.94),
          new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.95 }),
        );
        plane.rotation.x = -Math.PI / 2;
        plane.position.y = sy * 0.5 + 0.02;
        group.add(plane);
      }

      // Multi-head slice fins inside attention blocks
      let headGroup: THREE.Group | undefined;
      if (spec.hasHeads) {
        headGroup = new THREE.Group();
        group.add(headGroup);
      }

      // Dynamic token stacks for h_vec / a_vec
      let tokenGroup: THREE.Group | undefined;
      if (spec.kind === 'token_h' || spec.kind === 'token_a') {
        tokenGroup = new THREE.Group();
        group.add(tokenGroup);
      }

      // Crisp floating placard sprite
      const labelCanvas = document.createElement('canvas');
      labelCanvas.width = 384;
      labelCanvas.height = 104;
      const labelTex = new THREE.CanvasTexture(labelCanvas);
      labelTex.colorSpace = THREE.SRGBColorSpace;
      const spMat = new THREE.SpriteMaterial({ map: labelTex, transparent: true, depthTest: false });
      const labelSprite = new THREE.Sprite(spMat);
      labelSprite.position.set(0, sy * 0.5 + (spec.kind === 'anchor' ? 0.92 : 0.62), 0);
      labelSprite.scale.set(2.55, 0.69, 1);
      labelSprite.renderOrder = 3;
      group.add(labelSprite);

      // Compute explode offset to fan streams & layers apart cleanly
      const explodeOffset = new THREE.Vector3(
        spec.position[0] * 0.28,
        spec.group === 'action' ? -2.3 : spec.group === 'cond' ? 1.8 : spec.group === 'loop' ? 0.6 : 0,
        spec.group === 'action' ? 2.8 : spec.group === 'cond' ? -2.0 : spec.isGod ? -2.0 : 0,
      );

      this.nodeVisuals.set(spec.id, {
        spec,
        group,
        bodyMesh,
        bodyMat,
        rimMat,
        labelSprite,
        labelCanvas,
        labelTex,
        headGroup,
        tokenGroup,
        basePos,
        explodeOffset,
      });
      this.graphGroup.add(group);
    }
  }

  private rebuildHeadSlices(nv: NodeVisual, heads: 2 | 4): void {
    if (!nv.headGroup) return;
    while (nv.headGroup.children.length > 0) {
      const ch = nv.headGroup.children.pop()!;
      if (ch instanceof THREE.Mesh) {
        ch.geometry.dispose();
        (ch.material as THREE.Material).dispose();
      }
    }
    const [sx, sy, sz] = nv.spec.size;
    const gap = 0.08;
    const totalDepth = sz * 0.8;
    const sliceD = (totalDepth - gap * (heads - 1)) / heads;
    const finGeo = new THREE.BoxGeometry(sx * 0.72, sy * 0.72, sliceD);
    for (let h = 0; h < heads; h++) {
      const hueShift = h / Math.max(1, heads - 1);
      const col = new THREE.Color(nv.spec.color).offsetHSL((hueShift - 0.5) * 0.08, 0.12, 0.12);
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.45,
        roughness: 0.2,
        metalness: 0.4,
      });
      const fin = new THREE.Mesh(finGeo.clone(), mat);
      fin.position.z = -totalDepth / 2 + sliceD / 2 + h * (sliceD + gap);
      nv.headGroup.add(fin);
    }
    finGeo.dispose();
  }

  private rebuildTokenStack(nv: NodeVisual, count: number): void {
    if (!nv.tokenGroup) return;
    while (nv.tokenGroup.children.length > 0) {
      const ch = nv.tokenGroup.children.pop()!;
      if (ch instanceof THREE.Mesh) {
        ch.geometry.dispose();
        (ch.material as THREE.Material).dispose();
      }
    }
    const isHist = nv.spec.kind === 'token_h';
    // Represent actual bucket count visually (capped nicely at 12 rows per bar, scaled proportionally).
    const maxCount = isHist ? 64 : 96;
    const bars = Math.max(2, Math.round((count / maxCount) * 14));
    const [sx, sy, sz] = nv.spec.size;
    const step = sz / bars;
    const geo = new THREE.BoxGeometry(sx * 0.86, sy * 0.14, step * 0.68);
    for (let i = 0; i < bars; i++) {
      const mat = new THREE.MeshStandardMaterial({
        color: nv.spec.color,
        emissive: nv.spec.color,
        emissiveIntensity: 0.35 + (i / bars) * 0.35,
        roughness: 0.3,
        metalness: 0.3,
      });
      const bar = new THREE.Mesh(geo.clone(), mat);
      bar.position.z = -sz / 2 + step / 2 + i * step;
      bar.position.y = (i % 2 === 0 ? -1 : 1) * sy * 0.18;
      nv.tokenGroup.add(bar);
    }
    geo.dispose();
  }

  private buildEdges(): void {
    const pulseGeo = new THREE.SphereGeometry(0.14, 12, 12);
    for (const spec of this.bundle.edges) {
      const from = this.nodeVisuals.get(spec.from);
      const to = this.nodeVisuals.get(spec.to);
      if (!from || !to) continue;

      const pts = [
        from.basePos.clone(),
        ...(spec.via ? spec.via.map((v) => new THREE.Vector3(...v)) : []),
        to.basePos.clone(),
      ];
      const curve = new THREE.CatmullRomCurve3(pts);
      const radius = spec.kind === 'cond' ? 0.042 : spec.kind === 'loop' ? 0.068 : spec.kind === 'god' ? 0.036 : 0.052;
      const tubeGeo = new THREE.TubeGeometry(curve, 36, radius, 8, false);
      const baseColor = new THREE.Color(EDGE_COLORS[spec.kind]);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: baseColor,
        transparent: true,
        opacity: spec.kind === 'cond' ? 0.32 : spec.kind === 'god' ? 0.25 : 0.42,
      });
      const tube = new THREE.Mesh(tubeGeo, tubeMat);
      this.graphGroup.add(tube);

      const nPulses = spec.kind === 'loop' ? 2 : 1;
      const pulseMat = new THREE.MeshBasicMaterial({ color: '#ffffff' });
      const pulses: THREE.Mesh[] = [];
      for (let i = 0; i < nPulses; i++) {
        const pm = new THREE.Mesh(pulseGeo, pulseMat);
        pm.visible = false;
        this.graphGroup.add(pm);
        pulses.push(pm);
      }

      this.edgeVisuals.push({ spec, curve, tube, tubeMat, pulses, pulseMat, baseColor });
    }
  }

  public applyParams(next: ArchSimParams, force = false): void {
    const headsChanged = force || next.heads !== this.params.heads || !this.initialized;
    const bucketChanged = force || next.bucket.id !== this.params.bucket.id || !this.initialized;
    this.params = next;

    // Loop depth rings
    this.loopRings.forEach((r, idx) => {
      const m = r.material as THREE.MeshBasicMaterial;
      m.opacity = idx < next.kLoops ? 0.62 : 0.07;
      m.color.set(idx < next.kLoops ? '#ffb703' : '#334155');
    });

    // God Critic visibility
    this.godWallGroup.visible = this.bundle.hasGodWall && next.showGodCritic;
    const godNode = this.nodeVisuals.get('god_critic');
    if (godNode) godNode.group.visible = this.bundle.hasGodWall && next.showGodCritic;

    for (const nv of this.nodeVisuals.values()) {
      drawLabelCanvas(nv.labelCanvas, nv.spec.label, nv.spec.shape(next), nv.spec.color, nv.spec.isGod);
      nv.labelTex.needsUpdate = true;

      if (headsChanged || (nv.headGroup && nv.headGroup.children.length === 0)) {
        this.rebuildHeadSlices(nv, next.heads);
      }
      if (bucketChanged || (nv.tokenGroup && nv.tokenGroup.children.length === 0)) {
        if (nv.spec.kind === 'token_h') this.rebuildTokenStack(nv, next.bucket.h);
        if (nv.spec.kind === 'token_a') this.rebuildTokenStack(nv, next.bucket.m);
      }
    }

    for (const ev of this.edgeVisuals) {
      const isGod = ev.spec.kind === 'god';
      ev.tube.visible = !isGod || next.showGodCritic;
      if (isGod && !next.showGodCritic) {
        ev.pulses.forEach((p) => (p.visible = false));
      }
    }
  }

  public setPlaying(playing: boolean): void {
    this.playing = playing;
  }

  public setSpeed(speed: number): void {
    this.speed = speed;
  }

  public setLockedStage(stage: number | null): void {
    this.lockedStage = stage;
  }

  public resetCamera(): void {
    this.camera.position.set(0.0, 9.0, 35.5);
    this.controls.target.set(-0.4, 0.0, 0.5);
    this.controls.update();
  }

  public selectNodeById(id: string | null): void {
    this.selectedId = id;
    const found = id ? this.nodeVisuals.get(id)?.spec ?? null : null;
    this.callbacks.onSelectNode(found);
  }

  private bindEvents(): void {
    window.addEventListener('resize', this.handleResize);
    this.renderer.domElement.addEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.addEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.addEventListener('pointerup', this.handlePointerUp);
  }

  private downPos = { x: 0, y: 0 };

  private handleResize = (): void => {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private updatePointer(ev: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private pickNodeId(): string | null {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const visibleHits = this.hitMeshes.filter((m) => m.parent?.visible !== false);
    const hits = this.raycaster.intersectObjects(visibleHits, false);
    if (hits.length === 0) return null;
    return (hits[0].object.userData as { nodeId?: string }).nodeId ?? null;
  }

  private handlePointerMove = (ev: PointerEvent): void => {
    this.updatePointer(ev);
    this.hoveredId = this.pickNodeId();
    this.renderer.domElement.style.cursor = this.hoveredId ? 'pointer' : 'grab';
  };

  private handlePointerDown = (ev: PointerEvent): void => {
    this.downPos = { x: ev.clientX, y: ev.clientY };
  };

  private handlePointerUp = (ev: PointerEvent): void => {
    const dist = Math.hypot(ev.clientX - this.downPos.x, ev.clientY - this.downPos.y);
    if (dist > 6) return; // drag orbit, not click
    this.updatePointer(ev);
    const id = this.pickNodeId();
    this.selectNodeById(id);
  };

  private tick = (now: number): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.tick);
    const dt = Math.min(0.05, (now - this.lastTs) / 1000);
    this.lastTs = now;

    if (this.playing) this.simTime += dt * this.speed;

    // Total forward timeline: stage 0,1,2, then K iterations of stage 3, then 4,5,6.
    const K = this.params.kLoops;
    const timelineSlots = 3 + K + 3; // total virtual seconds (each slot = 1.0s)
    const phasePos = this.simTime % timelineSlots;

    let activeStage: number;
    let loopIdx = 0;
    if (this.lockedStage !== null) {
      activeStage = this.lockedStage;
      loopIdx = activeStage === 3 ? Math.floor(this.simTime) % K : 0;
    } else if (phasePos < 3) {
      activeStage = Math.floor(phasePos);
    } else if (phasePos < 3 + K) {
      activeStage = 3;
      loopIdx = Math.floor(phasePos - 3);
    } else {
      activeStage = 4 + Math.floor(phasePos - (3 + K));
    }
    const slotFrac = phasePos - Math.floor(phasePos);

    const reportKey = `${activeStage}:${loopIdx}:${K}`;
    if (reportKey !== this.lastReportedKey) {
      this.lastReportedKey = reportKey;
      this.callbacks.onStageTick(activeStage, loopIdx, K);
    }

    // Smoothly interpolate explode view
    const exp = this.params.explode;
    for (const nv of this.nodeVisuals.values()) {
      const target = nv.basePos.clone().addScaledVector(nv.explodeOffset, exp);
      nv.group.position.lerp(target, Math.min(1, dt * 8));

      const isSelected = nv.spec.id === this.selectedId;
      const isHovered = nv.spec.id === this.hoveredId;
      const isStageActive = nv.spec.stage === activeStage;
      const targetEmissive = isSelected ? 0.85 : isHovered ? 0.62 : isStageActive ? 0.55 : nv.spec.isGod ? 0.1 : 0.18;
      nv.bodyMat.emissiveIntensity += (targetEmissive - nv.bodyMat.emissiveIntensity) * Math.min(1, dt * 10);
      nv.rimMat.opacity = isSelected || isHovered ? 1.0 : isStageActive ? 0.95 : 0.52;

      const scaleTarget = isSelected ? 1.06 : isHovered ? 1.03 : isStageActive ? 1.02 : 1.0;
      nv.group.scale.lerp(new THREE.Vector3(scaleTarget, scaleTarget, scaleTarget), Math.min(1, dt * 10));
    }

    // Animate loop rings gently when stage 3 is active
    this.loopRings.forEach((ring, idx) => {
      if (idx < K) {
        const isCurrent = activeStage === 3 && idx === loopIdx;
        const m = ring.material as THREE.MeshBasicMaterial;
        m.opacity = isCurrent ? 0.95 : activeStage === 3 ? 0.48 : 0.34;
        ring.rotation.z = this.simTime * (0.22 + idx * 0.05);
      }
    });

    // Update conduit glow & moving pulses
    const sel = this.selectedId;
    for (const ev of this.edgeVisuals) {
      if (!ev.tube.visible) continue;
      const connectedToSel = sel !== null && (ev.spec.from === sel || ev.spec.to === sel);
      const stageMatch = ev.spec.stage === activeStage;
      const targetOpacity = sel
        ? connectedToSel
          ? 0.95
          : 0.12
        : stageMatch
          ? 0.92
          : ev.spec.kind === 'cond'
            ? 0.22
            : 0.34;
      ev.tubeMat.opacity += (targetOpacity - ev.tubeMat.opacity) * Math.min(1, dt * 10);

      ev.pulses.forEach((pm, i) => {
        const shouldShow = stageMatch || connectedToSel;
        pm.visible = shouldShow;
        if (shouldShow) {
          const t = this.lockedStage !== null ? (this.simTime * 0.75 + i * 0.5) % 1 : (slotFrac + i * 0.5) % 1;
          pm.position.copy(ev.curve.getPointAt(t));
          const ps = stageMatch ? 1.15 : 0.85;
          pm.scale.setScalar(ps);
          ev.pulseMat.color.copy(ev.baseColor).offsetHSL(0, 0, 0.32);
        }
      });
    }

    this.controls.update();
    if (this.initialized) {
      this.renderer.render(this.scene, this.camera);
    }
  };

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.handleResize);
    this.renderer.domElement.removeEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this.handlePointerUp);
    this.controls.dispose();
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => m?.dispose());
      } else if (obj instanceof THREE.Sprite) {
        obj.material.map?.dispose();
        obj.material.dispose();
      }
    });
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
