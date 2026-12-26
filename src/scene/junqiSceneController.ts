import {
  ACESFilmicToneMapping,
  BufferGeometry,
  CanvasTexture,
  Color,
  DirectionalLight,
  Float32BufferAttribute,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PCFSoftShadowMap,
  PlaneGeometry,
  PointLight,
  Points,
  PointsMaterial,
  Raycaster,
  RingGeometry,
  Scene,
  SRGBColorSpace,
  Texture,
  TextureLoader,
  Vector2,
  Vector3
} from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { JunqiAudioManager } from '../audio/junqiAudio';
import {
  createDrawNegotiationState,
  DifficultyTierId,
  DrawNegotiationState,
  evaluateAiDrawOffer,
  evaluateHumanDrawRequest,
  getDifficultyTier,
  getDrawCooldownRemaining,
  hasRecentMoveRepetition,
  markAiDrawDeclined,
  markAiDrawOffered,
  markHumanDrawDeclined
} from '../core/aiDifficulty';
import { BoardGraph } from '../core/boardGraph';
import {
  ActionType,
  CombatOutcome,
  EndReason,
  GamePhase,
  NodeType,
  PieceRank,
  PlayerSlot,
  RANK_LABELS,
  Side
} from '../core/enums';
import { JunqiGameEngine } from '../core/junqiEngine';
import { BattleEvent, flipAction, GameRulesConfig, MatchStats, moveAction, MoveAction, PieceViewState } from '../core/types';
import { AIWorkerRequest, AIWorkerResponse } from '../workers/ai.worker';
import { BOARD_LAYOUT, getNodeWorldPos, getPaperHeightAt } from './boardLayout';
import { CameraViewMode, FixedCameraRig } from './cameraRig';
import {
  loadDifficultyTier,
  loadLastMove,
  loadSavedMatch,
  loadSavedRules,
  saveDifficultyTier,
  saveLastMove,
  saveMatch,
  saveRules
} from './persistence';
import { SpecialEffectsManager } from './specialEffects';
import {
  buildCurvedCourtyardSweep,
  buildFoldedPaperBoard,
  createChamferedPieceBodyGeometry,
  createSharedHitboxGeometry,
  createSharedPiecePlateGeometry
} from './meshBuilders';
import {
  createPaperBoardTextures,
  PieceTextureCache,
  releaseCanvas
} from './proceduralTextures';
import {
  getWeatherPreset,
  resolveAutoWeatherPreset,
  WeatherPreset,
  WeatherPresetId
} from './weatherPresets';

export interface SceneGameState {
  activePreset: WeatherPresetId;
  viewMode: CameraViewMode;
  phase: GamePhase;
  endReason: EndReason;
  currentTurn: PlayerSlot;
  player0Side: Side;
  player1Side: Side;
  isAiThinking: boolean;
  canUndo: boolean;
  difficultyTier: DifficultyTierId;
  pendingAiDrawOffer: boolean;
  drawCooldownRemaining: number;
  aiModelName: string | null;
  aiBackend: string | null;
  aiModelError: string | null;
  stats: MatchStats;
  remainingRedMines: number;
  remainingBlueMines: number;
  lastToast: string;
}

export interface RankCardInfo {
  side: Side;
  rank: PieceRank;
  label: string;
}

interface VisualPiece {
  pieceId: number;
  nodeIndex: number;
  isRevealed: boolean;
  visibleSide: Side | null;
  visibleRank: PieceRank | null;
  root: Group;
  pivot: Group;
  frontPlate: Mesh;
  baseY: number;
  // Flip animation
  isFlipping: boolean;
  flipProgress: number;
  flipFrom: number;
  flipTo: number;
  // Path move animation
  isMoving: boolean;
  moveProgress: number;
  moveDuration: number;
  moveWaypoints: Vector3[];
  // Selection lift state
  isSelected: boolean;
  liftAmount: number;
  // Destruction / knock-off physics animation
  isRemoving: boolean;
  removeProgress: number;
  removeVel: Vector3;
  removeSpin: Vector3;
  // Victory bounce / impact pop
  popTimer: number;
}

interface PulseBurst {
  mesh: Mesh;
  progress: number;
}

function easeOutBackGentle(t: number): number {
  const c1 = 0.8;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class JunqiSceneController {
  private readonly container: HTMLElement;
  private readonly graph = new BoardGraph();
  private readonly engine = new JunqiGameEngine(loadSavedRules());
  private readonly audio = new JunqiAudioManager();
  private readonly scene = new Scene();
  private readonly fx: SpecialEffectsManager;
  private readonly cameraRig: FixedCameraRig;
  private readonly liteMode: boolean;
  private aiModelName: string | null = null;
  private aiBackend: string | null = null;
  private aiModelError: string | null = null;
  private readonly recentAiMoves: string[] = [];
  private lastFocusNode: number | null = null;
  private shakeIntensity = 0;
  private shakeRemaining = 0;
  private readonly raycaster = new Raycaster();
  private readonly pointerNDC = new Vector2();

  private renderer: WebGPURenderer | null = null;
  private aiWorker: Worker | null = null;
  private workerRequestSeq = 0;
  private pendingAiReqId: number | null = null;
  private pendingDrawReqId: number | null = null;
  private aiTimer: number | null = null;
  private difficultyTier: DifficultyTierId = loadDifficultyTier();
  private drawState: DrawNegotiationState = createDrawNegotiationState();
  private pendingAiDrawOffer = false;
  private lastAiEval: number | null = null;

  private readonly pieceTextureCache = new PieceTextureCache();
  private readonly paperTextures = createPaperBoardTextures(this.graph);
  private readonly loadedTextures: Texture[] = [];
  private readonly sharedGeometries: BufferGeometry[] = [];
  private readonly sharedMaterials: (MeshStandardMaterial | MeshBasicMaterial | PointsMaterial)[] = [];
  private readonly frontMatCache = new Map<string, MeshStandardMaterial>();

  private readonly pieceBodyGeo: BufferGeometry;
  private readonly piecePlateGeo: PlaneGeometry;
  private readonly pieceHitboxGeo: BufferGeometry;
  private readonly pieceBodyMat: MeshStandardMaterial;
  private readonly pieceBackMat: MeshStandardMaterial;
  private readonly hitboxMat: MeshBasicMaterial;
  private readonly burstGeo: RingGeometry;

  private readonly dirLight: DirectionalLight;
  private readonly hemiLight: HemisphereLight;
  private readonly lampLight: PointLight;
  private readonly textureLoader = new TextureLoader();
  private readonly bgTextureMap = new Map<WeatherPresetId, Texture>();
  private readonly bgBackMat: MeshBasicMaterial;
  private readonly bgFrontMat: MeshBasicMaterial;

  private rainPoints: Points | null = null;
  private rainMat: PointsMaterial | null = null;
  private rainCanvas: HTMLCanvasElement | null = null;
  private rainVelocities: Float32Array = new Float32Array(0);

  // Interactive board pieces & node hitboxes
  private readonly piecesGroup = new Group();
  private readonly lastMoveGroup = new Group();
  private readonly visualPieces = new Map<number, VisualPiece>();
  private readonly removingPieces: VisualPiece[] = [];
  private readonly nodeHitboxes: Mesh[] = [];
  private readonly nodeMarkers = new Map<number, Mesh>();
  private readonly attackMarkers = new Map<number, Mesh>();
  private readonly selectedRing: Mesh;
  private readonly bursts: PulseBurst[] = [];

  private selectedNode: number | null = null;
  private legalTargetsForSelected = new Set<number>();
  private isAiThinking = false;
  private isAnimatingAction = false;
  private lastToast = '';

  // Long-press state for elder-friendly Rank Card
  private pressTimer: number | null = null;
  private pressStartPos = { x: 0, y: 0 };
  private pressDidLongTrigger = false;

  private readonly daytimeChoice: 'sunny' | 'rainy_wet' = Math.random() < 0.75 ? 'sunny' : 'rainy_wet';
  private activePreset: WeatherPreset = getWeatherPreset(resolveAutoWeatherPreset(this.daytimeChoice));
  private fromPreset: WeatherPreset = this.activePreset;
  private targetPreset: WeatherPreset = this.activePreset;
  private weatherLerp = 1;
  private readonly weatherDuration = 1.2;
  private autoWeatherTimer: number | null = null;
  private flameTime = 0;

  private rafId: number | null = null;
  private lastTime = 0;
  private disposed = false;

  private onStateChange?: (state: SceneGameState) => void;
  private onRankCard?: (info: RankCardInfo | null) => void;
  private onToast?: (text: string, kind?: 'info' | 'draw') => void;

  private readonly boundResize = () => this.handleResize();
  private readonly boundPointerDown = (e: PointerEvent) => this.handlePointerDown(e);
  private readonly boundPointerMove = (e: PointerEvent) => this.handlePointerMove(e);
  private readonly boundPointerUp = (e: PointerEvent) => this.handlePointerUp(e);

  constructor(
    container: HTMLElement,
    callbacks?: {
      liteMode?: boolean;
      onStateChange?: (state: SceneGameState) => void;
      onRankCard?: (info: RankCardInfo | null) => void;
      onToast?: (text: string, kind?: 'info' | 'draw') => void;
    }
  ) {
    this.container = container;
    this.liteMode = Boolean(callbacks?.liteMode);
    this.onStateChange = callbacks?.onStateChange;
    this.onRankCard = callbacks?.onRankCard;
    this.onToast = callbacks?.onToast;

    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    this.cameraRig = new FixedCameraRig(w, h);
    if (this.liteMode) {
      this.cameraRig.setViewMode('play', true);
    }

    this.scene.background = new Color(this.liteMode ? 0x1e1712 : this.activePreset.fogColor);
    this.scene.fog = null;

    // 3D curved L-shaped courtyard cyclorama sweep (skipped in liteMode)
    this.bgBackMat = new MeshBasicMaterial({ color: 0xffffff, depthWrite: true });
    this.bgFrontMat = new MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0,
      depthWrite: false
    });
    this.sharedMaterials.push(this.bgBackMat, this.bgFrontMat);

    if (!this.liteMode) {
      const sweepGeo = buildCurvedCourtyardSweep();
      this.sharedGeometries.push(sweepGeo);

      const sweepBack = new Mesh(sweepGeo, this.bgBackMat);
      sweepBack.position.y = -0.02;
      this.scene.add(sweepBack);

      const sweepFront = new Mesh(sweepGeo, this.bgFrontMat);
      sweepFront.position.y = -0.012;
      sweepFront.position.z = 0.02;
      this.scene.add(sweepFront);

      // Load ONLY the currently active courtyard texture on startup (saves ~80% bandwidth & ~18MB GPU VRAM!)
      this.ensureCourtyardTexture(this.activePreset.id);
    }

    // Lighting rig (flat shadow-free lighting in liteMode; full courtyard rig otherwise)
    this.hemiLight = new HemisphereLight(
      this.liteMode ? 0xf6eedf : this.activePreset.hemiSkyColor,
      this.liteMode ? 0x3b3228 : this.activePreset.hemiGroundColor,
      this.liteMode ? 1.35 : this.activePreset.hemiIntensity
    );
    this.scene.add(this.hemiLight);

    this.dirLight = new DirectionalLight(
      this.liteMode ? 0xfff5e4 : this.activePreset.dirLightColor,
      this.liteMode ? 1.05 : this.activePreset.dirLightIntensity
    );
    if (this.liteMode) {
      this.dirLight.position.set(0, 14, 4);
      this.dirLight.castShadow = false;
    } else {
      this.dirLight.position.set(...this.activePreset.dirLightPos);
      this.dirLight.castShadow = true;
      this.dirLight.shadow.mapSize.set(1024, 1024);
      this.dirLight.shadow.camera.near = 2;
      this.dirLight.shadow.camera.far = 38;
      const d = 10.5;
      this.dirLight.shadow.camera.left = -d;
      this.dirLight.shadow.camera.right = d;
      this.dirLight.shadow.camera.top = d;
      this.dirLight.shadow.camera.bottom = -d;
      this.dirLight.shadow.bias = -0.0004;
    }
    this.scene.add(this.dirLight);

    this.lampLight = new PointLight(
      this.activePreset.lampColor,
      this.liteMode ? 0 : this.activePreset.lampIntensity,
      34,
      1.25
    );
    this.lampLight.position.set(0.2, 6.2, 0.8);
    this.lampLight.castShadow = false;
    this.scene.add(this.lampLight);

    // Worn folded paper board resting directly on the courtyard dirt
    this.scene.add(buildFoldedPaperBoard(this.paperTextures));
    this.scene.add(this.piecesGroup);
    this.scene.add(this.lastMoveGroup);
    this.fx = new SpecialEffectsManager(this.scene);

    // Shared piece geometries & materials (Safari-safe <= 25 textures)
    this.pieceBodyGeo = createChamferedPieceBodyGeometry();
    this.piecePlateGeo = createSharedPiecePlateGeometry();
    this.pieceHitboxGeo = createSharedHitboxGeometry();
    this.burstGeo = new RingGeometry(0.18, 0.42, 24);
    this.burstGeo.rotateX(-Math.PI * 0.5);
    this.sharedGeometries.push(this.pieceBodyGeo, this.piecePlateGeo, this.pieceHitboxGeo, this.burstGeo);

    this.pieceBodyMat = new MeshStandardMaterial({ color: 0x3b4838, roughness: 0.38, metalness: 0.08 });
    this.pieceBackMat = new MeshStandardMaterial({
      map: this.pieceTextureCache.getBackTexture(),
      roughness: 0.54,
      metalness: 0.04
    });
    this.hitboxMat = new MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
      colorWrite: false
    });
    this.sharedMaterials.push(this.pieceBodyMat, this.pieceBackMat, this.hitboxMat);

    // Soft rectangular selection glow matching the active side's exact last-move path color
    const selGeo = new PlaneGeometry(BOARD_LAYOUT.pieceWidth + 0.26, BOARD_LAYOUT.pieceDepth + 0.24);
    selGeo.rotateX(-Math.PI * 0.5);
    const selTexCanvas = document.createElement('canvas');
    selTexCanvas.width = 128;
    selTexCanvas.height = 96;
    const sctx = selTexCanvas.getContext('2d')!;
    const sg = sctx.createRadialGradient(64, 48, 20, 64, 48, 60);
    sg.addColorStop(0, 'rgba(255,255,255,0.68)');
    sg.addColorStop(0.65, 'rgba(255,255,255,0.42)');
    sg.addColorStop(1, 'rgba(255,255,255,0)');
    sctx.fillStyle = sg;
    sctx.fillRect(0, 0, 128, 96);
    const selTex = new CanvasTexture(selTexCanvas);
    this.loadedTextures.push(selTex);
    this.sharedGeometries.push(selGeo);
    const selMat = new MeshBasicMaterial({
      color: 0xd43828,
      map: selTex,
      transparent: true,
      opacity: 0.78,
      depthWrite: false
    });
    this.sharedMaterials.push(selMat);
    this.selectedRing = new Mesh(selGeo, selMat);
    this.selectedRing.visible = false;
    this.scene.add(this.selectedRing);

    // Subtle sage dot for empty legal moves & muted crimson halo for capturable enemy pieces
    const dotGeo = new PlaneGeometry(0.46, 0.46);
    dotGeo.rotateX(-Math.PI * 0.5);
    const dotCanvas = document.createElement('canvas');
    dotCanvas.width = 64;
    dotCanvas.height = 64;
    const dctx = dotCanvas.getContext('2d')!;
    const dg = dctx.createRadialGradient(32, 32, 6, 32, 32, 26);
    dg.addColorStop(0, 'rgba(46,125,50,0.88)');
    dg.addColorStop(0.55, 'rgba(46,125,50,0.55)');
    dg.addColorStop(1, 'rgba(46,125,50,0)');
    dctx.fillStyle = dg;
    dctx.fillRect(0, 0, 64, 64);
    const dotTex = new CanvasTexture(dotCanvas);
    this.loadedTextures.push(dotTex);
    const markerMat = new MeshBasicMaterial({ map: dotTex, transparent: true, depthWrite: false });

    const atkGeo = new PlaneGeometry(BOARD_LAYOUT.pieceWidth + 0.18, BOARD_LAYOUT.pieceDepth + 0.18);
    atkGeo.rotateX(-Math.PI * 0.5);
    const atkMat = new MeshBasicMaterial({ color: 0xc62828, transparent: true, opacity: 0.36, depthWrite: false });

    this.sharedGeometries.push(dotGeo, atkGeo);
    this.sharedMaterials.push(markerMat, atkMat);

    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const pos = getNodeWorldPos(i);
      const y = getPaperHeightAt(pos.x, pos.z);

      const hb = new Mesh(this.pieceHitboxGeo, this.hitboxMat);
      hb.position.set(pos.x, y + 0.16, pos.z);
      hb.userData.nodeIndex = i;
      this.scene.add(hb);
      this.nodeHitboxes.push(hb);

      const marker = new Mesh(dotGeo, markerMat);
      marker.position.set(pos.x, y + 0.016, pos.z);
      marker.visible = false;
      this.scene.add(marker);
      this.nodeMarkers.set(i, marker);

      const atkMarker = new Mesh(atkGeo, atkMat);
      atkMarker.position.set(pos.x, y + 0.018, pos.z);
      atkMarker.visible = false;
      this.scene.add(atkMarker);
      this.attackMarkers.set(i, atkMarker);
    }

    if (!this.liteMode) {
      this.buildRainParticles();
    }

    // Initialize Web Worker for off-main-thread AI search
    this.initAIWorker();

    // Restore saved in-progress match & last move route if available
    const saved = loadSavedMatch();
    if (saved) {
      this.engine.importSnapshot(saved);
      const lastMove = loadLastMove();
      if (lastMove) {
        this.showLastMoveIndicator(lastMove);
      }
    } else {
      this.engine.startNewRandomGame();
      saveMatch(this.engine.exportSnapshot());
      saveLastMove(null);
    }
    this.rebuildBoardVisuals();
  }

  async init(): Promise<void> {
    if (this.disposed) return;

    const renderer = new WebGPURenderer({
      antialias: true,
      powerPreference: 'high-performance'
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(this.container.clientWidth || window.innerWidth, this.container.clientHeight || window.innerHeight);
    renderer.toneMapping = ACESFilmicToneMapping;
    renderer.toneMappingExposure = this.liteMode ? 1.0 : this.activePreset.exposure;
    renderer.shadowMap.enabled = !this.liteMode;
    if (!this.liteMode) {
      renderer.shadowMap.type = PCFSoftShadowMap;
    }

    await renderer.init();
    if (this.disposed) {
      renderer.dispose();
      return;
    }

    this.renderer = renderer;
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.touchAction = 'none';
    this.container.appendChild(renderer.domElement);

    window.addEventListener('resize', this.boundResize);
    renderer.domElement.addEventListener('pointerdown', this.boundPointerDown);
    window.addEventListener('pointermove', this.boundPointerMove);
    window.addEventListener('pointerup', this.boundPointerUp);
    window.addEventListener('pointercancel', this.boundPointerUp);

    if (!this.liteMode) {
      this.applyPresetInstant(this.activePreset);
    }
    this.emitState();

    // Warm up GPU pipelines & upload paper/piece textures ONCE during init (before Menu interaction!)
    // Eliminates the first-frame hitch/stutter when the user clicks "开始游戏" to look down at the board!
    const prevPos = this.cameraRig.camera.position.clone();
    const prevQuat = this.cameraRig.camera.quaternion.clone();
    this.cameraRig.camera.position.set(0, 18, 0.01);
    this.cameraRig.camera.lookAt(0, 0, 0);
    renderer.render(this.scene, this.cameraRig.camera);
    this.cameraRig.camera.position.copy(prevPos);
    this.cameraRig.camera.quaternion.copy(prevQuat);

    if (!this.liteMode) {
      // Check local clock every 60s to smoothly cross-fade courtyard mood across dawn/day/dusk/night
      this.autoWeatherTimer = window.setInterval(() => {
        if (this.disposed) return;
        const desired = resolveAutoWeatherPreset(this.daytimeChoice);
        if (desired !== this.targetPreset.id) {
          this.setWeatherPreset(desired);
        }
      }, 60_000);
    }

    this.lastTime = performance.now();
    this.loop(this.lastTime);
  }

  // --- Public UI Controls ---

  setViewMode(mode: CameraViewMode): void {
    this.audio.unlock();
    if (mode === 'menu') {
      this.cancelPendingAI();
    }
    this.cameraRig.setViewMode(mode);
    this.clearSelection();
    this.emitState();
    // If resumed mid-match on AI's turn, kick off AI move automatically
    if (mode === 'play' && this.engine.rules.isPvE && this.engine.phase === GamePhase.Playing && this.engine.currentTurn === PlayerSlot.Player1 && !this.isAiThinking) {
      this.scheduleAIMove();
    }
  }

  startNewGame(): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.isAnimatingAction = false;
    this.clearSelection();
    this.fx.clearAll();
    this.clearLastMoveIndicator();
    this.cameraRig.setDramaticTilt(false);
    this.resetMatchLearningCounters();
    this.engine.startNewRandomGame();
    saveMatch(this.engine.exportSnapshot());
    saveLastMove(null);
    this.rebuildBoardVisuals();
    this.emitState();
  }

  setWeatherPreset(id: WeatherPresetId): void {
    if (this.liteMode) return;
    this.audio.unlock();
    const next = getWeatherPreset(id);
    if (next.id === this.targetPreset.id && this.weatherLerp >= 1) return;

    this.fromPreset = this.sampleCurrentInterpolatedPreset();
    this.targetPreset = next;
    this.weatherLerp = 0;
    this.activePreset = next;

    this.ensureCourtyardTexture(next.id);
    const backTex = this.bgTextureMap.get(this.fromPreset.id);
    const frontTex = this.bgTextureMap.get(next.id);
    if (backTex) {
      this.bgBackMat.map = backTex;
      this.bgBackMat.needsUpdate = true;
    }
    if (frontTex) {
      this.bgFrontMat.map = frontTex;
      this.bgFrontMat.needsUpdate = true;
    }
    this.bgFrontMat.opacity = 0;
    this.emitState();
  }

  setDifficultyTier(tier: DifficultyTierId): void {
    this.difficultyTier = tier;
    saveDifficultyTier(tier);
    const spec = getDifficultyTier(tier);
    this.showToast(`已切换难度：${spec.label}（${spec.shortDesc}）`);
    this.emitState();
  }

  getDifficultyTier(): DifficultyTierId {
    return this.difficultyTier;
  }

  async loadLocalOnnxModel(file: File): Promise<void> {
    if (!this.aiWorker) {
      this.aiModelError = '当前环境不支持 Web Worker';
      this.emitState();
      return;
    }
    try {
      this.aiModelError = null;
      const buffer = await file.arrayBuffer();
      const req: AIWorkerRequest = {
        type: 'load_model',
        modelName: file.name,
        buffer
      };
      this.aiWorker.postMessage(req, [buffer]);
    } catch {
      this.aiModelError = '读取本地模型文件失败';
      this.emitState();
    }
  }

  restoreDefaultModel(): void {
    if (!this.aiWorker) return;
    const req: AIWorkerRequest = this.liteMode
      ? { type: 'init_default_model', urls: ['/models/junqi_s5_egg_int4.jzw'] }
      : { type: 'init_default_model' };
    this.aiWorker.postMessage(req);
    this.showToast('正在恢复默认神经网络 AI');
  }

  updateRules(partial: Partial<GameRulesConfig>): void {
    Object.assign(this.engine.rules, partial);
    saveRules(this.engine.rules);
    this.emitState();
  }

  getRules(): GameRulesConfig {
    return { ...this.engine.rules };
  }

  undoMove(): void {
    this.audio.unlock();
    if (this.isAiThinking || this.isAnimatingAction) return;
    if (this.engine.undo()) {
      this.pendingAiDrawOffer = false;
      this.pendingDrawReqId = null;
      this.clearSelection();
      this.fx.clearAll();
      this.clearLastMoveIndicator();
      this.cameraRig.setDramaticTilt(false);
      this.rebuildBoardVisuals();
      saveMatch(this.engine.exportSnapshot());
      saveLastMove(null);
      this.audio.playSelect();
      this.showToast('已悔棋');
      this.emitState();
    } else {
      this.showToast('当前无法悔棋');
    }
  }

  resign(): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.engine.resign(PlayerSlot.Player0);
    saveMatch(this.engine.exportSnapshot());
    this.cameraRig.setDramaticTilt(true);
    this.audio.playResult(false);
    this.emitState();
  }

  agreeDraw(toastMessage = '双方求和'): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.pendingAiDrawOffer = false;
    this.pendingDrawReqId = null;
    this.drawState = createDrawNegotiationState();
    this.engine.agreeDraw();
    saveMatch(this.engine.exportSnapshot());
    this.cameraRig.setDramaticTilt(true);
    this.showToast(toastMessage, 'draw');
    this.emitState();
  }

  requestDraw(): void {
    this.audio.unlock();
    if (this.engine.phase !== GamePhase.Playing) return;
    if (this.pendingAiDrawOffer) {
      this.acceptAiDrawOffer();
      return;
    }
    if (this.pendingDrawReqId !== null) return;

    const tier = getDifficultyTier(this.difficultyTier);
    const preCheck = evaluateHumanDrawRequest({
      state: this.drawState,
      tier,
      totalSteps: this.engine.stats.totalSteps,
      stepsSinceLastCapture: this.engine.stats.stepsSinceLastCapture,
      aiEval: this.lastAiEval ?? 0
    });
    if (preCheck.reason === 'early' || preCheck.reason === 'cooldown') {
      this.showToast(preCheck.toast, 'draw');
      this.emitState();
      return;
    }

    if (!this.aiWorker || !this.aiModelName) {
      this.showToast('AI 模型尚未就绪，请稍后再试', 'draw');
      this.emitState();
      return;
    }

    const reqId = ++this.workerRequestSeq;
    this.pendingDrawReqId = reqId;
    const req: AIWorkerRequest = {
      type: 'evaluate',
      requestId: reqId,
      snapshot: this.engine.exportSnapshot(),
      rules: { ...this.engine.rules },
      difficulty: this.difficultyTier,
      recentMoves: [...this.recentAiMoves],
      lastFocusNode: this.lastFocusNode
    };
    this.aiWorker.postMessage(req);
  }

  acceptAiDrawOffer(): void {
    if (!this.pendingAiDrawOffer || this.engine.phase !== GamePhase.Playing) return;
    this.agreeDraw();
  }

  declineAiDrawOffer(): void {
    if (!this.pendingAiDrawOffer) return;
    this.pendingAiDrawOffer = false;
    this.drawState = markAiDrawDeclined(this.drawState, this.engine.stats.totalSteps);
    this.showToast('已拒绝求和，继续战斗', 'draw');
    this.emitState();
  }

  private applyHumanDrawDecision(aiEval: number): void {
    const tier = getDifficultyTier(this.difficultyTier);
    const decision = evaluateHumanDrawRequest({
      state: this.drawState,
      tier,
      totalSteps: this.engine.stats.totalSteps,
      stepsSinceLastCapture: this.engine.stats.stepsSinceLastCapture,
      aiEval
    });
    if (decision.accepted) {
      this.agreeDraw(decision.toast);
    } else {
      this.drawState = markHumanDrawDeclined(this.drawState, this.engine.stats.totalSteps);
      this.showToast(decision.toast, 'draw');
      this.emitState();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.cancelPendingAI();
    this.clearPressTimer();
    if (this.autoWeatherTimer !== null) {
      window.clearInterval(this.autoWeatherTimer);
      this.autoWeatherTimer = null;
    }
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    this.aiWorker?.terminate();
    this.aiWorker = null;

    window.removeEventListener('resize', this.boundResize);
    window.removeEventListener('pointermove', this.boundPointerMove);
    window.removeEventListener('pointerup', this.boundPointerUp);
    window.removeEventListener('pointercancel', this.boundPointerUp);
    if (this.renderer) {
      this.renderer.domElement.removeEventListener('pointerdown', this.boundPointerDown);
    }

    this.audio.dispose();
    this.fx.dispose();
    this.clearLastMoveIndicator();
    this.paperTextures.dispose();
    this.pieceTextureCache.dispose();

    for (const tex of this.loadedTextures) tex.dispose();
    this.loadedTextures.length = 0;

    for (const geo of this.sharedGeometries) geo.dispose();
    this.sharedGeometries.length = 0;

    for (const mat of this.sharedMaterials) mat.dispose();
    this.sharedMaterials.length = 0;

    if (this.rainCanvas) {
      releaseCanvas(this.rainCanvas);
      this.rainCanvas = null;
    }

    if (this.renderer) {
      if (this.renderer.domElement.parentNode === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
      this.renderer.dispose();
      this.renderer = null;
    }
  }

  // --- AI Worker ---

  private initAIWorker(): void {
    try {
      const worker = new Worker(new URL('../workers/ai.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = (e: MessageEvent<AIWorkerResponse>) => {
        if (this.disposed) return;
        const msg = e.data;
        if (msg.type === 'model_status') {
          this.aiModelName = msg.loaded ? msg.modelName : null;
          this.aiBackend = msg.loaded ? msg.backend : null;
          this.aiModelError = msg.error;
          this.emitState();
          if (
            msg.loaded &&
            this.cameraRig.viewMode === 'play' &&
            this.engine.rules.isPvE &&
            this.engine.phase === GamePhase.Playing &&
            this.engine.currentTurn === PlayerSlot.Player1 &&
            !this.isAiThinking
          ) {
            this.scheduleAIMove();
          }
          return;
        }
        if (msg.type === 'eval') {
          if (msg.requestId === this.pendingDrawReqId) {
            this.pendingDrawReqId = null;
            if (this.engine.phase === GamePhase.Playing) {
              if (!msg.ok) {
                this.showToast('AI 评估暂不可用，请稍后再试', 'draw');
                this.emitState();
              } else {
                const aiEval =
                  this.engine.currentTurn === PlayerSlot.Player1 ? msg.predictedEval : -msg.predictedEval;
                this.applyHumanDrawDecision(aiEval);
              }
            }
          }
          return;
        }
        if (msg.requestId === this.pendingAiReqId) {
          if (msg.error) {
            this.aiModelError = msg.error;
          }
          this.handleAIResult(msg.action, msg.predictedEval);
        }
      };
      worker.onerror = () => {
        if (this.disposed) return;
        this.aiWorker = null;
        this.aiModelName = null;
        this.aiBackend = null;
        this.aiModelError = 'AI 线程异常，请刷新页面重试';
        this.cancelPendingAI();
        this.emitState();
      };
      this.aiWorker = worker;
      const initReq: AIWorkerRequest = this.liteMode
        ? { type: 'init_default_model', urls: ['/models/junqi_s5_egg_int4.jzw'] }
        : { type: 'init_default_model' };
      worker.postMessage(initReq);
    } catch {
      this.aiWorker = null;
    }
  }

  private handleAIResult(action: MoveAction | null, predictedEval: number): void {
    this.pendingAiReqId = null;
    this.pendingDrawReqId = null;
    this.isAiThinking = false;
    if (Number.isFinite(predictedEval)) {
      this.lastAiEval = predictedEval;
    }
    if (action && this.engine.phase === GamePhase.Playing && this.engine.currentTurn === PlayerSlot.Player1) {
      if (action.type === ActionType.Move) {
        this.recentAiMoves.push(`${action.fromNode}->${action.toNode}`);
        if (this.recentAiMoves.length > 6) this.recentAiMoves.shift();
      }
      this.executeActionAndAnimate(action);
    } else {
      this.emitState();
    }
  }

  private scheduleAIMove(): void {
    if (!this.engine.rules.isPvE || this.engine.phase !== GamePhase.Playing) return;
    if (this.engine.currentTurn !== PlayerSlot.Player1) return;
    if (!this.aiWorker || !this.aiModelName) {
      this.isAiThinking = false;
      this.emitState();
      return;
    }

    this.isAiThinking = true;
    this.emitState();

    // Fast response right after player's animation finishes (140ms minimal visual cadence, zero artificial waiting)
    this.aiTimer = window.setTimeout(() => {
      this.aiTimer = null;
      if (this.disposed || this.engine.phase !== GamePhase.Playing || this.engine.currentTurn !== PlayerSlot.Player1) {
        this.isAiThinking = false;
        this.emitState();
        return;
      }
      if (!this.aiWorker || !this.aiModelName) {
        this.isAiThinking = false;
        this.emitState();
        return;
      }
      const reqId = ++this.workerRequestSeq;
      this.pendingAiReqId = reqId;
      const req: AIWorkerRequest = {
        type: 'decide',
        requestId: reqId,
        snapshot: this.engine.exportSnapshot(),
        rules: { ...this.engine.rules },
        difficulty: this.difficultyTier,
        recentMoves: [...this.recentAiMoves],
        lastFocusNode: this.lastFocusNode
      };
      this.aiWorker.postMessage(req);
    }, 140);
  }

  private cancelPendingAI(): void {
    if (this.aiTimer !== null) {
      window.clearTimeout(this.aiTimer);
      this.aiTimer = null;
    }
    this.pendingAiReqId = null;
    this.pendingDrawReqId = null;
    this.isAiThinking = false;
  }

  // --- Board Visual Sync (strictly consumes projected board state!) ---

  private getFrontMat(side: Side, rank: PieceRank): MeshStandardMaterial {
    const key = `${side}_${rank}`;
    const existing = this.frontMatCache.get(key);
    if (existing) return existing;
    const mat = new MeshStandardMaterial({
      map: this.pieceTextureCache.getFrontTexture(side, rank),
      roughness: 0.46,
      metalness: 0.02
    });
    this.frontMatCache.set(key, mat);
    this.sharedMaterials.push(mat);
    return mat;
  }

  private rebuildBoardVisuals(): void {
    while (this.piecesGroup.children.length > 0) {
      this.piecesGroup.remove(this.piecesGroup.children[0]);
    }
    this.visualPieces.clear();
    this.removingPieces.length = 0;

    // Strictly read from BoardViewProjector so face-down side/rank are NEVER leaked
    const projected: PieceViewState[] = this.engine.getProjectedBoard();
    const halfH = BOARD_LAYOUT.pieceHeight * 0.5;

    for (const cell of projected) {
      if (!cell.isOccupied) continue;
      const pos = getNodeWorldPos(cell.nodeIndex);
      const paperY = getPaperHeightAt(pos.x, pos.z);
      const baseY = paperY + halfH + 0.005;

      const root = new Group();
      root.position.set(pos.x, baseY, pos.z);

      const pivot = new Group();
      const bodyMesh = new Mesh(this.pieceBodyGeo, this.pieceBodyMat);
      bodyMesh.castShadow = true;
      bodyMesh.receiveShadow = true;
      pivot.add(bodyMesh);

      const frontMat =
        cell.isRevealed && cell.visibleSide !== null && cell.visibleRank !== null
          ? this.getFrontMat(cell.visibleSide, cell.visibleRank)
          : this.pieceBackMat;

      const frontPlate = new Mesh(this.piecePlateGeo, frontMat);
      frontPlate.rotation.x = -Math.PI / 2;
      frontPlate.position.y = halfH + 0.003;
      frontPlate.receiveShadow = true;
      pivot.add(frontPlate);

      const backPlate = new Mesh(this.piecePlateGeo, this.pieceBackMat);
      backPlate.rotation.x = Math.PI / 2;
      backPlate.position.y = -halfH - 0.003;
      backPlate.receiveShadow = true;
      pivot.add(backPlate);

      pivot.rotation.x = cell.isRevealed ? 0 : Math.PI;
      root.add(pivot);

      this.piecesGroup.add(root);
      this.visualPieces.set(cell.pieceId, {
        pieceId: cell.pieceId,
        nodeIndex: cell.nodeIndex,
        isRevealed: cell.isRevealed,
        visibleSide: cell.visibleSide,
        visibleRank: cell.visibleRank,
        root,
        pivot,
        frontPlate,
        baseY,
        isFlipping: false,
        flipProgress: 1,
        flipFrom: cell.isRevealed ? 0 : Math.PI,
        flipTo: cell.isRevealed ? 0 : Math.PI,
        isMoving: false,
        moveProgress: 1,
        moveDuration: 0.38,
        moveWaypoints: [],
        isSelected: false,
        liftAmount: 0,
        isRemoving: false,
        removeProgress: 0,
        removeVel: new Vector3(),
        removeSpin: new Vector3(),
        popTimer: 0
      });
    }
  }

  private executeActionAndAnimate(action: MoveAction): void {
    const evt = this.engine.tryExecuteAction(action);
    if (!evt) return;

    saveMatch(this.engine.exportSnapshot());
    saveLastMove(evt);
    this.lastFocusNode = evt.toNode;
    this.clearSelection();
    this.showLastMoveIndicator(evt);
    this.isAnimatingAction = true;

    if (evt.actionType === ActionType.Flip) {
      const vp = this.visualPieces.get(evt.attackerPieceId);
      if (vp && evt.actorSide !== Side.None && evt.attackerRank !== null) {
        // Assign real front face ONLY now that Core engine has revealed it
        vp.isRevealed = true;
        vp.visibleSide = evt.actorSide;
        vp.visibleRank = evt.attackerRank;
        vp.frontPlate.material = this.getFrontMat(evt.actorSide, evt.attackerRank);
        vp.isFlipping = true;
        vp.flipProgress = 0;
        vp.flipFrom = Math.PI;
        vp.flipTo = 0;
      }

      this.audio.playFlip();
      if (evt.attackerRank !== null) {
        const fp = getNodeWorldPos(evt.fromNode);
        const fPos = new Vector3(fp.x, getPaperHeightAt(fp.x, fp.z) + 0.04, fp.z);
        if (evt.attackerRank === PieceRank.Flag) {
          this.fx.spawnFlagReveal(fPos, evt.actorSide);
          this.audio.playSpecialChime();
        } else if (evt.attackerRank === PieceRank.Bomb) {
          this.fx.spawnDangerReveal(fPos, true);
          this.audio.playDangerReveal(true);
        } else if (evt.attackerRank === PieceRank.Landmine) {
          this.fx.spawnDangerReveal(fPos, false);
          this.audio.playDangerReveal(false);
        } else if (evt.attackerRank === PieceRank.Commander) {
          this.fx.spawnCommanderReveal(fPos);
          this.audio.playCommanderReveal();
        } else if (evt.attackerRank === PieceRank.Engineer) {
          this.fx.spawnEngineerReveal(fPos);
          this.audio.playEngineerReveal();
        }
      }
      window.setTimeout(() => this.onActionAnimComplete(evt), 380);
    } else {
      const attackerVp = this.visualPieces.get(evt.attackerPieceId);
      const defenderVp = evt.defenderPieceId >= 0 ? this.visualPieces.get(evt.defenderPieceId) : undefined;
      const waypoints = evt.path.map((nodeIdx) => {
        const p = getNodeWorldPos(nodeIdx);
        return new Vector3(p.x, getPaperHeightAt(p.x, p.z) + BOARD_LAYOUT.pieceHeight * 0.5 + 0.005, p.z);
      });

      const dur = Math.min(0.58, Math.max(0.35, 0.24 + evt.path.length * 0.075));
      if (attackerVp && waypoints.length >= 2) {
        attackerVp.nodeIndex = evt.toNode;
        attackerVp.isMoving = true;
        attackerVp.moveProgress = 0;
        attackerVp.moveDuration = dur;
        attackerVp.moveWaypoints = waypoints;
        attackerVp.baseY = waypoints[waypoints.length - 1].y;
      }

      this.audio.playSlide(dur);

      window.setTimeout(() => {
        const tp = getNodeWorldPos(evt.toNode);
        const fp = getNodeWorldPos(evt.fromNode);
        const tPos = new Vector3(tp.x, getPaperHeightAt(tp.x, tp.z) + 0.08, tp.z);
        const dir = new Vector3(tp.x - fp.x, 0, tp.z - fp.z);
        if (dir.lengthSq() < 0.001) dir.set(0, 0, -1);
        dir.normalize();
        const perp = new Vector3(-dir.z, 0, dir.x);

        const defenderSide = evt.actorSide === Side.Red ? Side.Blue : Side.Red;
        const mineClearedNow =
          evt.defenderRank === PieceRank.Landmine &&
          (evt.outcome === CombatOutcome.AttackerWins || evt.outcome === CombatOutcome.BothDestroyed);

        if (evt.outcome === CombatOutcome.AttackerWins && defenderVp) {
          // Defender knocked tumbling along the attack vector!
          this.knockOffPiece(
            defenderVp,
            new Vector3(dir.x * 4.8 + perp.x * (Math.random() - 0.5) * 1.8, 3.8, dir.z * 4.8 + perp.z * (Math.random() - 0.5) * 1.8),
            new Vector3((Math.random() > 0.5 ? 1 : -1) * 10, (Math.random() - 0.5) * 6, (Math.random() > 0.5 ? 1 : -1) * 12)
          );
          if (attackerVp) attackerVp.popTimer = 0.28;

          if (evt.defenderRank === PieceRank.Landmine) {
            this.fx.spawnMineDisarm(tPos);
            this.audio.playMineDisarm();
          } else if (evt.defenderRank === PieceRank.Flag) {
            this.fx.spawnVictoryFlag(tPos, evt.actorSide);
            this.audio.playFlagVictory();
          } else {
            this.audio.playCapture();
            this.fx.spawnEqualClash(tPos);
            this.triggerShake(0.08, 0.14);
          }
        } else if (evt.outcome === CombatOutcome.DefenderWins && attackerVp) {
          // Attacker bounces backwards off the defender, tumbling away!
          this.knockOffPiece(
            attackerVp,
            new Vector3(-dir.x * 5.2 + perp.x * (Math.random() - 0.5) * 1.6, 4.1, -dir.z * 5.2 + perp.z * (Math.random() - 0.5) * 1.6),
            new Vector3(-11, (Math.random() - 0.5) * 6, (Math.random() > 0.5 ? 1 : -1) * 10)
          );
          if (defenderVp) defenderVp.popTimer = 0.24;
          this.audio.playCapture();
          this.spawnBurst(evt.toNode, 0xef5350);
          this.triggerShake(0.09, 0.14);
        } else if (evt.outcome === CombatOutcome.BothDestroyed) {
          // Both pieces blast apart violently in opposite tumbling arcs!
          const sideSign = Math.random() > 0.5 ? 1 : -1;
          if (attackerVp) {
            this.knockOffPiece(
              attackerVp,
              new Vector3(-dir.x * 4.2 + perp.x * sideSign * 2.8, 5.2, -dir.z * 4.2 + perp.z * sideSign * 2.8),
              new Vector3(13, 8 * sideSign, -12)
            );
          }
          if (defenderVp) {
            this.knockOffPiece(
              defenderVp,
              new Vector3(dir.x * 4.2 - perp.x * sideSign * 2.8, 5.4, dir.z * 4.2 - perp.z * sideSign * 2.8),
              new Vector3(-14, -8 * sideSign, 11)
            );
          }
          const isBombTrade = evt.attackerRank === PieceRank.Bomb || evt.defenderRank === PieceRank.Bomb;
          if (isBombTrade) {
            this.fx.spawnBombExplosion(tPos);
            this.audio.playExplosion();
            this.triggerShake(0.24, 0.28);
            this.cameraRig.triggerRollShake(6.0, 0.42);
          } else {
            this.fx.spawnEqualClash(tPos);
            this.audio.playEqualClash();
            this.triggerShake(0.14, 0.18);
          }
        } else {
          this.audio.playFlip();
        }

        // 4. All 3 enemy mines cleared!
        if (mineClearedNow && this.engine.countRemainingMines(defenderSide) === 0) {
          window.setTimeout(() => {
            if (this.disposed) return;
            this.fx.spawnAllMinesCleared(new Vector3(0, 0.12, 0));
            this.audio.playAllMinesCleared();
          }, 220);
        }

        this.onActionAnimComplete(evt);
      }, dur * 1000);
    }

    this.emitState();
  }

  private onActionAnimComplete(evt: BattleEvent): void {
    this.isAnimatingAction = false;
    if (evt.resultingPhase !== GamePhase.Playing) {
      this.cameraRig.setDramaticTilt(true);
      if (evt.resultingReason !== EndReason.FlagCaptured) {
        this.audio.playResult(evt.resultingPhase === GamePhase.Player0Win);
      }
      this.emitState();
      return;
    }

    if (evt.actor === PlayerSlot.Player0 && this.pendingAiDrawOffer) {
      this.pendingAiDrawOffer = false;
    } else if (
      evt.actor === PlayerSlot.Player1 &&
      this.engine.rules.isPvE &&
      this.lastAiEval !== null &&
      evaluateAiDrawOffer({
        state: this.drawState,
        tier: getDifficultyTier(this.difficultyTier),
        totalSteps: this.engine.stats.totalSteps,
        stepsSinceLastCapture: this.engine.stats.stepsSinceLastCapture,
        aiEval: this.lastAiEval,
        hasRepetition: hasRecentMoveRepetition(this.recentAiMoves)
      })
    ) {
      this.pendingAiDrawOffer = true;
      this.drawState = markAiDrawOffered(this.drawState, this.engine.stats.totalSteps);
    }

    this.emitState();
    if (this.engine.rules.isPvE && this.engine.currentTurn === PlayerSlot.Player1) {
      this.scheduleAIMove();
    }
  }

  private resetMatchLearningCounters(): void {
    this.recentAiMoves.length = 0;
    this.drawState = createDrawNegotiationState();
    this.pendingAiDrawOffer = false;
    this.pendingDrawReqId = null;
    this.lastAiEval = null;
    this.lastFocusNode = null;
  }

  private triggerShake(intensity: number, duration: number): void {
    this.shakeIntensity = Math.max(this.shakeIntensity, intensity);
    this.shakeRemaining = Math.max(this.shakeRemaining, duration);
  }

  private knockOffPiece(vp: VisualPiece, velocity: Vector3, spin: Vector3): void {
    this.visualPieces.delete(vp.pieceId);
    vp.isMoving = false;
    vp.isFlipping = false;
    vp.isSelected = false;
    vp.isRemoving = true;
    vp.removeProgress = 0;
    vp.removeVel.copy(velocity);
    vp.removeSpin.copy(spin);
    this.removingPieces.push(vp);
  }

  private spawnBurst(nodeIndex: number, colorHex: number): void {
    const pos = getNodeWorldPos(nodeIndex);
    const mat = new MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.9,
      depthWrite: false
    });
    const mesh = new Mesh(this.burstGeo, mat);
    mesh.position.set(pos.x, getPaperHeightAt(pos.x, pos.z) + 0.04, pos.z);
    this.scene.add(mesh);
    this.bursts.push({ mesh, progress: 0 });
  }

  // --- Selection, Legal Highlights & Hints ---

  private selectNode(nodeIndex: number): void {
    this.clearSelection();
    this.selectedNode = nodeIndex;
    const pos = getNodeWorldPos(nodeIndex);
    this.selectedRing.position.set(pos.x, getPaperHeightAt(pos.x, pos.z) + 0.016, pos.z);
    const mySide = this.engine.getSideForPlayer(this.engine.currentTurn);
    (this.selectedRing.material as MeshBasicMaterial).color.setHex(
      mySide === Side.Red ? 0xd43828 : 0x1e60b8
    );
    this.selectedRing.visible = true;

    for (const vp of this.visualPieces.values()) {
      vp.isSelected = vp.nodeIndex === nodeIndex;
    }

    const projected = this.engine.getProjectedBoard();
    const legal = this.engine.getLegalActionsForCurrentTurn();
    for (const act of legal) {
      if (act.type === ActionType.Move && act.fromNode === nodeIndex) {
        this.legalTargetsForSelected.add(act.toNode);
        const isEnemy = projected[act.toNode]?.isOccupied;
        if (isEnemy) {
          const atk = this.attackMarkers.get(act.toNode);
          if (atk) atk.visible = true;
        } else {
          const marker = this.nodeMarkers.get(act.toNode);
          if (marker) marker.visible = true;
        }
      }
    }
    this.audio.playSelect();
  }

  private clearLastMoveIndicator(): void {
    while (this.lastMoveGroup.children.length > 0) {
      const child = this.lastMoveGroup.children[0] as Mesh;
      this.lastMoveGroup.remove(child);
      child.geometry?.dispose();
      const mat = child.material as MeshBasicMaterial | undefined;
      mat?.dispose();
    }
  }

  private showLastMoveIndicator(evt: BattleEvent): void {
    this.clearLastMoveIndicator();
    const isRed = evt.actorSide === Side.Red;
    const color = isRed ? 0xd43828 : 0x1e60b8;

    // Unified visual weight matching the selected piece halo (crisp & uniform)
    const pathOpacity = 0.78;
    if (evt.actionType === ActionType.Flip) {
      const p = getNodeWorldPos(evt.fromNode);
      const geo = new PlaneGeometry(BOARD_LAYOUT.pieceWidth + 0.2, BOARD_LAYOUT.pieceDepth + 0.18);
      geo.rotateX(-Math.PI * 0.5);
      const mat = new MeshBasicMaterial({ color, transparent: true, opacity: pathOpacity, depthWrite: false });
      const mesh = new Mesh(geo, mat);
      mesh.position.set(p.x, getPaperHeightAt(p.x, p.z) + 0.015, p.z);
      this.lastMoveGroup.add(mesh);
      return;
    }

    // Move route: flat ribbon segments along evt.path (trimmed cleanly at origin ring outer edge!)
    const path = evt.path;
    if (path.length >= 2) {
      const originOuterR = 0.23;
      const lineMat = new MeshBasicMaterial({ color, transparent: true, opacity: pathOpacity, depthWrite: false });
      for (let i = 0; i < path.length - 1; i++) {
        const a = getNodeWorldPos(path[i]);
        const b = getNodeWorldPos(path[i + 1]);
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const fullLen = Math.sqrt(dx * dx + dz * dz);
        if (fullLen < 0.01) continue;

        const ux = dx / fullLen;
        const uz = dz / fullLen;
        // Trim start of the first segment so it meets the origin ring's outer rim cleanly (no poking inside!)
        const startTrim = i === 0 ? Math.min(originOuterR, fullLen * 0.45) : 0;
        const len = fullLen - startTrim;
        if (len < 0.02) continue;

        const ax = a.x + ux * startTrim;
        const az = a.z + uz * startTrim;
        const mx = (ax + b.x) * 0.5;
        const mz = (az + b.z) * 0.5;

        const segGeo = new PlaneGeometry(len, 0.16);
        segGeo.rotateX(-Math.PI * 0.5);
        const seg = new Mesh(segGeo, lineMat.clone());
        seg.position.set(mx, getPaperHeightAt(mx, mz) + 0.017, mz);
        seg.rotation.y = -Math.atan2(dz, dx);
        this.lastMoveGroup.add(seg);
      }
      lineMat.dispose();

      // Origin ring at starting node (exact same color & opacity as the route line)
      const start = getNodeWorldPos(path[0]);
      const startGeo = new RingGeometry(0.11, originOuterR, 20);
      startGeo.rotateX(-Math.PI * 0.5);
      const startMat = new MeshBasicMaterial({ color, transparent: true, opacity: pathOpacity, depthWrite: false });
      const startMesh = new Mesh(startGeo, startMat);
      startMesh.position.set(start.x, getPaperHeightAt(start.x, start.z) + 0.018, start.z);
      this.lastMoveGroup.add(startMesh);
    }

    // Destination soft rectangular glow under the landed piece (exact same color & opacity)
    const end = getNodeWorldPos(evt.toNode);
    const endGeo = new PlaneGeometry(BOARD_LAYOUT.pieceWidth + 0.2, BOARD_LAYOUT.pieceDepth + 0.18);
    endGeo.rotateX(-Math.PI * 0.5);
    const endMat = new MeshBasicMaterial({ color, transparent: true, opacity: pathOpacity, depthWrite: false });
    const endMesh = new Mesh(endGeo, endMat);
    endMesh.position.set(end.x, getPaperHeightAt(end.x, end.z) + 0.015, end.z);
    this.lastMoveGroup.add(endMesh);
  }

  private clearSelection(): void {
    this.selectedNode = null;
    this.selectedRing.visible = false;
    for (const vp of this.visualPieces.values()) {
      vp.isSelected = false;
    }
    for (const idx of this.legalTargetsForSelected) {
      const marker = this.nodeMarkers.get(idx);
      if (marker) marker.visible = false;
      const atk = this.attackMarkers.get(idx);
      if (atk) atk.visible = false;
    }
    this.legalTargetsForSelected.clear();
  }

  private showToast(text: string, kind: 'info' | 'draw' = 'info'): void {
    this.lastToast = text;
    this.onToast?.(text, kind);
  }

  // --- Pointer & Long-Press Input ---

  private pickNodeIndex(event: PointerEvent): number | null {
    if (!this.renderer) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNDC.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNDC.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNDC, this.cameraRig.camera);
    const hits = this.raycaster.intersectObjects(this.nodeHitboxes, false);
    if (hits.length === 0) return null;
    return hits[0].object.userData.nodeIndex as number;
  }

  private handlePointerDown(event: PointerEvent): void {
    this.audio.unlock();
    if (this.cameraRig.viewMode !== 'play') return;

    this.pressDidLongTrigger = false;
    this.pressStartPos = { x: event.clientX, y: event.clientY };
    this.clearPressTimer();

    const nodeIdx = this.pickNodeIndex(event);
    if (nodeIdx === null) return;

    // Schedule long-press check for large Rank Card (only on revealed pieces!)
    const projected = this.engine.getProjectedBoard()[nodeIdx];
    if (projected && projected.isOccupied && projected.isRevealed && projected.visibleSide !== null && projected.visibleRank !== null) {
      this.pressTimer = window.setTimeout(() => {
        this.pressTimer = null;
        this.pressDidLongTrigger = true;
        this.audio.playSelect();
        this.onRankCard?.({
          side: projected.visibleSide!,
          rank: projected.visibleRank!,
          label: RANK_LABELS[projected.visibleRank!]
        });
      }, 420);
    }
  }

  private handlePointerMove(event: PointerEvent): void {
    if (this.pressTimer === null) return;
    const dx = event.clientX - this.pressStartPos.x;
    const dy = event.clientY - this.pressStartPos.y;
    if (dx * dx + dy * dy > 144) {
      this.clearPressTimer();
    }
  }

  private handlePointerUp(event: PointerEvent): void {
    const wasLong = this.pressDidLongTrigger;
    this.clearPressTimer();
    this.onRankCard?.(null);

    // Ignore clicks/pointerups originating on HUD buttons or modals (prevents click-through!)
    if (!this.renderer || event.target !== this.renderer.domElement) return;
    if (wasLong || this.cameraRig.viewMode !== 'play') return;
    if (this.engine.phase !== GamePhase.Playing || this.isAiThinking || this.isAnimatingAction) return;
    if (this.engine.rules.isPvE && this.engine.currentTurn !== PlayerSlot.Player0) return;

    const nodeIdx = this.pickNodeIndex(event);
    if (nodeIdx === null) {
      this.clearSelection();
      return;
    }

    // 1. Clicking a legal target moves the selected piece!
    if (this.selectedNode !== null && this.legalTargetsForSelected.has(nodeIdx)) {
      this.executeActionAndAnimate(moveAction(this.selectedNode, nodeIdx));
      return;
    }

    // 2. Clicking a face-down piece flips it!
    const projected = this.engine.getProjectedBoard()[nodeIdx];
    if (projected && projected.isOccupied && !projected.isRevealed) {
      this.executeActionAndAnimate(flipAction(nodeIdx));
      return;
    }

    // 3. Clicking a revealed friendly piece selects it!
    const mySide = this.engine.getSideForPlayer(this.engine.currentTurn);
    if (projected && projected.isOccupied && projected.isRevealed && projected.visibleSide === mySide) {
      if (this.selectedNode === nodeIdx) {
        this.clearSelection();
      } else {
        this.selectNode(nodeIdx);
      }
      return;
    }

    this.clearSelection();
  }

  private clearPressTimer(): void {
    if (this.pressTimer !== null) {
      window.clearTimeout(this.pressTimer);
      this.pressTimer = null;
    }
  }

  // --- Courtyard Weather & Particles ---

  private ensureCourtyardTexture(id: WeatherPresetId): void {
    if (this.bgTextureMap.has(id)) return;
    const preset = getWeatherPreset(id);
    this.textureLoader.load(preset.bgUrl, (tex) => {
      if (this.disposed) {
        tex.dispose();
        return;
      }
      tex.colorSpace = SRGBColorSpace;
      this.loadedTextures.push(tex);
      this.bgTextureMap.set(preset.id, tex);

      if (preset.id === this.targetPreset.id && !this.bgBackMat.map) {
        this.bgBackMat.map = tex;
        this.bgBackMat.needsUpdate = true;
      }
      if (preset.id === this.targetPreset.id && this.weatherLerp < 1) {
        this.bgFrontMat.map = tex;
        this.bgFrontMat.needsUpdate = true;
      }
    });
  }

  private buildRainParticles(): void {
    const count = 220;
    const positions = new Float32Array(count * 3);
    const velocities = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 28;
      positions[i * 3 + 1] = Math.random() * 14 + 0.5;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 24 - 3;
      velocities[i] = 10 + Math.random() * 7;
    }

    const geo = new BufferGeometry();
    geo.setAttribute('position', new Float32BufferAttribute(positions, 3));
    this.sharedGeometries.push(geo);

    const canvas = document.createElement('canvas');
    canvas.width = 16;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    const g = ctx.createLinearGradient(8, 0, 8, 64);
    g.addColorStop(0, 'rgba(220,235,250,0)');
    g.addColorStop(0.5, 'rgba(220,235,250,0.75)');
    g.addColorStop(1, 'rgba(220,235,250,0)');
    ctx.fillStyle = g;
    ctx.fillRect(6, 0, 4, 64);
    this.rainCanvas = canvas;

    const tex = new CanvasTexture(canvas);
    this.loadedTextures.push(tex);

    const mat = new PointsMaterial({
      map: tex,
      color: 0xdce9f5,
      size: 0.42,
      transparent: true,
      opacity: this.activePreset.rainOpacity,
      depthWrite: false
    });
    this.sharedMaterials.push(mat);

    const points = new Points(geo, mat);
    this.rainPoints = points;
    this.rainMat = mat;
    this.rainVelocities = velocities;
    this.scene.add(points);
  }

  private handleResize(): void {
    if (!this.renderer) return;
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.cameraRig.resize(w, h);
    this.renderer.setSize(w, h);
  }

  private sampleCurrentInterpolatedPreset(): WeatherPreset {
    const t = easeInOutCubic(Math.min(1, this.weatherLerp));
    const lerpNum = (a: number, b: number) => a + (b - a) * t;
    const lerpColor = (a: number, b: number) => new Color(a).lerp(new Color(b), t).getHex();

    return {
      ...this.targetPreset,
      dirLightColor: lerpColor(this.fromPreset.dirLightColor, this.targetPreset.dirLightColor),
      dirLightIntensity: lerpNum(this.fromPreset.dirLightIntensity, this.targetPreset.dirLightIntensity),
      dirLightPos: [
        lerpNum(this.fromPreset.dirLightPos[0], this.targetPreset.dirLightPos[0]),
        lerpNum(this.fromPreset.dirLightPos[1], this.targetPreset.dirLightPos[1]),
        lerpNum(this.fromPreset.dirLightPos[2], this.targetPreset.dirLightPos[2])
      ],
      hemiSkyColor: lerpColor(this.fromPreset.hemiSkyColor, this.targetPreset.hemiSkyColor),
      hemiGroundColor: lerpColor(this.fromPreset.hemiGroundColor, this.targetPreset.hemiGroundColor),
      hemiIntensity: lerpNum(this.fromPreset.hemiIntensity, this.targetPreset.hemiIntensity),
      lampColor: lerpColor(this.fromPreset.lampColor, this.targetPreset.lampColor),
      lampIntensity: lerpNum(this.fromPreset.lampIntensity, this.targetPreset.lampIntensity),
      exposure: lerpNum(this.fromPreset.exposure, this.targetPreset.exposure),
      rainOpacity: lerpNum(this.fromPreset.rainOpacity, this.targetPreset.rainOpacity)
    };
  }

  private applyPresetInstant(p: WeatherPreset): void {
    this.dirLight.color.setHex(p.dirLightColor);
    this.dirLight.intensity = p.dirLightIntensity;
    this.dirLight.position.set(...p.dirLightPos);
    this.hemiLight.color.setHex(p.hemiSkyColor);
    this.hemiLight.groundColor.setHex(p.hemiGroundColor);
    this.hemiLight.intensity = p.hemiIntensity;
    this.lampLight.color.setHex(p.lampColor);
    this.lampLight.intensity = p.lampIntensity;
    if (this.scene.background instanceof Color) {
      this.scene.background.setHex(p.fogColor);
    }
    this.bgBackMat.color.setHex(p.bgTint);
    this.bgFrontMat.color.setHex(p.bgTint);
    if (this.renderer) this.renderer.toneMappingExposure = p.exposure;
    if (this.rainMat) this.rainMat.opacity = p.rainOpacity;
  }

  private updateWeather(dt: number): void {
    if (this.weatherLerp >= 1) {
      if (this.targetPreset.lampIntensity > 0.5) {
        this.flameTime += dt;
        const flicker = 1 + Math.sin(this.flameTime * 6.5) * 0.015 + Math.cos(this.flameTime * 11.7) * 0.01;
        this.lampLight.intensity = this.targetPreset.lampIntensity * flicker;
      }
      return;
    }

    this.weatherLerp = Math.min(1, this.weatherLerp + dt / this.weatherDuration);
    const t = easeInOutCubic(this.weatherLerp);
    const sample = this.sampleCurrentInterpolatedPreset();
    this.applyPresetInstant(sample);

    this.bgFrontMat.opacity = t;
    if (this.weatherLerp >= 1) {
      const targetTex = this.bgTextureMap.get(this.targetPreset.id);
      if (targetTex) {
        this.bgBackMat.map = targetTex;
        this.bgBackMat.needsUpdate = true;
      }
      this.bgFrontMat.opacity = 0;
    }
  }

  private updateAnimations(dt: number): void {
    // Piece flips & path-snapping moves
    for (const p of this.visualPieces.values()) {
      if (p.isFlipping) {
        p.flipProgress = Math.min(1, p.flipProgress + dt / 0.34);
        const eased = easeOutBackGentle(p.flipProgress);
        p.pivot.rotation.x = p.flipFrom + (p.flipTo - p.flipFrom) * Math.min(1, eased);
        p.root.position.y = p.baseY + Math.sin(p.flipProgress * Math.PI) * 0.45;
        if (p.flipProgress >= 1) {
          p.pivot.rotation.x = p.flipTo;
          p.root.position.y = p.baseY;
          p.isFlipping = false;
        }
      }

      if (p.isMoving && p.moveWaypoints.length >= 2) {
        p.moveProgress = Math.min(1, p.moveProgress + dt / p.moveDuration);
        const segCount = p.moveWaypoints.length - 1;
        const scaled = p.moveProgress * segCount;
        const idx = Math.min(segCount - 1, Math.floor(scaled));
        const localT = easeInOutCubic(scaled - idx);
        const a = p.moveWaypoints[idx];
        const b = p.moveWaypoints[idx + 1];
        p.root.position.lerpVectors(a, b, localT);
        p.root.position.y += Math.sin(localT * Math.PI) * 0.24;

        if (p.moveProgress >= 1) {
          const end = p.moveWaypoints[p.moveWaypoints.length - 1];
          p.root.position.copy(end);
          p.isMoving = false;
        }
      } else if (!p.isFlipping) {
        // Tactile physical lift + subtle scale-up when selected, or snappy victory impact pop!
        const targetLift = p.isSelected ? 1 : 0;
        p.liftAmount += (targetLift - p.liftAmount) * Math.min(1, dt * 14);
        let popBoost = 0;
        let hopBoost = 0;
        if (p.popTimer > 0) {
          p.popTimer = Math.max(0, p.popTimer - dt);
          const pt = 1 - p.popTimer / 0.28;
          const wave = Math.sin(pt * Math.PI);
          popBoost = wave * 0.18;
          hopBoost = wave * 0.22;
        }
        p.root.position.y = p.baseY + p.liftAmount * 0.3 + hopBoost;
        const sc = 1 + p.liftAmount * 0.065 + popBoost;
        p.root.scale.set(sc, sc, sc);
      }
    }

    // Knocked-off pieces fly in a lively tumbling arc with gravity & fade-out shrink
    for (let i = this.removingPieces.length - 1; i >= 0; i--) {
      const vp = this.removingPieces[i];
      vp.removeProgress = Math.min(1, vp.removeProgress + dt / 0.44);
      vp.removeVel.y -= 13.5 * dt;
      vp.root.position.addScaledVector(vp.removeVel, dt);
      vp.root.rotation.x += vp.removeSpin.x * dt;
      vp.root.rotation.y += vp.removeSpin.y * dt;
      vp.root.rotation.z += vp.removeSpin.z * dt;
      // Keep full readable size during the first half of flight, then shrink swiftly
      const shrinkT = Math.max(0, (vp.removeProgress - 0.35) / 0.65);
      const s = Math.max(0.01, 1 - shrinkT * shrinkT);
      vp.root.scale.set(s, s, s);
      if (vp.removeProgress >= 1) {
        this.piecesGroup.remove(vp.root);
        this.removingPieces.splice(i, 1);
      }
    }

    // Combat pulse burst rings
    for (let i = this.bursts.length - 1; i >= 0; i--) {
      const b = this.bursts[i];
      b.progress = Math.min(1, b.progress + dt / 0.42);
      const s = 1 + b.progress * 2.2;
      b.mesh.scale.set(s, 1, s);
      (b.mesh.material as MeshBasicMaterial).opacity = (1 - b.progress) * 0.85;
      if (b.progress >= 1) {
        this.scene.remove(b.mesh);
        (b.mesh.material as MeshBasicMaterial).dispose();
        this.bursts.splice(i, 1);
      }
    }
  }

  private updateRain(dt: number): void {
    if (!this.rainPoints || !this.rainMat || this.rainMat.opacity <= 0.01) return;
    const posAttr = this.rainPoints.geometry.getAttribute('position');
    const arr = posAttr.array as Float32Array;
    for (let i = 0; i < this.rainVelocities.length; i++) {
      arr[i * 3 + 1] -= this.rainVelocities[i] * dt;
      if (arr[i * 3 + 1] < 0.2) arr[i * 3 + 1] = 13 + Math.random() * 2;
    }
    posAttr.needsUpdate = true;
  }

  private emitState(): void {
    this.onStateChange?.({
      activePreset: this.targetPreset.id,
      viewMode: this.cameraRig.viewMode,
      phase: this.engine.phase,
      endReason: this.engine.endReason,
      currentTurn: this.engine.currentTurn,
      player0Side: this.engine.player0Side,
      player1Side: this.engine.player1Side,
      isAiThinking: this.isAiThinking,
      canUndo: this.engine.rules.allowUndo && this.engine.undoHistoryCount > 0 && !this.isAiThinking,
      difficultyTier: this.difficultyTier,
      pendingAiDrawOffer: this.pendingAiDrawOffer,
      drawCooldownRemaining: getDrawCooldownRemaining(this.drawState, this.engine.stats.totalSteps),
      aiModelName: this.aiModelName,
      aiBackend: this.aiBackend,
      aiModelError: this.aiModelError,
      stats: { ...this.engine.stats },
      remainingRedMines: this.engine.countRemainingMines(Side.Red),
      remainingBlueMines: this.engine.countRemainingMines(Side.Blue),
      lastToast: this.lastToast
    });
  }

  private loop = (now: number): void => {
    if (this.disposed || !this.renderer) return;
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;

    if (!this.liteMode) {
      this.updateWeather(dt);
    }
    this.updateAnimations(dt);
    this.fx.update(dt);
    if (!this.liteMode) {
      this.updateRain(dt);
    }
    this.cameraRig.update(dt);

    // Subtle micro-shake on bomb explosion / equal-rank clash
    if (this.shakeRemaining > 0) {
      this.shakeRemaining = Math.max(0, this.shakeRemaining - dt);
      const decay = this.shakeRemaining / 0.28;
      this.cameraRig.camera.position.x += (Math.random() - 0.5) * this.shakeIntensity * decay;
      this.cameraRig.camera.position.z += (Math.random() - 0.5) * this.shakeIntensity * decay;
      if (this.shakeRemaining <= 0) this.shakeIntensity = 0;
    }

    this.renderer.render(this.scene, this.cameraRig.camera);
    this.rafId = requestAnimationFrame(this.loop);
  };
}
