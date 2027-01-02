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
  EdgeType,
  EndReason,
  GamePhase,
  NodeType,
  PieceRank,
  PlayerSlot,
  RANK_LABELS,
  Side
} from '../core/enums';
import { JunqiGameEngine } from '../core/junqiEngine';
import {
  BattleEvent,
  flipAction,
  GameRulesConfig,
  MatchStats,
  moveAction,
  MoveAction,
  PieceViewState
} from '../core/types';
import { AIWorkerRequest, AIWorkerResponse } from '../workers/ai.worker';
import { BOARD_LAYOUT, getNodeWorldPos, worldToPaperCanvas } from './boardLayout';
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

export type CameraViewMode = 'menu' | 'play';

export interface SceneGameState {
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

interface PulseEffect {
  nodeIndex: number;
  color: string;
  age: number;
  duration: number;
  maxScale: number;
  doubleRing: boolean;
}

interface MoveAnim {
  evt: BattleEvent;
  path: readonly number[];
  side: Side;
  rank: PieceRank;
  defender: { isRevealed: boolean; side: Side | null; rank: PieceRank | null } | null;
  elapsed: number;
  duration: number;
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

const SKY_BLUE_BG = '#96d1f1';
const BOARD_FRAME_OUTER = '#594d3b';
const BOARD_FRAME_FILL = '#8c7f64';
const BOARD_FRAME_INNER = '#695a47';
const BOARD_BG = '#c7b186';
const PIECE_RED_BG = '#c91e18';
const PIECE_BLUE_BG = '#1452b8';
const PIECE_BACK_BG = '#799b2e'; // rgb(121, 155, 46)
const PIECE_BACK_BORDER = '#5c7722';
const AI_MOVE_DELAY_MS = 2000;

function hash2D(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

/**
 * Pure 2D HTML5 Canvas Junqi controller.
 * - Zero Three.js / WebGPU dependency.
 * - Zero intro/menu transition, zero flip animation: instant crisp 2D rendering matching the schematic.
 */
export class JunqiSceneController {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly boardCacheCanvas: HTMLCanvasElement;
  private readonly graph = new BoardGraph();
  private readonly engine: JunqiGameEngine;
  private readonly audio = new JunqiAudioManager();
  private readonly liteMode: boolean;

  private aiWorker: Worker | null = null;
  private workerRequestSeq = 0;
  private pendingAiReqId: number | null = null;
  private pendingDrawReqId: number | null = null;
  private aiTimer: number | null = null;
  private aiTurnStartMs = 0;
  private aiModelName: string | null = null;
  private aiBackend: string | null = null;
  private aiModelError: string | null = null;
  private difficultyTier: DifficultyTierId = loadDifficultyTier();
  private readonly recentAiMoves: string[] = [];
  private lastFocusNode: number | null = null;
  private drawState: DrawNegotiationState = createDrawNegotiationState();
  private pendingAiDrawOffer = false;
  private lastAiEval: number | null = null;

  private viewMode: CameraViewMode = 'play';
  private selectedNode: number | null = null;
  private legalTargetsForSelected = new Set<number>();
  private lastMoveEvent: BattleEvent | null = null;
  private projectedCache: PieceViewState[] = [];
  private isAiThinking = false;
  private lastToast = '';

  // Brief non-blocking 2D ring pulses + smooth 2D piece slide animation (0 rAF calls when idle)
  private readonly pulses: PulseEffect[] = [];
  private activeMove: MoveAnim | null = null;
  private rafId: number | null = null;
  private lastFrameTime = 0;

  // Layout geometry in CSS pixels & zero-alloc caches
  private viewW = 1;
  private viewH = 1;
  private dpr = 1;
  private boardX = 0;
  private boardY = 0;
  private boardW = 100;
  private boardH = 155;
  private boardScale = 1;
  private boardCacheKey = '';
  private pieceCacheKey = '';
  private canvasRectLeft = 0;
  private canvasRectTop = 0;
  private readonly nodeScreenX = new Float32Array(BoardGraph.NODE_COUNT);
  private readonly nodeScreenY = new Float32Array(BoardGraph.NODE_COUNT);
  private readonly pieceSpriteCache = new Map<string, HTMLCanvasElement>();

  // Long-press state for elder-friendly Rank Card
  private pressTimer: number | null = null;
  private pressStartPos = { x: 0, y: 0 };
  private pressDidLongTrigger = false;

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

    this.engine = new JunqiGameEngine(loadSavedRules());

    const canvas = document.createElement('canvas');
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.touchAction = 'none';
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('2D canvas context unavailable');
    }
    this.canvas = canvas;
    this.ctx = ctx;
    this.boardCacheCanvas = document.createElement('canvas');

    // Restore saved in-progress match & last move route if available
    const saved = loadSavedMatch();
    if (saved) {
      this.engine.importSnapshot(saved);
      this.lastMoveEvent = loadLastMove();
    } else {
      this.engine.startNewRandomGame();
      saveMatch(this.engine.exportSnapshot());
      saveLastMove(null);
    }

    this.refreshProjectedBoard();
    this.initAIWorker();
  }

  async init(): Promise<void> {
    if (this.disposed) return;
    this.container.appendChild(this.canvas);
    window.addEventListener('resize', this.boundResize);
    this.canvas.addEventListener('pointerdown', this.boundPointerDown);
    window.addEventListener('pointermove', this.boundPointerMove);
    window.addEventListener('pointerup', this.boundPointerUp);
    window.addEventListener('pointercancel', this.boundPointerUp);

    this.handleResize();
    this.emitState();

    // If resumed mid-match on AI's turn and model is already loaded, trigger AI right away
    if (
      this.engine.rules.isPvE &&
      this.engine.phase === GamePhase.Playing &&
      this.engine.currentTurn === PlayerSlot.Player1 &&
      this.aiModelName &&
      !this.isAiThinking
    ) {
      this.scheduleAIMove();
    }
  }

  // --- Public UI Controls ---

  setViewMode(mode: CameraViewMode): void {
    this.audio.unlock();
    this.viewMode = mode;
    this.clearSelection();
    this.emitState();
    this.render();
    if (
      mode === 'play' &&
      this.engine.rules.isPvE &&
      this.engine.phase === GamePhase.Playing &&
      this.engine.currentTurn === PlayerSlot.Player1 &&
      !this.isAiThinking
    ) {
      this.scheduleAIMove();
    }
  }

  startNewGame(): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.clearSelection();
    this.activeMove = null;
    this.pulses.length = 0;
    this.lastMoveEvent = null;
    this.resetMatchLearningCounters();
    this.engine.startNewRandomGame();
    this.refreshProjectedBoard();
    saveMatch(this.engine.exportSnapshot());
    saveLastMove(null);
    this.emitState();
    this.render();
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
    if (this.isAiThinking || this.activeMove !== null) return;
    if (this.engine.undo()) {
      this.pendingAiDrawOffer = false;
      this.pendingDrawReqId = null;
      this.clearSelection();
      this.activeMove = null;
      this.pulses.length = 0;
      this.lastMoveEvent = null;
      this.refreshProjectedBoard();
      saveMatch(this.engine.exportSnapshot());
      saveLastMove(null);
      this.audio.playSelect();
      this.showToast('已悔棋');
      this.emitState();
      this.render();
    } else {
      this.showToast('当前无法悔棋');
    }
  }

  resign(): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.activeMove = null;
    this.engine.resign(PlayerSlot.Player0);
    saveMatch(this.engine.exportSnapshot());
    this.audio.playResult(false);
    this.emitState();
    this.render();
  }

  agreeDraw(toastMessage = '双方求和'): void {
    this.audio.unlock();
    this.cancelPendingAI();
    this.pendingAiDrawOffer = false;
    this.pendingDrawReqId = null;
    this.drawState = createDrawNegotiationState();
    this.engine.agreeDraw();
    saveMatch(this.engine.exportSnapshot());
    this.showToast(toastMessage, 'draw');
    this.emitState();
    this.render();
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

  dispose(): void {
    this.disposed = true;
    this.cancelPendingAI();
    this.clearPressTimer();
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
    this.canvas.removeEventListener('pointerdown', this.boundPointerDown);

    this.audio.dispose();

    this.boardCacheCanvas.width = 0;
    this.boardCacheCanvas.height = 0;
    this.clearPieceSprites();

    if (this.canvas.parentNode === this.container) {
      this.container.removeChild(this.canvas);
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
            this.viewMode === 'play' &&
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
    if (Number.isFinite(predictedEval)) {
      this.lastAiEval = predictedEval;
    }
    const apply = () => {
      this.aiTimer = null;
      this.isAiThinking = false;
      if (this.disposed) return;
      if (action && this.engine.phase === GamePhase.Playing && this.engine.currentTurn === PlayerSlot.Player1) {
        if (action.type === ActionType.Move) {
          this.recentAiMoves.push(`${action.fromNode}->${action.toNode}`);
          if (this.recentAiMoves.length > 6) this.recentAiMoves.shift();
        }
        this.executeActionInstant(action);
      } else {
        this.emitState();
      }
    };
    const remain = Math.max(0, AI_MOVE_DELAY_MS - (performance.now() - this.aiTurnStartMs));
    if (action && remain > 0 && this.engine.phase === GamePhase.Playing && this.engine.currentTurn === PlayerSlot.Player1) {
      this.aiTimer = window.setTimeout(apply, remain);
    } else {
      apply();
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
    this.aiTurnStartMs = performance.now();
    this.emitState();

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

  private resetMatchLearningCounters(): void {
    this.recentAiMoves.length = 0;
    this.drawState = createDrawNegotiationState();
    this.pendingAiDrawOffer = false;
    this.pendingDrawReqId = null;
    this.lastAiEval = null;
    this.lastFocusNode = null;
  }

  // --- Instant Flips + Smooth 2D Sliding Move Animation ---

  private executeActionInstant(action: MoveAction): void {
    // Capture defender visual before engine mutates the board so it stays visible until attacker arrives
    const preDef =
      action.type === ActionType.Move ? this.projectedCache[action.toNode] : undefined;
    const defenderInfo =
      preDef && preDef.isOccupied
        ? { isRevealed: preDef.isRevealed, side: preDef.visibleSide, rank: preDef.visibleRank }
        : null;

    const evt = this.engine.tryExecuteAction(action);
    if (!evt) return;

    saveMatch(this.engine.exportSnapshot());
    saveLastMove(evt);
    this.refreshProjectedBoard();
    this.lastFocusNode = evt.toNode;
    this.clearSelection();
    this.lastMoveEvent = evt;

    if (evt.actionType === ActionType.Flip) {
      this.audio.playFlip();
      if (evt.attackerRank === PieceRank.Flag) {
        this.spawnPulse(evt.fromNode, evt.actorSide === Side.Red ? '#ff5252' : '#448aff', 0.45, 1.5, true);
        this.audio.playSpecialChime();
      } else if (evt.attackerRank === PieceRank.Bomb) {
        this.spawnPulse(evt.fromNode, '#ff7043', 0.42, 1.45, false);
        this.audio.playDangerReveal(true);
      } else if (evt.attackerRank === PieceRank.Landmine) {
        this.spawnPulse(evt.fromNode, '#ffa726', 0.42, 1.45, false);
        this.audio.playDangerReveal(false);
      } else if (evt.attackerRank === PieceRank.Commander) {
        this.spawnPulse(evt.fromNode, '#ffd54f', 0.5, 1.6, true);
        this.audio.playCommanderReveal();
      } else if (evt.attackerRank === PieceRank.Engineer) {
        this.spawnPulse(evt.fromNode, '#26a69a', 0.42, 1.45, false);
        this.audio.playEngineerReveal();
      }
      this.finishAction(evt);
      return;
    }

    // Smooth 2D sliding animation along evt.path for every Move / Capture
    if (evt.path.length >= 2 && evt.actorSide !== Side.None && evt.attackerRank !== null) {
      const duration = Math.min(0.68, Math.max(0.36, 0.24 + evt.path.length * 0.085));
      this.activeMove = {
        evt,
        path: evt.path,
        side: evt.actorSide,
        rank: evt.attackerRank,
        defender: defenderInfo,
        elapsed: 0,
        duration
      };
      this.audio.playSlide(duration);
      this.emitState();
      this.ensureAnimLoop();
      this.render();
      return;
    }

    this.applyMoveImpactFX(evt);
    this.finishAction(evt);
  }

  private applyMoveImpactFX(evt: BattleEvent): void {
    const defenderSide = evt.actorSide === Side.Red ? Side.Blue : Side.Red;
    const mineClearedNow =
      evt.defenderRank === PieceRank.Landmine &&
      (evt.outcome === CombatOutcome.AttackerWins || evt.outcome === CombatOutcome.BothDestroyed);

    if (evt.outcome === CombatOutcome.AttackerWins) {
      if (evt.defenderRank === PieceRank.Landmine) {
        this.spawnPulse(evt.toNode, '#66bb6a', 0.42, 1.55, true);
        this.audio.playMineDisarm();
      } else if (evt.defenderRank === PieceRank.Flag) {
        this.spawnPulse(evt.toNode, '#ffd54f', 0.6, 2.0, true);
        this.audio.playFlagVictory();
      } else {
        this.spawnPulse(evt.toNode, '#ffffff', 0.28, 1.35, false);
        this.audio.playCapture();
      }
    } else if (evt.outcome === CombatOutcome.DefenderWins) {
      this.spawnPulse(evt.toNode, '#ef5350', 0.34, 1.4, false);
      this.audio.playCapture();
    } else if (evt.outcome === CombatOutcome.BothDestroyed) {
      const isBombTrade = evt.attackerRank === PieceRank.Bomb || evt.defenderRank === PieceRank.Bomb;
      if (isBombTrade) {
        this.spawnPulse(evt.toNode, '#ff8f00', 0.48, 1.85, true);
        this.audio.playExplosion();
      } else {
        this.spawnPulse(evt.toNode, '#ffe082', 0.36, 1.45, false);
        this.audio.playEqualClash();
      }
    } else {
      this.audio.playFlip();
    }

    if (mineClearedNow && this.engine.countRemainingMines(defenderSide) === 0) {
      this.audio.playAllMinesCleared();
    }
  }

  private finishAction(evt: BattleEvent): void {
    if (evt.resultingPhase !== GamePhase.Playing) {
      if (evt.resultingReason !== EndReason.FlagCaptured) {
        this.audio.playResult(evt.resultingPhase === GamePhase.Player0Win);
      }
      this.emitState();
      this.render();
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
    this.render();
    if (this.engine.rules.isPvE && this.engine.currentTurn === PlayerSlot.Player1) {
      this.scheduleAIMove();
    }
  }

  private ensureAnimLoop(): void {
    if (this.rafId === null) {
      this.lastFrameTime = performance.now();
      this.rafId = requestAnimationFrame(this.tickAnims);
    }
  }

  private spawnPulse(nodeIndex: number, color: string, duration: number, maxScale: number, doubleRing: boolean): void {
    this.pulses.push({ nodeIndex, color, age: 0, duration, maxScale, doubleRing });
    this.ensureAnimLoop();
  }

  private tickAnims = (now: number): void => {
    this.rafId = null;
    if (this.disposed) return;
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameTime) / 1000));
    this.lastFrameTime = now;

    if (this.activeMove) {
      this.activeMove.elapsed += dt;
      if (this.activeMove.elapsed >= this.activeMove.duration) {
        const done = this.activeMove;
        this.activeMove = null;
        this.applyMoveImpactFX(done.evt);
        this.finishAction(done.evt);
      }
    }

    for (let i = this.pulses.length - 1; i >= 0; i--) {
      this.pulses[i].age += dt;
      if (this.pulses[i].age >= this.pulses[i].duration) {
        this.pulses.splice(i, 1);
      }
    }
    this.render();
    if (this.activeMove !== null || this.pulses.length > 0) {
      this.rafId = requestAnimationFrame(this.tickAnims);
    }
  };

  // --- Selection & Input ---

  private selectNode(nodeIndex: number): void {
    this.clearSelection();
    this.selectedNode = nodeIndex;
    const legal = this.engine.getLegalActionsForCurrentTurn();
    for (const act of legal) {
      if (act.type === ActionType.Move && act.fromNode === nodeIndex) {
        this.legalTargetsForSelected.add(act.toNode);
      }
    }
    this.audio.playSelect();
    this.render();
  }

  private clearSelection(): void {
    this.selectedNode = null;
    this.legalTargetsForSelected.clear();
  }

  private showToast(text: string, kind: 'info' | 'draw' = 'info'): void {
    this.lastToast = text;
    this.onToast?.(text, kind);
  }

  private refreshProjectedBoard(): void {
    this.projectedCache = this.engine.getProjectedBoard();
  }

  private clearPieceSprites(): void {
    for (const c of this.pieceSpriteCache.values()) {
      c.width = 0;
      c.height = 0;
    }
    this.pieceSpriteCache.clear();
    this.pieceCacheKey = '';
  }

  private pickNodeIndex(event: PointerEvent): number | null {
    const px = event.clientX - this.canvasRectLeft;
    const py = event.clientY - this.canvasRectTop;
    const halfW = BOARD_LAYOUT.hitboxWidth * this.boardScale * 0.5;
    const halfH = BOARD_LAYOUT.hitboxDepth * this.boardScale * 0.5;

    let best: number | null = null;
    let bestD2 = Infinity;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const dx = Math.abs(px - this.nodeScreenX[i]);
      const dy = Math.abs(py - this.nodeScreenY[i]);
      if (dx <= halfW && dy <= halfH) {
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = i;
        }
      }
    }
    return best;
  }

  private handlePointerDown(event: PointerEvent): void {
    this.audio.unlock();
    if (this.viewMode !== 'play') return;

    this.pressDidLongTrigger = false;
    this.pressStartPos = { x: event.clientX, y: event.clientY };
    this.clearPressTimer();

    const nodeIdx = this.pickNodeIndex(event);
    if (nodeIdx === null) return;

    const projected = this.projectedCache[nodeIdx];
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

    if (event.target !== this.canvas) return;
    if (wasLong || this.viewMode !== 'play') return;
    if (this.engine.phase !== GamePhase.Playing || this.isAiThinking || this.activeMove !== null) return;
    if (this.engine.rules.isPvE && this.engine.currentTurn !== PlayerSlot.Player0) return;

    const nodeIdx = this.pickNodeIndex(event);
    if (nodeIdx === null) {
      if (this.selectedNode !== null) {
        this.clearSelection();
        this.render();
      }
      return;
    }

    // 1. Clicking a legal target moves the selected piece
    if (this.selectedNode !== null && this.legalTargetsForSelected.has(nodeIdx)) {
      this.executeActionInstant(moveAction(this.selectedNode, nodeIdx));
      return;
    }

    // 2. Clicking a face-down piece flips it instantaneously
    const projected = this.projectedCache[nodeIdx];
    if (projected && projected.isOccupied && !projected.isRevealed) {
      this.executeActionInstant(flipAction(nodeIdx));
      return;
    }

    // 3. Clicking a revealed friendly piece selects it
    const mySide = this.engine.getSideForPlayer(this.engine.currentTurn);
    if (projected && projected.isOccupied && projected.isRevealed && projected.visibleSide === mySide) {
      if (this.selectedNode === nodeIdx) {
        this.clearSelection();
        this.render();
      } else {
        this.selectNode(nodeIdx);
      }
      return;
    }

    if (this.selectedNode !== null) {
      this.clearSelection();
      this.render();
    }
  }

  private clearPressTimer(): void {
    if (this.pressTimer !== null) {
      window.clearTimeout(this.pressTimer);
      this.pressTimer = null;
    }
  }

  // --- Pure 2D HiDPI Board & Piece Rendering ---

  private handleResize(): void {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.viewW = w;
    this.viewH = h;
    this.dpr = dpr;

    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));

    const isWide = w / Math.max(1, h) >= 0.95;
    const padLeft = 16;
    const padRight = isWide ? 116 : 16;
    const padTop = isWide ? 18 : 72;
    const padBottom = 18;

    const availW = Math.max(120, w - padLeft - padRight);
    const availH = Math.max(180, h - padTop - padBottom);
    const aspect = BOARD_LAYOUT.paperWidth / BOARD_LAYOUT.paperDepth;

    let bw = availW;
    let bh = bw / aspect;
    if (bh > availH) {
      bh = availH;
      bw = bh * aspect;
    }

    this.boardW = bw;
    this.boardH = bh;
    this.boardX = padLeft + (availW - bw) * 0.5;
    this.boardY = padTop + (availH - bh) * 0.5;
    this.boardScale = bw / BOARD_LAYOUT.paperWidth;

    const rect = this.canvas.getBoundingClientRect();
    this.canvasRectLeft = rect.left;
    this.canvasRectTop = rect.top;

    // Precompute screen coordinates for all 60 nodes once per resize (zero allocs per frame)
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const pos = getNodeWorldPos(i);
      const { cx, cy } = worldToPaperCanvas(pos.x, pos.z, bw, bh);
      this.nodeScreenX[i] = this.boardX + cx;
      this.nodeScreenY[i] = this.boardY + cy;
    }

    this.ensureBoardCache();
    this.ensurePieceCache();
    this.render();
  }

  private ensurePieceCache(): void {
    const pwPx = Math.max(1, Math.round(BOARD_LAYOUT.pieceWidth * this.boardScale * this.dpr));
    const phPx = Math.max(1, Math.round(BOARD_LAYOUT.pieceDepth * this.boardScale * this.dpr));
    const key = `${pwPx}x${phPx}`;
    if (this.pieceCacheKey === key) return;
    this.clearPieceSprites();
    this.pieceCacheKey = key;
  }

  private getPieceSprite(isRevealed: boolean, side: Side | null, rank: PieceRank | null): HTMLCanvasElement {
    const key = !isRevealed || side === null || rank === null ? 'back' : `${side}_${rank}`;
    const existing = this.pieceSpriteCache.get(key);
    if (existing) return existing;

    const pw = BOARD_LAYOUT.pieceWidth * this.boardScale;
    const ph = BOARD_LAYOUT.pieceDepth * this.boardScale;
    const sprite = document.createElement('canvas');
    sprite.width = Math.max(1, Math.round(pw * this.dpr));
    sprite.height = Math.max(1, Math.round(ph * this.dpr));
    const sctx = sprite.getContext('2d')!;
    sctx.scale(sprite.width / pw, sprite.height / ph);

    const borderW = Math.max(1.5, 0.032 * this.boardScale);
    const innerInset = Math.max(3, 0.072 * this.boardScale);
    const innerW = Math.max(1, 0.015 * this.boardScale);
    const fontSize = Math.round(ph * 0.58);
    const cx = pw * 0.5;
    const cy = ph * 0.5;

    if (key === 'back') {
      // Unrevealed piece back: pure solid rgb(121, 155, 46)
      sctx.fillStyle = PIECE_BACK_BG;
      sctx.fillRect(0, 0, pw, ph);
      sctx.strokeStyle = PIECE_BACK_BORDER;
      sctx.lineWidth = borderW;
      sctx.strokeRect(borderW * 0.5, borderW * 0.5, pw - borderW, ph - borderW);
    } else {
      const isRed = side === Side.Red;
      sctx.fillStyle = isRed ? PIECE_RED_BG : PIECE_BLUE_BG;
      sctx.fillRect(0, 0, pw, ph);

      // Crisp white double border
      sctx.strokeStyle = 'rgba(255,255,255,0.92)';
      sctx.lineWidth = borderW * 1.15;
      sctx.strokeRect(borderW * 0.9, borderW * 0.9, pw - borderW * 1.8, ph - borderW * 1.8);

      sctx.strokeStyle = 'rgba(255,255,255,0.45)';
      sctx.lineWidth = innerW;
      sctx.strokeRect(innerInset, innerInset, pw - innerInset * 2, ph - innerInset * 2);

      if (rank === PieceRank.Flag) {
        // Crisp vector red flag icon (🚩) with white pole & outline
        const poleX = cx - ph * 0.22;
        const topY = cy - ph * 0.30;
        const botY = cy + ph * 0.31;
        const flagW = ph * 0.56;
        const flagH = ph * 0.34;
        const lw = Math.max(2, ph * 0.065);

        sctx.beginPath();
        sctx.moveTo(poleX + lw * 0.3, topY + ph * 0.03);
        sctx.bezierCurveTo(
          poleX + flagW * 0.38, topY - ph * 0.06,
          poleX + flagW * 0.65, topY + ph * 0.12,
          poleX + flagW, topY + ph * 0.04
        );
        sctx.lineTo(poleX + flagW, topY + flagH + ph * 0.03);
        sctx.bezierCurveTo(
          poleX + flagW * 0.65, topY + flagH + ph * 0.11,
          poleX + flagW * 0.38, topY + flagH - ph * 0.07,
          poleX + lw * 0.3, topY + flagH + ph * 0.02
        );
        sctx.closePath();
        sctx.fillStyle = '#ff261b';
        sctx.fill();
        sctx.strokeStyle = '#ffffff';
        sctx.lineWidth = Math.max(1.8, ph * 0.045);
        sctx.lineJoin = 'round';
        sctx.stroke();

        sctx.strokeStyle = '#ffffff';
        sctx.lineWidth = lw;
        sctx.lineCap = 'round';
        sctx.beginPath();
        sctx.moveTo(poleX, topY);
        sctx.lineTo(poleX, botY);
        sctx.stroke();

        sctx.fillStyle = '#ffd54f';
        sctx.beginPath();
        sctx.arc(poleX, topY - lw * 0.25, lw * 0.72, 0, Math.PI * 2);
        sctx.fill();

        sctx.beginPath();
        sctx.moveTo(poleX - lw * 1.3, botY);
        sctx.lineTo(poleX + lw * 1.3, botY);
        sctx.stroke();
      } else {
        sctx.fillStyle = '#ffffff';
        sctx.font = `900 ${fontSize}px "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif`;
        sctx.textAlign = 'center';
        sctx.textBaseline = 'middle';
        sctx.fillText(RANK_LABELS[rank!], cx, cy + Math.max(1, fontSize * 0.04));
      }
    }

    this.pieceSpriteCache.set(key, sprite);
    return sprite;
  }

  private ensureBoardCache(): void {
    const cw = Math.max(1, Math.round(this.boardW * this.dpr));
    const ch = Math.max(1, Math.round(this.boardH * this.dpr));
    const key = `${cw}x${ch}`;
    if (this.boardCacheKey === key) return;
    this.boardCacheKey = key;

    this.boardCacheCanvas.width = cw;
    this.boardCacheCanvas.height = ch;
    const bctx = this.boardCacheCanvas.getContext('2d');
    if (!bctx) return;

    // Draw board in logical 2048-tall reference coordinates for identical crispness & proportions
    const refH = 2048;
    const refW = Math.round(refH * (BOARD_LAYOUT.paperWidth / BOARD_LAYOUT.paperDepth));
    bctx.save();
    bctx.scale(cw / refW, ch / refH);

    const framePad = 24;
    bctx.fillStyle = BOARD_FRAME_FILL;
    bctx.fillRect(0, 0, refW, refH);
    bctx.strokeStyle = BOARD_FRAME_OUTER;
    bctx.lineWidth = 10;
    bctx.strokeRect(5, 5, refW - 10, refH - 10);

    bctx.fillStyle = BOARD_BG;
    bctx.fillRect(framePad, framePad, refW - framePad * 2, refH - framePad * 2);

    // Subtle clean vertical wood-tone streaks matching schematic
    bctx.save();
    bctx.beginPath();
    bctx.rect(framePad, framePad, refW - framePad * 2, refH - framePad * 2);
    bctx.clip();
    for (let i = 0; i < 64; i++) {
      const gx = framePad + hash2D(i, 1.7) * (refW - framePad * 2);
      const gw = 14 + hash2D(i, 4.3) * 44;
      const darker = hash2D(i, 7.1) > 0.5;
      bctx.fillStyle = darker ? 'rgba(128,104,68,0.055)' : 'rgba(232,216,184,0.065)';
      bctx.fillRect(gx, framePad, gw, refH - framePad * 2);
    }
    bctx.restore();

    bctx.strokeStyle = BOARD_FRAME_INNER;
    bctx.lineWidth = 5;
    bctx.strokeRect(framePad, framePad, refW - framePad * 2, refH - framePad * 2);

    // Roads (dark outline + warm cream center)
    const drawnEdges = new Set<string>();
    const roadList: Array<{ c1: { cx: number; cy: number }; c2: { cx: number; cy: number } }> = [];
    for (const node of this.graph.nodes) {
      const p1 = getNodeWorldPos(node.index);
      const c1 = worldToPaperCanvas(p1.x, p1.z, refW, refH);
      for (const e of node.edges) {
        if (e.type !== EdgeType.Road) continue;
        const k = node.index < e.to ? `${node.index}-${e.to}` : `${e.to}-${node.index}`;
        if (drawnEdges.has(k)) continue;
        drawnEdges.add(k);
        const p2 = getNodeWorldPos(e.to);
        roadList.push({ c1, c2: worldToPaperCanvas(p2.x, p2.z, refW, refH) });
      }
    }
    bctx.lineCap = 'round';
    bctx.strokeStyle = '#3d3020';
    bctx.lineWidth = 15;
    for (const { c1, c2 } of roadList) {
      bctx.beginPath();
      bctx.moveTo(c1.cx, c1.cy);
      bctx.lineTo(c2.cx, c2.cy);
      bctx.stroke();
    }
    bctx.strokeStyle = '#d4be92';
    bctx.lineWidth = 7;
    for (const { c1, c2 } of roadList) {
      bctx.beginPath();
      bctx.moveTo(c1.cx, c1.cy);
      bctx.lineTo(c2.cx, c2.cy);
      bctx.stroke();
    }

    // Railways (crisp black & white alternating dashes)
    for (const node of this.graph.nodes) {
      const p1 = getNodeWorldPos(node.index);
      const c1 = worldToPaperCanvas(p1.x, p1.z, refW, refH);
      for (const e of node.edges) {
        if (e.type !== EdgeType.Railway) continue;
        const k = node.index < e.to ? `${node.index}-${e.to}` : `${e.to}-${node.index}`;
        if (drawnEdges.has(k)) continue;
        drawnEdges.add(k);
        const p2 = getNodeWorldPos(e.to);
        const c2 = worldToPaperCanvas(p2.x, p2.z, refW, refH);

        bctx.save();
        bctx.strokeStyle = '#111111';
        bctx.lineWidth = 26;
        bctx.lineCap = 'butt';
        bctx.beginPath();
        bctx.moveTo(c1.cx, c1.cy);
        bctx.lineTo(c2.cx, c2.cy);
        bctx.stroke();

        bctx.strokeStyle = '#ffffff';
        bctx.lineWidth = 16;
        bctx.setLineDash([28, 28]);
        bctx.beginPath();
        bctx.moveTo(c1.cx, c1.cy);
        bctx.lineTo(c2.cx, c2.cy);
        bctx.stroke();
        bctx.restore();
      }
    }

    // 60 Nodes
    for (const node of this.graph.nodes) {
      const pos = getNodeWorldPos(node.index);
      const { cx, cy } = worldToPaperCanvas(pos.x, pos.z, refW, refH);

      if (node.type === NodeType.Normal) {
        this.drawStationBox(bctx, cx, cy);
      } else if (node.type === NodeType.Camp) {
        bctx.fillStyle = BOARD_BG;
        bctx.beginPath();
        bctx.arc(cx, cy, 62, 0, Math.PI * 2);
        bctx.fill();

        bctx.strokeStyle = '#2f3a18';
        bctx.lineWidth = 36;
        bctx.beginPath();
        bctx.arc(cx, cy, 46, 0, Math.PI * 2);
        bctx.stroke();

        bctx.strokeStyle = '#9ac047';
        bctx.lineWidth = 26;
        bctx.beginPath();
        bctx.arc(cx, cy, 46, 0, Math.PI * 2);
        bctx.stroke();
      } else if (node.type === NodeType.Headquarters) {
        const tabW = 24;
        const tabH = 44;
        const rw = 122;
        for (const side of [-1, 1]) {
          const tx = side < 0 ? cx - rw * 0.5 - tabW + 2 : cx + rw * 0.5 - 2;
          bctx.fillStyle = '#e3a049';
          bctx.fillRect(tx, cy - tabH * 0.5, tabW, tabH);
          bctx.strokeStyle = '#4a3316';
          bctx.lineWidth = 4;
          bctx.strokeRect(tx, cy - tabH * 0.5, tabW, tabH);
        }
        this.drawStationBox(bctx, cx, cy);
      }
    }

    bctx.restore();
  }

  private drawStationBox(bctx: CanvasRenderingContext2D, cx: number, cy: number): void {
    const rw = 122;
    const rh = 72;
    bctx.fillStyle = PIECE_BACK_BG;
    bctx.fillRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
    bctx.strokeStyle = '#2c3815';
    bctx.lineWidth = 4;
    bctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);

    const iw = 86;
    const ih = 44;
    bctx.fillStyle = '#545a3d';
    bctx.fillRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
    bctx.strokeStyle = '#252d14';
    bctx.lineWidth = 3;
    bctx.strokeRect(cx - iw * 0.5, cy - ih * 0.5, iw, ih);
  }

  private render(): void {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // 1. Pure solid sky-blue background
    ctx.fillStyle = SKY_BLUE_BG;
    ctx.fillRect(0, 0, this.viewW, this.viewH);

    // 2. Cached HiDPI schematic board
    ctx.drawImage(this.boardCacheCanvas, this.boardX, this.boardY, this.boardW, this.boardH);

    const pw = BOARD_LAYOUT.pieceWidth * this.boardScale;
    const ph = BOARD_LAYOUT.pieceDepth * this.boardScale;

    // 3. Last-move route indicator (under pieces)
    if (this.lastMoveEvent) {
      const evt = this.lastMoveEvent;
      const color = evt.actorSide === Side.Red ? '#e53935' : '#1e60b8';
      ctx.save();
      if (evt.actionType === ActionType.Move && evt.path.length >= 2) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.85;
        ctx.lineWidth = Math.max(4, 0.14 * this.boardScale);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        evt.path.forEach((n, idx) => {
          const sx = this.nodeScreenX[n];
          const sy = this.nodeScreenY[n];
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();

        const startX = this.nodeScreenX[evt.path[0]];
        const startY = this.nodeScreenY[evt.path[0]];
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(startX, startY, Math.max(5, 0.16 * this.boardScale), 0, Math.PI * 2);
        ctx.fill();
      }
      const endX = this.nodeScreenX[evt.toNode];
      const endY = this.nodeScreenY[evt.toNode];
      const pad = Math.max(4, 0.08 * this.boardScale);
      ctx.globalAlpha = 0.92;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, 0.065 * this.boardScale);
      ctx.strokeRect(endX - pw * 0.5 - pad, endY - ph * 0.5 - pad, pw + pad * 2, ph + pad * 2);
      ctx.restore();
    }

    // 4. Selected piece outline (under pieces)
    if (this.selectedNode !== null) {
      const mySide = this.engine.getSideForPlayer(this.engine.currentTurn);
      const sx = this.nodeScreenX[this.selectedNode];
      const sy = this.nodeScreenY[this.selectedNode];
      const pad = Math.max(4, 0.09 * this.boardScale);
      ctx.save();
      ctx.strokeStyle = mySide === Side.Red ? '#ffeb3b' : '#ffe066';
      ctx.lineWidth = Math.max(3.5, 0.075 * this.boardScale);
      ctx.strokeRect(sx - pw * 0.5 - pad, sy - ph * 0.5 - pad, pw + pad * 2, ph + pad * 2);
      ctx.restore();
    }

    // 5. All pieces blitted from pre-rendered HiDPI sprite cache (zero per-frame text/bezier raster)
    const projected = this.projectedCache;
    const halfPw = pw * 0.5;
    const halfPh = ph * 0.5;
    const moveAnim = this.activeMove;

    for (let i = 0; i < projected.length; i++) {
      const cell = projected[i];
      if (!cell.isOccupied) continue;
      if (moveAnim && cell.nodeIndex === moveAnim.evt.toNode) continue;
      const sprite = this.getPieceSprite(cell.isRevealed, cell.visibleSide, cell.visibleRank);
      ctx.drawImage(sprite, this.nodeScreenX[cell.nodeIndex] - halfPw, this.nodeScreenY[cell.nodeIndex] - halfPh, pw, ph);
    }

    // Keep defender visible on target square until the sliding attacker arrives
    if (moveAnim && moveAnim.defender) {
      const d = moveAnim.defender;
      const defSprite = this.getPieceSprite(d.isRevealed, d.side, d.rank);
      const tx = this.nodeScreenX[moveAnim.evt.toNode];
      const ty = this.nodeScreenY[moveAnim.evt.toNode];
      ctx.drawImage(defSprite, tx - halfPw, ty - halfPh, pw, ph);
    }

    // Sliding moving piece drawn on top along every corner of evt.path
    if (moveAnim && moveAnim.path.length >= 2) {
      const pNorm = Math.min(1, moveAnim.elapsed / moveAnim.duration);
      const segCount = moveAnim.path.length - 1;
      const scaled = pNorm * segCount;
      const idx = Math.min(segCount - 1, Math.floor(scaled));
      const localT = easeInOutCubic(scaled - idx);
      const aNode = moveAnim.path[idx];
      const bNode = moveAnim.path[idx + 1];
      const mx = this.nodeScreenX[aNode] + (this.nodeScreenX[bNode] - this.nodeScreenX[aNode]) * localT;
      const my = this.nodeScreenY[aNode] + (this.nodeScreenY[bNode] - this.nodeScreenY[aNode]) * localT;
      const liftScale = 1 + Math.sin(pNorm * Math.PI) * 0.08;
      const mw = pw * liftScale;
      const mh = ph * liftScale;
      const moveSprite = this.getPieceSprite(true, moveAnim.side, moveAnim.rank);
      ctx.drawImage(moveSprite, mx - mw * 0.5, my - mh * 0.5, mw, mh);
    }

    // 6. Legal move dots & capturable enemy borders (over pieces for crisp readability)
    if (this.selectedNode !== null && this.legalTargetsForSelected.size > 0) {
      for (const target of this.legalTargetsForSelected) {
        const cx = this.nodeScreenX[target];
        const cy = this.nodeScreenY[target];
        const occupied = projected[target]?.isOccupied;
        if (occupied) {
          const pad = Math.max(2, 0.04 * this.boardScale);
          ctx.save();
          ctx.strokeStyle = '#ff3d00';
          ctx.lineWidth = Math.max(3, 0.065 * this.boardScale);
          ctx.strokeRect(cx - halfPw - pad, cy - halfPh - pad, pw + pad * 2, ph + pad * 2);
          ctx.restore();
        } else {
          ctx.save();
          ctx.fillStyle = 'rgba(46, 125, 50, 0.92)';
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = Math.max(1.5, 0.025 * this.boardScale);
          ctx.beginPath();
          ctx.arc(cx, cy, Math.max(6, 0.16 * this.boardScale), 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // 7. Brief non-blocking 2D ring pulses for special reveals / captures
    for (const p of this.pulses) {
      const t = Math.min(1, p.age / p.duration);
      const ease = 1 - (1 - t) * (1 - t);
      const cx = this.nodeScreenX[p.nodeIndex];
      const cy = this.nodeScreenY[p.nodeIndex];
      const r = pw * (0.42 + (p.maxScale - 0.42) * ease);
      ctx.save();
      ctx.strokeStyle = p.color;
      ctx.globalAlpha = (1 - t) * 0.9;
      ctx.lineWidth = Math.max(2.5, (1 - t) * 0.08 * this.boardScale);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      if (p.doubleRing) {
        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.72, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  private emitState(): void {
    this.onStateChange?.({
      viewMode: this.viewMode,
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
}
