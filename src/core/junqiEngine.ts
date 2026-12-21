import { BoardGraph } from './boardGraph';
import { projectBoardView } from './boardViewProjector';
import { resolveCombat } from './combatResolver';
import {
  ActionType,
  CaptureSpecialRule,
  CombatOutcome,
  DrawRule,
  EndReason,
  GamePhase,
  HeadquartersAttackRule,
  isMovableRank,
  NodeType,
  oppositeSide,
  PieceRank,
  PlayerSlot,
  Side
} from './enums';
import {
  BattleEvent,
  clonePiece,
  createDefaultRules,
  createEmptyStats,
  flipAction,
  GameRulesConfig,
  MatchStats,
  MoveAction,
  moveAction,
  Piece,
  PieceViewState
} from './types';
import { createSnapshot, GameSnapshot, UndoStack } from './undoStack';

const STANDARD_DECK: ReadonlyArray<readonly [PieceRank, number]> = [
  [PieceRank.Flag, 1],
  [PieceRank.Landmine, 3],
  [PieceRank.Bomb, 2],
  [PieceRank.Engineer, 3],
  [PieceRank.Platoon, 3],
  [PieceRank.Company, 3],
  [PieceRank.Battalion, 2],
  [PieceRank.Regiment, 2],
  [PieceRank.Brigade, 2],
  [PieceRank.Division, 2],
  [PieceRank.Corps, 1],
  [PieceRank.Commander, 1]
];

function createSeededRng(seed?: number): () => number {
  if (seed === undefined) return Math.random;
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

export class JunqiGameEngine {
  readonly graph: BoardGraph;
  readonly rules: GameRulesConfig;
  stats: MatchStats = createEmptyStats();

  private readonly board: (Piece | null)[] = new Array(BoardGraph.NODE_COUNT).fill(null);
  private readonly undoStack = new UndoStack();

  currentTurn: PlayerSlot = PlayerSlot.Player0;
  player0Side: Side = Side.None;
  player1Side: Side = Side.None;
  phase: GamePhase = GamePhase.Playing;
  endReason: EndReason = EndReason.None;

  constructor(rules?: Partial<GameRulesConfig>, graph?: BoardGraph) {
    this.graph = graph ?? new BoardGraph();
    this.rules = createDefaultRules(rules);
  }

  get undoHistoryCount(): number {
    return this.undoStack.count;
  }

  startNewRandomGame(seed?: number): void {
    this.clearBoard();
    const rng = createSeededRng(seed);

    const pieces: Piece[] = [];
    let id = 0;
    for (const side of [Side.Red, Side.Blue]) {
      for (const [rank, count] of STANDARD_DECK) {
        for (let i = 0; i < count; i++) {
          pieces.push({
            id: id++,
            side,
            rank,
            isRevealed: false,
            isAlive: true,
            nodeIndex: -1
          });
        }
      }
    }

    const slots: number[] = [];
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      if (this.graph.nodes[i].type !== NodeType.Camp) slots.push(i);
    }

    for (let i = slots.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = slots[i];
      slots[i] = slots[j];
      slots[j] = tmp;
    }

    for (let i = 0; i < pieces.length; i++) {
      pieces[i].nodeIndex = slots[i];
      this.board[slots[i]] = pieces[i];
    }

    this.resetMatchState();
  }

  loadCustomBoard(
    pieces: ReadonlyArray<Piece>,
    currentTurn: PlayerSlot = PlayerSlot.Player0,
    player0Side: Side = Side.None
  ): void {
    this.clearBoard();
    for (const p of pieces) {
      if (!p.isAlive || !this.graph.isValidNode(p.nodeIndex)) continue;
      this.board[p.nodeIndex] = clonePiece(p);
    }
    this.resetMatchState();
    this.currentTurn = currentTurn;
    this.player0Side = player0Side;
    this.player1Side = oppositeSide(player0Side);
  }

  exportSnapshot(): GameSnapshot {
    return createSnapshot(
      this.board,
      this.currentTurn,
      this.player0Side,
      this.player1Side,
      this.phase,
      this.endReason,
      this.stats
    );
  }

  importSnapshot(snap: GameSnapshot): void {
    this.restoreSnapshot(snap);
  }

  getPieceAt(nodeIndex: number): Piece | null {
    return this.graph.isValidNode(nodeIndex) ? this.board[nodeIndex] : null;
  }

  getSideForPlayer(slot: PlayerSlot): Side {
    return slot === PlayerSlot.Player0 ? this.player0Side : this.player1Side;
  }

  getProjectedBoard(): PieceViewState[] {
    return projectBoardView(this.board);
  }

  countRemainingMines(side: Side): number {
    let count = 0;
    for (const p of this.board) {
      if (p && p.isAlive && p.side === side && p.rank === PieceRank.Landmine) count++;
    }
    return count;
  }

  getSmallestAliveMovableRank(side: Side): PieceRank | null {
    let smallest: PieceRank | null = null;
    for (const p of this.board) {
      if (!p || !p.isAlive || p.side !== side || !isMovableRank(p.rank) || p.rank === PieceRank.Bomb) continue;
      if (smallest === null || p.rank < smallest) smallest = p.rank;
    }
    return smallest;
  }

  canPieceCaptureSpecial(piece: Piece | null, rule: CaptureSpecialRule): boolean {
    if (!piece || !piece.isAlive || !isMovableRank(piece.rank)) return false;
    if (rule === CaptureSpecialRule.EngineerOnly) return piece.rank === PieceRank.Engineer;
    const smallest = this.getSmallestAliveMovableRank(piece.side);
    return smallest !== null && piece.rank === smallest;
  }

  findLegalPath(action: MoveAction): number[] | null {
    if (this.phase !== GamePhase.Playing) return null;
    if (!this.graph.isValidNode(action.fromNode) || !this.graph.isValidNode(action.toNode)) return null;

    if (action.type === ActionType.Flip) {
      const p = this.board[action.fromNode];
      if (!p || !p.isAlive || p.isRevealed) return null;
      return [action.fromNode];
    }

    const actorSide = this.getSideForPlayer(this.currentTurn);
    if (actorSide === Side.None) return null;

    const attacker = this.board[action.fromNode];
    if (!attacker || !attacker.isAlive || !attacker.isRevealed) return null;
    if (attacker.side !== actorSide) return null;
    if (!isMovableRank(attacker.rank)) return null;

    const defender = this.board[action.toNode];
    if (defender && defender.isAlive) {
      if (!defender.isRevealed) return null;
      if (defender.side === actorSide) return null;

      const targetType = this.graph.nodes[action.toNode].type;
      if (targetType === NodeType.Camp) return null;

      if (
        targetType === NodeType.Headquarters &&
        this.rules.hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag &&
        defender.rank !== PieceRank.Landmine &&
        defender.rank !== PieceRank.Flag
      ) {
        return null;
      }

      if (defender.rank === PieceRank.Flag) {
        if (this.countRemainingMines(defender.side) > 0) return null;
        if (attacker.rank === PieceRank.Bomb) return null;
        if (!this.canPieceCaptureSpecial(attacker, this.rules.flagCaptureRule)) return null;
      }
    }

    return this.graph.findPath(
      action.fromNode,
      action.toNode,
      attacker.rank === PieceRank.Engineer,
      (idx) => {
        const occ = this.board[idx];
        return occ !== null && occ.isAlive;
      }
    );
  }

  canExecuteAction(action: MoveAction): boolean {
    return this.findLegalPath(action) !== null;
  }

  getLegalActionsForCurrentTurn(): MoveAction[] {
    const list: MoveAction[] = [];
    if (this.phase !== GamePhase.Playing) return list;

    const actorSide = this.getSideForPlayer(this.currentTurn);
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = this.board[i];
      if (!p || !p.isAlive) continue;

      if (!p.isRevealed) {
        list.push(flipAction(i));
        continue;
      }

      if (actorSide === Side.None || p.side !== actorSide || !isMovableRank(p.rank)) continue;

      const targets = this.graph.getReachableNodes(
        i,
        p.rank === PieceRank.Engineer,
        (idx) => {
          const occ = this.board[idx];
          return occ !== null && occ.isAlive;
        },
        (target) => this.canExecuteAction(moveAction(i, target))
      );

      for (const target of targets) {
        list.push(moveAction(i, target));
      }
    }

    return list;
  }

  tryExecuteAction(action: MoveAction): BattleEvent | null {
    const path = this.findLegalPath(action);
    if (!path) return null;

    this.undoStack.push(this.exportSnapshot());

    const actor = this.currentTurn;
    const evt: BattleEvent = {
      actionType: action.type,
      actor,
      actorSide: Side.None,
      fromNode: action.fromNode,
      toNode: action.toNode,
      path,
      attackerPieceId: -1,
      attackerRank: null,
      defenderPieceId: -1,
      defenderRank: null,
      outcome: CombatOutcome.None,
      assignedColors: false,
      flagExposed: false,
      resultingPhase: this.phase,
      resultingReason: this.endReason
    };

    this.stats.totalSteps++;

    if (action.type === ActionType.Flip) {
      const p = this.board[action.fromNode]!;
      p.isRevealed = true;
      evt.attackerPieceId = p.id;
      evt.attackerRank = p.rank;

      if (this.player0Side === Side.None) {
        if (actor === PlayerSlot.Player0) {
          this.player0Side = p.side;
          this.player1Side = oppositeSide(p.side);
        } else {
          this.player1Side = p.side;
          this.player0Side = oppositeSide(p.side);
        }
        evt.assignedColors = true;
      }

      evt.actorSide = p.side;
      if (p.side === Side.Red) this.stats.redFlips++;
      else this.stats.blueFlips++;
      if (p.rank === PieceRank.Flag) evt.flagExposed = true;
      this.stats.stepsSinceLastCapture++;
    } else {
      const attacker = this.board[action.fromNode]!;
      const defender = this.board[action.toNode];
      evt.actorSide = attacker.side;
      evt.attackerPieceId = attacker.id;
      evt.attackerRank = attacker.rank;

      if (!defender || !defender.isAlive) {
        this.board[action.fromNode] = null;
        this.board[action.toNode] = attacker;
        attacker.nodeIndex = action.toNode;
        this.stats.stepsSinceLastCapture++;
      } else {
        evt.defenderPieceId = defender.id;
        evt.defenderRank = defender.rank;

        const canMine = this.canPieceCaptureSpecial(attacker, this.rules.mineCaptureRule);
        const canFlag = this.canPieceCaptureSpecial(attacker, this.rules.flagCaptureRule);
        const enemyMines = this.countRemainingMines(defender.side);

        const outcome = resolveCombat(attacker, defender, canMine, canFlag, enemyMines);
        evt.outcome = outcome;
        this.stats.stepsSinceLastCapture = 0;

        this.applyCombatOutcome(action.fromNode, action.toNode, attacker, defender, outcome);

        if (defender.rank === PieceRank.Flag && outcome === CombatOutcome.AttackerWins) {
          this.phase = actor === PlayerSlot.Player0 ? GamePhase.Player0Win : GamePhase.Player1Win;
          this.endReason = EndReason.FlagCaptured;
        }
      }
    }

    if (this.phase === GamePhase.Playing) {
      this.currentTurn = this.currentTurn === PlayerSlot.Player0 ? PlayerSlot.Player1 : PlayerSlot.Player0;
      this.evaluateEndConditions();
    }

    evt.resultingPhase = this.phase;
    evt.resultingReason = this.endReason;
    return evt;
  }

  undo(): boolean {
    if (!this.rules.allowUndo || this.undoStack.count === 0) return false;

    const stepsToUndo =
      this.rules.isPvE && this.currentTurn === PlayerSlot.Player0 && this.undoStack.count >= 2 ? 2 : 1;

    let snap: GameSnapshot | null = null;
    for (let i = 0; i < stepsToUndo; i++) {
      const popped = this.undoStack.pop();
      if (!popped) break;
      snap = popped;
    }

    if (!snap) return false;
    const undoCount = this.stats.undoCount + 1;
    this.restoreSnapshot(snap);
    this.stats.undoCount = undoCount;
    return true;
  }

  resign(slot: PlayerSlot): void {
    if (this.phase !== GamePhase.Playing) return;
    this.phase = slot === PlayerSlot.Player0 ? GamePhase.Player1Win : GamePhase.Player0Win;
    this.endReason = EndReason.Resigned;
  }

  agreeDraw(): void {
    if (this.phase !== GamePhase.Playing) return;
    this.phase = GamePhase.Draw;
    this.endReason = EndReason.DrawAgreed;
  }

  private applyCombatOutcome(
    from: number,
    to: number,
    attacker: Piece,
    defender: Piece,
    outcome: CombatOutcome
  ): void {
    switch (outcome) {
      case CombatOutcome.AttackerWins:
        defender.isAlive = false;
        this.board[from] = null;
        this.board[to] = attacker;
        attacker.nodeIndex = to;
        this.recordCapture(attacker.side, defender.rank);
        break;
      case CombatOutcome.DefenderWins:
        attacker.isAlive = false;
        this.board[from] = null;
        this.recordCapture(defender.side, attacker.rank);
        break;
      case CombatOutcome.BothDestroyed:
        attacker.isAlive = false;
        defender.isAlive = false;
        this.board[from] = null;
        this.board[to] = null;
        if (attacker.rank === PieceRank.Bomb) {
          if (attacker.side === Side.Red) this.stats.redBombTrades++;
          else this.stats.blueBombTrades++;
        } else if (defender.rank === PieceRank.Bomb) {
          if (defender.side === Side.Red) this.stats.redBombTrades++;
          else this.stats.blueBombTrades++;
        }
        this.recordCapture(attacker.side, defender.rank);
        this.recordCapture(defender.side, attacker.rank);
        break;
    }
  }

  private recordCapture(capturer: Side, capturedRank: PieceRank): void {
    if (capturer === Side.Red) {
      this.stats.redCaptures++;
      if (capturedRank === PieceRank.Landmine) this.stats.redMinesCleared++;
    } else if (capturer === Side.Blue) {
      this.stats.blueCaptures++;
      if (capturedRank === PieceRank.Landmine) this.stats.blueMinesCleared++;
    }
  }

  private evaluateEndConditions(): void {
    if (this.player0Side !== Side.None) {
      const p0Has = this.hasAnyAliveMovable(this.player0Side);
      const p1Has = this.hasAnyAliveMovable(this.player1Side);
      if (!p0Has && !p1Has) {
        this.phase = GamePhase.Draw;
        this.endReason = EndReason.AllMovablePiecesEliminated;
        return;
      }
      if (!p0Has) {
        this.phase = GamePhase.Player1Win;
        this.endReason = EndReason.AllMovablePiecesEliminated;
        return;
      }
      if (!p1Has) {
        this.phase = GamePhase.Player0Win;
        this.endReason = EndReason.AllMovablePiecesEliminated;
        return;
      }
    }

    if (this.getLegalActionsForCurrentTurn().length === 0) {
      this.phase = this.currentTurn === PlayerSlot.Player0 ? GamePhase.Player1Win : GamePhase.Player0Win;
      this.endReason = EndReason.StalemateNoMoves;
      return;
    }

    if (this.stats.totalSteps >= this.rules.maxTotalStepsDrawLimit) {
      this.phase = GamePhase.Draw;
      this.endReason = EndReason.DrawMaxTotalSteps1000;
      return;
    }

    if (
      this.rules.drawRule === DrawRule.NoCapture70Steps &&
      this.stats.stepsSinceLastCapture >= this.rules.noCaptureDrawLimit
    ) {
      this.phase = GamePhase.Draw;
      this.endReason = EndReason.DrawNoCapture70;
    }
  }

  private hasAnyAliveMovable(side: Side): boolean {
    for (const p of this.board) {
      if (p && p.isAlive && p.side === side && isMovableRank(p.rank)) return true;
    }
    return false;
  }

  private clearBoard(): void {
    this.board.fill(null);
  }

  private resetMatchState(): void {
    this.currentTurn = PlayerSlot.Player0;
    this.player0Side = Side.None;
    this.player1Side = Side.None;
    this.phase = GamePhase.Playing;
    this.endReason = EndReason.None;
    this.stats = createEmptyStats();
    this.undoStack.clear();
  }

  private restoreSnapshot(snap: GameSnapshot): void {
    for (let i = 0; i < this.board.length; i++) {
      this.board[i] = snap.board[i] ? clonePiece(snap.board[i]!) : null;
    }
    this.currentTurn = snap.currentTurn;
    this.player0Side = snap.player0Side;
    this.player1Side = snap.player1Side;
    this.phase = snap.phase;
    this.endReason = snap.endReason;
    this.stats = { ...snap.stats };
  }
}
