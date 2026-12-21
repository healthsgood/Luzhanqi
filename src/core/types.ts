import {
  ActionType,
  AIDifficulty,
  CaptureSpecialRule,
  CombatOutcome,
  DrawRule,
  EndReason,
  GamePhase,
  HeadquartersAttackRule,
  PieceRank,
  PlayerSlot,
  Side
} from './enums';

export interface GameRulesConfig {
  drawRule: DrawRule;
  noCaptureDrawLimit: number;
  maxTotalStepsDrawLimit: number;
  hqAttackRule: HeadquartersAttackRule;
  mineCaptureRule: CaptureSpecialRule;
  flagCaptureRule: CaptureSpecialRule;
  allowUndo: boolean;
  difficulty: AIDifficulty;
  isPvE: boolean;
}

export function createDefaultRules(overrides?: Partial<GameRulesConfig>): GameRulesConfig {
  return {
    drawRule: DrawRule.NoCapture70Steps,
    noCaptureDrawLimit: 70,
    maxTotalStepsDrawLimit: 1000,
    hqAttackRule: HeadquartersAttackRule.ProtectedExceptMineAndFlag,
    mineCaptureRule: CaptureSpecialRule.EngineerOnly,
    flagCaptureRule: CaptureSpecialRule.EngineerOnly,
    allowUndo: true,
    difficulty: AIDifficulty.Intermediate,
    isPvE: true,
    ...overrides
  };
}

export interface Piece {
  readonly id: number;
  readonly side: Side;
  readonly rank: PieceRank;
  isRevealed: boolean;
  isAlive: boolean;
  nodeIndex: number;
}

export function clonePiece(piece: Piece): Piece {
  return { ...piece };
}

export interface MoveAction {
  readonly type: ActionType;
  readonly fromNode: number;
  readonly toNode: number;
}

export function flipAction(node: number): MoveAction {
  return { type: ActionType.Flip, fromNode: node, toNode: node };
}

export function moveAction(fromNode: number, toNode: number): MoveAction {
  return { type: ActionType.Move, fromNode, toNode };
}

export interface BattleEvent {
  actionType: ActionType;
  actor: PlayerSlot;
  actorSide: Side;
  fromNode: number;
  toNode: number;
  path: number[];
  attackerPieceId: number;
  attackerRank: PieceRank | null;
  defenderPieceId: number;
  defenderRank: PieceRank | null;
  outcome: CombatOutcome;
  assignedColors: boolean;
  flagExposed: boolean;
  resultingPhase: GamePhase;
  resultingReason: EndReason;
}

export interface MatchStats {
  totalSteps: number;
  stepsSinceLastCapture: number;
  redFlips: number;
  blueFlips: number;
  redCaptures: number;
  blueCaptures: number;
  redMinesCleared: number;
  blueMinesCleared: number;
  redBombTrades: number;
  blueBombTrades: number;
  undoCount: number;
}

export function createEmptyStats(): MatchStats {
  return {
    totalSteps: 0,
    stepsSinceLastCapture: 0,
    redFlips: 0,
    blueFlips: 0,
    redCaptures: 0,
    blueCaptures: 0,
    redMinesCleared: 0,
    blueMinesCleared: 0,
    redBombTrades: 0,
    blueBombTrades: 0,
    undoCount: 0
  };
}

export interface PieceViewState {
  readonly nodeIndex: number;
  readonly isOccupied: boolean;
  readonly pieceId: number;
  readonly isRevealed: boolean;
  /** Strictly null when face-down to prevent information leaks. */
  readonly visibleSide: Side | null;
  /** Strictly null when face-down to prevent information leaks. */
  readonly visibleRank: PieceRank | null;
}
