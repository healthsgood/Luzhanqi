export enum Side {
  None = 0,
  Red = 1,
  Blue = 2
}

export enum PlayerSlot {
  Player0 = 0,
  Player1 = 1
}

export enum PieceRank {
  Flag = 0,
  Landmine = 1,
  Bomb = 2,
  Engineer = 3,
  Platoon = 4,
  Company = 5,
  Battalion = 6,
  Regiment = 7,
  Brigade = 8,
  Division = 9,
  Corps = 10,
  Commander = 11
}

export enum NodeType {
  Normal = 0,
  Camp = 1,
  Headquarters = 2
}

export enum EdgeType {
  Road = 0,
  Railway = 1
}

export enum DrawRule {
  NoCapture70Steps = 0,
  Unlimited = 1
}

export enum HeadquartersAttackRule {
  ProtectedExceptMineAndFlag = 0,
  AllowAttack = 1
}

export enum CaptureSpecialRule {
  EngineerOnly = 0,
  SmallestMovable = 1
}

export enum AIDifficulty {
  Beginner = 0,
  Intermediate = 1,
  Master = 2,
  Grandmaster = 3
}

export enum GamePhase {
  Playing = 0,
  Player0Win = 1,
  Player1Win = 2,
  Draw = 3
}

export enum EndReason {
  None = 0,
  FlagCaptured = 1,
  AllMovablePiecesEliminated = 2,
  StalemateNoMoves = 3,
  Resigned = 4,
  DrawAgreed = 5,
  DrawNoCapture70 = 6,
  DrawMaxTotalSteps1000 = 7
}

export enum ActionType {
  Flip = 0,
  Move = 1
}

export enum CombatOutcome {
  None = 0,
  AttackerWins = 1,
  DefenderWins = 2,
  BothDestroyed = 3,
  Illegal = 4
}

export function oppositeSide(side: Side): Side {
  if (side === Side.Red) return Side.Blue;
  if (side === Side.Blue) return Side.Red;
  return Side.None;
}

export function isMovableRank(rank: PieceRank): boolean {
  return rank !== PieceRank.Flag && rank !== PieceRank.Landmine;
}

export const RANK_LABELS: Record<PieceRank, string> = {
  [PieceRank.Flag]: '军旗',
  [PieceRank.Landmine]: '地雷',
  [PieceRank.Bomb]: '炸弹',
  [PieceRank.Engineer]: '工兵',
  [PieceRank.Platoon]: '排长',
  [PieceRank.Company]: '连长',
  [PieceRank.Battalion]: '营长',
  [PieceRank.Regiment]: '团长',
  [PieceRank.Brigade]: '旅长',
  [PieceRank.Division]: '师长',
  [PieceRank.Corps]: '军长',
  [PieceRank.Commander]: '司令'
};
