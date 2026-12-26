import { EndReason, PieceRank } from '../core/enums';

export const END_REASON_LABELS: Record<EndReason, string> = {
  [EndReason.None]: '',
  [EndReason.FlagCaptured]: '军旗被扛走',
  [EndReason.AllMovablePiecesEliminated]: '可移动棋子全部阵亡',
  [EndReason.StalemateNoMoves]: '无棋可走（困毙）',
  [EndReason.Resigned]: '认输',
  [EndReason.DrawAgreed]: '双方求和',
  [EndReason.DrawNoCapture70]: '连续 70 步未吃子判和',
  [EndReason.DrawMaxTotalSteps1000]: '总步数达到 1000 步判和'
};

export const RANK_DESCRIPTIONS: Record<PieceRank, string> = {
  [PieceRank.Flag]: '不可移动；需先挖完对方 3 颗地雷，再由工兵（或最小子）扛走获胜。',
  [PieceRank.Landmine]: '不可移动；除工兵/最小子外，其余棋子碰雷均阵亡；炸弹可炸雷。',
  [PieceRank.Bomb]: '可移动；与任意非军旗棋子相遇同归于尽（不可炸军旗）。',
  [PieceRank.Engineer]: '铁路上可任意转弯；唯一默认可挖地雷、扛军旗的兵种。',
  [PieceRank.Platoon]: '可吃工兵；铁路上仅限直走。',
  [PieceRank.Company]: '大于排长；铁路上仅限直走。',
  [PieceRank.Battalion]: '大于连长；铁路上仅限直走。',
  [PieceRank.Regiment]: '大于营长；铁路上仅限直走。',
  [PieceRank.Brigade]: '大于团长；铁路上仅限直走。',
  [PieceRank.Division]: '大于旅长；铁路上仅限直走。',
  [PieceRank.Corps]: '大于师长；铁路上仅限直走。',
  [PieceRank.Commander]: '最大军衔；大于军长及以下所有军官士兵。'
};
