export interface AILearnedWeights {
  campSafety: number;       // 0.6..1.8
  mobility: number;         // 0.6..1.8
  threatCaution: number;    // 0.6..1.8
  bombConservation: number; // 0.6..1.8
  engineerPriority: number; // 0.6..1.8
  mineHunt: number;         // 0.6..1.8
  flagRush: number;         // 0.6..1.8
  flipBoldness: number;     // 0.6..1.8
  recaptureFocus: number;   // 0.6..1.8
  attentionBias: number;    // 0.5..1.5
}

export interface OpponentStyleProfile {
  /** EMA of player's flip ratio (0..1) */
  flipTendency: number;
  /** EMA of player's camp usage rate (0..1) */
  campTendency: number;
  /** EMA of player's bomb trade frequency per match */
  bombAggression: number;
  /** EMA of player's mine clearing speed/aggressiveness */
  mineHuntAggression: number;
}

export interface AIBrainState {
  version: number;
  /** Continuous hidden skill rating: starts gentle (~0.20) and grows toward 1.0 */
  skill: number;
  gamesPlayed: number;
  aiWins: number;
  playerWins: number;
  draws: number;
  /** Positive = player win streak, negative = AI win streak */
  streak: number;
  weights: AILearnedWeights;
  opponent: OpponentStyleProfile;
}

export interface MatchLearningSummary {
  /** 1 = AI won, -1 = Player won, 0 = Draw */
  aiResult: 1 | -1 | 0;
  totalSteps: number;
  playerFlips: number;
  playerMoves: number;
  playerCampMoves: number;
  playerBombTrades: number;
  playerMinesCleared: number;
  aiMinesCleared: number;
  /** Average heuristic advantage AI predicted during the game (-1..+1) */
  avgPredictedEval: number;
}

export interface AISearchParams {
  searchDepth: 1 | 2 | 3;
  beamWidth: number;
  softmaxTemp: number;
  threatAwareness: number;
  beliefPrecision: number;
  timeBudgetMs: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function createInitialAIBrain(): AIBrainState {
  return {
    version: 1,
    skill: 0.2, // Gentle sparring start so players enjoy early wins while AI steadily grows
    gamesPlayed: 0,
    aiWins: 0,
    playerWins: 0,
    draws: 0,
    streak: 0,
    weights: {
      campSafety: 1.0,
      mobility: 1.0,
      threatCaution: 1.0,
      bombConservation: 1.0,
      engineerPriority: 1.0,
      mineHunt: 1.0,
      flagRush: 1.0,
      flipBoldness: 1.0,
      recaptureFocus: 1.0,
      attentionBias: 1.0
    },
    opponent: {
      flipTendency: 0.5,
      campTendency: 0.2,
      bombAggression: 0.3,
      mineHuntAggression: 0.3
    }
  };
}

function sanitizeFinite(value: unknown, fallback: number, lo: number, hi: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? clamp(value, lo, hi) : fallback;
}

export function sanitizeAIBrain(raw?: Partial<AIBrainState> | null): AIBrainState {
  const base = createInitialAIBrain();
  if (!raw || typeof raw !== 'object') return base;
  const rw = (raw.weights && typeof raw.weights === 'object' ? raw.weights : {}) as Partial<AILearnedWeights>;
  const ro = (raw.opponent && typeof raw.opponent === 'object' ? raw.opponent : {}) as Partial<OpponentStyleProfile>;

  return {
    version: 1,
    skill: sanitizeFinite(raw.skill, base.skill, 0.15, 1.0),
    gamesPlayed: typeof raw.gamesPlayed === 'number' && Number.isFinite(raw.gamesPlayed) ? Math.max(0, Math.floor(raw.gamesPlayed)) : 0,
    aiWins: typeof raw.aiWins === 'number' && Number.isFinite(raw.aiWins) ? Math.max(0, Math.floor(raw.aiWins)) : 0,
    playerWins: typeof raw.playerWins === 'number' && Number.isFinite(raw.playerWins) ? Math.max(0, Math.floor(raw.playerWins)) : 0,
    draws: typeof raw.draws === 'number' && Number.isFinite(raw.draws) ? Math.max(0, Math.floor(raw.draws)) : 0,
    streak: typeof raw.streak === 'number' && Number.isFinite(raw.streak) ? clamp(Math.trunc(raw.streak), -20, 20) : 0,
    weights: {
      campSafety: sanitizeFinite(rw.campSafety, base.weights.campSafety, 0.6, 1.75),
      mobility: sanitizeFinite(rw.mobility, base.weights.mobility, 0.6, 1.75),
      threatCaution: sanitizeFinite(rw.threatCaution, base.weights.threatCaution, 0.6, 1.75),
      bombConservation: sanitizeFinite(rw.bombConservation, base.weights.bombConservation, 0.6, 1.75),
      engineerPriority: sanitizeFinite(rw.engineerPriority, base.weights.engineerPriority, 0.6, 1.75),
      mineHunt: sanitizeFinite(rw.mineHunt, base.weights.mineHunt, 0.6, 1.75),
      flagRush: sanitizeFinite(rw.flagRush, base.weights.flagRush, 0.6, 1.75),
      flipBoldness: sanitizeFinite(rw.flipBoldness, base.weights.flipBoldness, 0.6, 1.75),
      recaptureFocus: sanitizeFinite(rw.recaptureFocus, base.weights.recaptureFocus, 0.6, 1.75),
      attentionBias: sanitizeFinite(rw.attentionBias, base.weights.attentionBias, 0.5, 1.5)
    },
    opponent: {
      flipTendency: sanitizeFinite(ro.flipTendency, base.opponent.flipTendency, 0, 1),
      campTendency: sanitizeFinite(ro.campTendency, base.opponent.campTendency, 0, 1),
      bombAggression: sanitizeFinite(ro.bombAggression, base.opponent.bombAggression, 0, 1),
      mineHuntAggression: sanitizeFinite(ro.mineHuntAggression, base.opponent.mineHuntAggression, 0, 1)
    }
  };
}

/** Human-friendly 1..10 level derived smoothly from continuous skill (0.2 -> Lv.1, 1.0 -> Lv.10) */
export function getAIBrainLevel(brain: AIBrainState): number {
  const norm = clamp((brain.skill - 0.18) / 0.82, 0, 1);
  return Math.min(10, Math.max(1, 1 + Math.floor(norm * 9.99)));
}

/** Maps continuous skill (0.15..1.0) cleanly into unified search parameters */
export function deriveSearchParams(skill: number): AISearchParams {
  const s = clamp(skill, 0.15, 1.0);
  const searchDepth: 1 | 2 | 3 = s < 0.38 ? 1 : s < 0.72 ? 2 : 3;
  const beamWidth = Math.round(5 + s * 9); // 6 .. 14 candidates
  // Softmax temperature: gentle natural human variance early, razor-calm at high skill
  const softmaxTemp = Math.max(1.2, 24 * Math.pow(1 - s, 1.65) + 1.2);
  const threatAwareness = clamp(0.32 + s * 0.68, 0.32, 1.0);
  const beliefPrecision = clamp(0.25 + s * 0.75, 0.25, 1.0);
  const timeBudgetMs = Math.round(28 + s * 52); // 36ms .. 80ms hard budget cap

  return {
    searchDepth,
    beamWidth,
    softmaxTemp,
    threatAwareness,
    beliefPrecision,
    timeBudgetMs
  };
}

/**
 * Evolves AI skill, online TD-Leaf strategic weights, and opponent style profile after a completed match.
 * Pure function (returns a new AIBrainState) with strict safety bounds so weights never destabilize.
 */
export function evolveAIBrain(prevInput: AIBrainState, summary: MatchLearningSummary): AIBrainState {
  const prev = sanitizeAIBrain(prevInput);
  const next: AIBrainState = {
    ...prev,
    weights: { ...prev.weights },
    opponent: { ...prev.opponent }
  };

  next.gamesPlayed += 1;
  if (summary.aiResult === 1) {
    next.aiWins += 1;
    next.streak = prev.streak <= 0 ? prev.streak - 1 : -1;
  } else if (summary.aiResult === -1) {
    next.playerWins += 1;
    next.streak = prev.streak >= 0 ? prev.streak + 1 : 1;
  } else {
    next.draws += 1;
    next.streak = 0;
  }

  // 1. Skill progression: starts gentle, ramps faster when player wins, steady spiral upward over dozens of games
  let skillDelta = 0.015; // Baseline experience gain per match
  if (summary.aiResult === -1) {
    // Player won -> AI learns quickly to rise to player's level
    const streakBoost = Math.min(0.04, Math.max(0, next.streak - 1) * 0.012);
    skillDelta = 0.048 + streakBoost;
  } else if (summary.aiResult === 1) {
    // AI won -> hold strong; slight mercy nudge only if AI is dominating 3+ in a row
    skillDelta = next.streak <= -3 ? -0.015 : 0.008;
  } else {
    skillDelta = 0.022;
  }
  // Diminishing returns near mastery so growth stays rewarding across hundreds of games
  const headroom = Math.max(0.15, 1.05 - next.skill);
  next.skill = clamp(next.skill + skillDelta * headroom, 0.18, 1.0);

  // 2. Opponent style modeling (EMA with alpha = 0.18; skip incomplete reload samples)
  const alpha = 0.18;
  const totalPlayerActs = summary.playerFlips + summary.playerMoves;
  if (totalPlayerActs >= 4) {
    const flipRate = clamp(summary.playerFlips / totalPlayerActs, 0, 1);
    next.opponent.flipTendency = prev.opponent.flipTendency * (1 - alpha) + flipRate * alpha;
  }
  if (summary.playerMoves >= 2) {
    const campRate = clamp(summary.playerCampMoves / summary.playerMoves, 0, 1);
    next.opponent.campTendency = prev.opponent.campTendency * (1 - alpha) + campRate * alpha;
  }
  const bombRate = clamp(summary.playerBombTrades / 2, 0, 1);
  const mineRate = clamp(summary.playerMinesCleared / 3, 0, 1);
  next.opponent.bombAggression = prev.opponent.bombAggression * (1 - alpha) + bombRate * alpha;
  next.opponent.mineHuntAggression = prev.opponent.mineHuntAggression * (1 - alpha) + mineRate * alpha;

  // 3. Lightweight TD-Leaf online weight update (error = actual outcome - predicted eval)
  const safeEval = Number.isFinite(summary.avgPredictedEval) ? clamp(summary.avgPredictedEval, -1, 1) : 0;
  const tdError = clamp(summary.aiResult - safeEval, -1.5, 1.5);
  const lr = 0.035;
  const w = next.weights;

  if (summary.aiResult === -1) {
    // Lost -> scale update by TD surprise so blind-spot losses teach more than pure bad-flip-luck losses
    const surprise = Math.max(0.3, -tdError) * lr;
    w.threatCaution += surprise * (1.0 + next.opponent.bombAggression * 0.7);
    w.campSafety += surprise * (0.75 + next.opponent.campTendency * 0.55);
    w.recaptureFocus += surprise * 0.85;
    if (summary.playerMinesCleared >= 2) {
      w.engineerPriority += surprise * 0.9;
      w.mineHunt += surprise * 0.7;
    }
    if (next.opponent.flipTendency > 0.55) {
      w.flipBoldness += surprise * 0.4;
    } else {
      w.flipBoldness -= surprise * 0.3;
    }
  } else if (summary.aiResult === 1) {
    // Won -> lightly reinforce effective tempo & flag pressure when outperforming prediction
    const reinforce = Math.max(0.25, tdError) * lr;
    w.mobility += reinforce * 0.7;
    w.flagRush += reinforce * 0.8;
    w.bombConservation += reinforce * 0.6;
  }

  // Gentle L2 pull toward 1.0 + hard safety clamping so weights remain balanced across thousands of games
  const keys = Object.keys(w) as Array<keyof AILearnedWeights>;
  for (const k of keys) {
    const pulled = w[k] + (1.0 - w[k]) * 0.02;
    const lo = k === 'attentionBias' ? 0.5 : 0.6;
    const hi = k === 'attentionBias' ? 1.5 : 1.75;
    w[k] = clamp(pulled, lo, hi);
  }

  return next;
}
