import { AIBrainState } from './aiBrain';

export type DifficultyTierId = 'recruit' | 'platoon' | 'battalion' | 'brigade' | 'corps';

export interface DifficultyTierSpec {
  readonly id: DifficultyTierId;
  readonly label: string;
  readonly shortDesc: string;
  /** Softmax temperature applied to legal policy logits in 0-search mode (0 = greedy argmax). */
  readonly temperature: number;
  /** Probability of choosing a uniformly random legal move (simulates human oversights). */
  readonly blunderProb: number;
  /** Gentle opening temperature during the first few plies for game variety. */
  readonly openingTemp: number;
  /** Max AI value estimate v in [-1, +1] at which AI accepts a normal human draw offer. */
  readonly drawAcceptThreshold: number;
  /** Relaxed draw-accept threshold once stepsSinceLastCapture >= 40. */
  readonly drawStalemateAcceptThreshold: number;
  /** AI proactively offers draw only when v is within [drawOfferMinEval, drawOfferMaxEval]. */
  readonly drawOfferMinEval: number;
  readonly drawOfferMaxEval: number;
  /** Fallback heuristic skill when no neural model is loaded. */
  readonly heuristicSkill: number;
}

/**
 * Single-model difficulty ladder calibrated for S4_rl3 (0.26 MB FP16, pure 0-search).
 * All 5 tiers share one compact model weight file, tuned via temperature + blunder probability.
 */
export const DIFFICULTY_TIERS: readonly DifficultyTierSpec[] = [
  {
    id: 'recruit',
    label: '新兵',
    shortDesc: '轻松上手，偶有漏招',
    temperature: 2.40,
    blunderProb: 0.36,
    openingTemp: 2.40,
    drawAcceptThreshold: 0.30,
    drawStalemateAcceptThreshold: 0.50,
    drawOfferMinEval: -0.45,
    drawOfferMaxEval: 0.20,
    heuristicSkill: 0.18
  },
  {
    id: 'platoon',
    label: '排长',
    shortDesc: '入门实战，节奏温和',
    temperature: 1.85,
    blunderProb: 0.20,
    openingTemp: 1.85,
    drawAcceptThreshold: 0.15,
    drawStalemateAcceptThreshold: 0.40,
    drawOfferMinEval: -0.40,
    drawOfferMaxEval: 0.15,
    heuristicSkill: 0.40
  },
  {
    id: 'battalion',
    label: '营长',
    shortDesc: '攻守兼备，均衡对抗',
    temperature: 1.40,
    blunderProb: 0.11,
    openingTemp: 1.40,
    drawAcceptThreshold: 0.05,
    drawStalemateAcceptThreshold: 0.35,
    drawOfferMinEval: -0.35,
    drawOfferMaxEval: 0.12,
    heuristicSkill: 0.65
  },
  {
    id: 'brigade',
    label: '旅长',
    shortDesc: '步步紧逼，极少失误',
    temperature: 0.95,
    blunderProb: 0.04,
    openingTemp: 0.95,
    drawAcceptThreshold: 0.0,
    drawStalemateAcceptThreshold: 0.30,
    drawOfferMinEval: -0.35,
    drawOfferMaxEval: 0.08,
    heuristicSkill: 0.88
  },
  {
    id: 'corps',
    label: '军长',
    shortDesc: '全力以赴，零搜索最强',
    temperature: 0.0,
    blunderProb: 0.0,
    openingTemp: 0.25,
    drawAcceptThreshold: -0.05,
    drawStalemateAcceptThreshold: 0.25,
    drawOfferMinEval: -0.30,
    drawOfferMaxEval: 0.05,
    heuristicSkill: 1.0
  }
];

export const DEFAULT_DIFFICULTY_TIER: DifficultyTierId = 'battalion';

const TIER_MAP: Readonly<Record<DifficultyTierId, DifficultyTierSpec>> = DIFFICULTY_TIERS.reduce(
  (acc, spec) => {
    acc[spec.id] = spec;
    return acc;
  },
  {} as Record<DifficultyTierId, DifficultyTierSpec>
);

export function getDifficultyTier(id: DifficultyTierId): DifficultyTierSpec {
  return TIER_MAP[id] ?? TIER_MAP[DEFAULT_DIFFICULTY_TIER];
}

export function sanitizeDifficultyTier(raw: unknown): DifficultyTierId {
  if (typeof raw === 'string' && raw in TIER_MAP) {
    return raw as DifficultyTierId;
  }
  return DEFAULT_DIFFICULTY_TIER;
}

/** Return a non-mutating copy of `brain` scaled to the requested difficulty tier for heuristic fallback. */
export function applyDifficultyToBrain(brain: AIBrainState, tier: DifficultyTierSpec): AIBrainState {
  return {
    ...brain,
    skill: Math.max(0.05, Math.min(1.0, tier.heuristicSkill))
  };
}

// --- Mutual Draw Negotiation Policy (value-head driven, anti-spam cooldowns) ---

export const MIN_HUMAN_DRAW_STEP = 30;
export const HUMAN_REJECT_COOLDOWN_STEPS = 10;
export const STALEMATE_ACCEPT_NO_CAPTURE_STEPS = 40;

export const AI_OFFER_MIN_STEP = 60;
export const AI_OFFER_MIN_NO_CAPTURE_STEPS = 35;
export const AI_OFFER_MAX_COUNT = 2;
export const AI_OFFER_COOLDOWN_STEPS = 20;

export interface DrawNegotiationState {
  humanCooldownUntilStep: number;
  aiOffersMade: number;
  aiCooldownUntilStep: number;
}

export function createDrawNegotiationState(): DrawNegotiationState {
  return {
    humanCooldownUntilStep: 0,
    aiOffersMade: 0,
    aiCooldownUntilStep: 0
  };
}

export function getDrawCooldownRemaining(state: DrawNegotiationState, totalSteps: number): number {
  return Math.max(0, state.humanCooldownUntilStep - totalSteps);
}

export type HumanDrawDecisionReason =
  | 'early'
  | 'cooldown'
  | 'accept_eval'
  | 'accept_stalemate'
  | 'decline_advantage';

export interface HumanDrawDecision {
  accepted: boolean;
  reason: HumanDrawDecisionReason;
  toast: string;
}

export interface HumanDrawCheckInput {
  state: DrawNegotiationState;
  tier: DifficultyTierSpec;
  totalSteps: number;
  stepsSinceLastCapture: number;
  /** AI-perspective evaluation in [-1, +1] (positive = AI is winning). */
  aiEval: number;
}

export function evaluateHumanDrawRequest(input: HumanDrawCheckInput): HumanDrawDecision {
  const { state, tier, totalSteps, stepsSinceLastCapture, aiEval } = input;
  const v = Number.isFinite(aiEval) ? Math.max(-1, Math.min(1, aiEval)) : 0;

  if (totalSteps < MIN_HUMAN_DRAW_STEP) {
    return {
      accepted: false,
      reason: 'early',
      toast: `开局未满 ${MIN_HUMAN_DRAW_STEP} 步，暂不支持求和`
    };
  }

  const remaining = getDrawCooldownRemaining(state, totalSteps);
  if (remaining > 0) {
    return {
      accepted: false,
      reason: 'cooldown',
      toast: `求和刚被拒绝，请 ${remaining} 步后再试`
    };
  }

  if (stepsSinceLastCapture >= STALEMATE_ACCEPT_NO_CAPTURE_STEPS && v <= tier.drawStalemateAcceptThreshold) {
    return {
      accepted: true,
      reason: 'accept_stalemate',
      toast: `${tier.label}接受了你的求和（久战僵持）`
    };
  }

  if (v <= tier.drawAcceptThreshold) {
    return {
      accepted: true,
      reason: 'accept_eval',
      toast: `${tier.label}接受了你的求和`
    };
  }

  return {
    accepted: false,
    reason: 'decline_advantage',
    toast: `${tier.label}拒绝了求和，觉得还能一战`
  };
}

export interface AiDrawOfferCheckInput {
  state: DrawNegotiationState;
  tier: DifficultyTierSpec;
  totalSteps: number;
  stepsSinceLastCapture: number;
  /** AI-perspective evaluation in [-1, +1] (positive = AI is winning). */
  aiEval: number;
  hasRepetition: boolean;
}

export function evaluateAiDrawOffer(input: AiDrawOfferCheckInput): boolean {
  const { state, tier, totalSteps, stepsSinceLastCapture, aiEval, hasRepetition } = input;
  if (!Number.isFinite(aiEval)) return false;
  if (totalSteps < AI_OFFER_MIN_STEP) return false;
  if (state.aiOffersMade >= AI_OFFER_MAX_COUNT) return false;
  if (totalSteps < state.aiCooldownUntilStep) return false;
  const stalled = stepsSinceLastCapture >= AI_OFFER_MIN_NO_CAPTURE_STEPS || hasRepetition;
  if (!stalled) return false;
  return aiEval >= tier.drawOfferMinEval && aiEval <= tier.drawOfferMaxEval;
}

export function markHumanDrawDeclined(
  state: DrawNegotiationState,
  totalSteps: number
): DrawNegotiationState {
  return {
    ...state,
    humanCooldownUntilStep: totalSteps + HUMAN_REJECT_COOLDOWN_STEPS
  };
}

export function markAiDrawOffered(
  state: DrawNegotiationState,
  totalSteps: number
): DrawNegotiationState {
  return {
    ...state,
    aiOffersMade: state.aiOffersMade + 1,
    aiCooldownUntilStep: totalSteps + AI_OFFER_COOLDOWN_STEPS
  };
}

export function markAiDrawDeclined(
  state: DrawNegotiationState,
  totalSteps: number
): DrawNegotiationState {
  return {
    ...state,
    aiCooldownUntilStep: Math.max(state.aiCooldownUntilStep, totalSteps + AI_OFFER_COOLDOWN_STEPS)
  };
}

/** Detect simple sterile back-and-forth A->B / B->A loops in a recent move list. */
export function hasRecentMoveRepetition(recentMoves: readonly string[]): boolean {
  if (recentMoves.length < 4) return false;
  const n = recentMoves.length;
  const a = recentMoves[n - 1];
  const b = recentMoves[n - 2];
  const c = recentMoves[n - 3];
  const d = recentMoves[n - 4];
  return a === c && b === d && a !== b;
}
