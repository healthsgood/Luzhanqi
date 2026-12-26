import { DEFAULT_DIFFICULTY_TIER, DifficultyTierId, sanitizeDifficultyTier } from '../core/aiDifficulty';
import { BattleEvent, createDefaultRules, GameRulesConfig } from '../core/types';
import { GameSnapshot } from '../core/undoStack';

const RULES_KEY = 'junqi_rules_v1';
const MATCH_KEY = 'junqi_match_v1';
const LAST_MOVE_KEY = 'junqi_last_move_v1';
const DIFFICULTY_TIER_KEY = 'junqi_difficulty_tier_v1';

export function loadSavedRules(): GameRulesConfig {
  if (typeof window === 'undefined' || !window.localStorage) {
    return createDefaultRules();
  }
  try {
    const raw = window.localStorage.getItem(RULES_KEY);
    if (!raw) return createDefaultRules();
    const parsed = JSON.parse(raw) as Partial<GameRulesConfig>;
    return createDefaultRules(parsed);
  } catch {
    return createDefaultRules();
  }
}

export function saveRules(rules: GameRulesConfig): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(RULES_KEY, JSON.stringify(rules));
  } catch {
    // ignore storage quota/privacy errors
  }
}

export function loadSavedMatch(): GameSnapshot | null {
  if (typeof window === 'undefined' || !window.localStorage) return null;
  try {
    const raw = window.localStorage.getItem(MATCH_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as GameSnapshot;
    if (!parsed || !Array.isArray(parsed.board) || parsed.board.length !== 60 || !parsed.stats) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function saveMatch(snapshot: GameSnapshot): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(MATCH_KEY, JSON.stringify(snapshot));
  } catch {
    // ignore storage quota/privacy errors
  }
}

export function clearSavedMatch(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.removeItem(MATCH_KEY);
    window.localStorage.removeItem(LAST_MOVE_KEY);
  } catch {
    // ignore
  }
}

export function loadLastMove(): BattleEvent | null {
  if (typeof window === 'undefined' || !window.localStorage) return null;
  try {
    const raw = window.localStorage.getItem(LAST_MOVE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as BattleEvent;
    if (!parsed || !Array.isArray(parsed.path)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function saveLastMove(evt: BattleEvent | null): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    if (!evt) window.localStorage.removeItem(LAST_MOVE_KEY);
    else window.localStorage.setItem(LAST_MOVE_KEY, JSON.stringify(evt));
  } catch {
    // ignore
  }
}

export function loadDifficultyTier(): DifficultyTierId {
  if (typeof window === 'undefined' || !window.localStorage) {
    return DEFAULT_DIFFICULTY_TIER;
  }
  try {
    return sanitizeDifficultyTier(window.localStorage.getItem(DIFFICULTY_TIER_KEY));
  } catch {
    return DEFAULT_DIFFICULTY_TIER;
  }
}

export function saveDifficultyTier(tier: DifficultyTierId): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(DIFFICULTY_TIER_KEY, tier);
  } catch {
    // ignore storage quota/privacy errors
  }
}
