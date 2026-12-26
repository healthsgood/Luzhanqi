import { describe, expect, it } from 'vitest';
import { createInitialAIBrain } from '../aiBrain';
import {
  AI_OFFER_COOLDOWN_STEPS,
  AI_OFFER_MAX_COUNT,
  AI_OFFER_MIN_NO_CAPTURE_STEPS,
  AI_OFFER_MIN_STEP,
  applyDifficultyToBrain,
  createDrawNegotiationState,
  DEFAULT_DIFFICULTY_TIER,
  DIFFICULTY_TIERS,
  evaluateAiDrawOffer,
  evaluateHumanDrawRequest,
  getDifficultyTier,
  getDrawCooldownRemaining,
  hasRecentMoveRepetition,
  HUMAN_REJECT_COOLDOWN_STEPS,
  markAiDrawDeclined,
  markAiDrawOffered,
  markHumanDrawDeclined,
  MIN_HUMAN_DRAW_STEP,
  sanitizeDifficultyTier,
  STALEMATE_ACCEPT_NO_CAPTURE_STEPS
} from '../aiDifficulty';
import { ActionType } from '../enums';
import { JunqiGameEngine } from '../junqiEngine';
import { NEURAL_ACTION_SPACE } from '../neuralEncoder';
import { NeuralIsmcts } from '../neuralIsmcts';
import { createDefaultRules } from '../types';

describe('aiDifficulty & draw negotiation policy', () => {
  it('defines 5 monotonically ordered difficulty tiers', () => {
    expect(DIFFICULTY_TIERS.map((t) => t.id)).toEqual([
      'recruit',
      'platoon',
      'battalion',
      'brigade',
      'corps'
    ]);
    for (let i = 1; i < DIFFICULTY_TIERS.length; i++) {
      const prev = DIFFICULTY_TIERS[i - 1];
      const cur = DIFFICULTY_TIERS[i];
      expect(cur.temperature).toBeLessThan(prev.temperature);
      expect(cur.blunderProb).toBeLessThanOrEqual(prev.blunderProb);
      expect(cur.drawAcceptThreshold).toBeLessThanOrEqual(prev.drawAcceptThreshold);
      expect(cur.heuristicSkill).toBeGreaterThan(prev.heuristicSkill);
    }
    expect(sanitizeDifficultyTier('invalid')).toBe(DEFAULT_DIFFICULTY_TIER);
    expect(sanitizeDifficultyTier('corps')).toBe('corps');
  });

  it('applies difficulty to fallback brain without mutating input', () => {
    const base = createInitialAIBrain();
    const scaled = applyDifficultyToBrain(base, getDifficultyTier('corps'));
    expect(scaled.skill).toBe(1.0);
    expect(base.skill).toBe(0.2);
  });

  it('enforces minimum step, advantage rejection, cooldown, and stalemate acceptance for human draw requests', () => {
    const corps = getDifficultyTier('corps');
    const recruit = getDifficultyTier('recruit');
    let st = createDrawNegotiationState();

    // Too early
    expect(
      evaluateHumanDrawRequest({
        state: st,
        tier: recruit,
        totalSteps: MIN_HUMAN_DRAW_STEP - 1,
        stepsSinceLastCapture: 0,
        aiEval: -0.9
      }).reason
    ).toBe('early');

    // Corps rejects slightly winning position and enters cooldown
    const rej = evaluateHumanDrawRequest({
      state: st,
      tier: corps,
      totalSteps: 50,
      stepsSinceLastCapture: 5,
      aiEval: 0.08
    });
    expect(rej.accepted).toBe(false);
    expect(rej.reason).toBe('decline_advantage');

    st = markHumanDrawDeclined(st, 50);
    expect(getDrawCooldownRemaining(st, 54)).toBe(HUMAN_REJECT_COOLDOWN_STEPS - 4);
    expect(
      evaluateHumanDrawRequest({
        state: st,
        tier: corps,
        totalSteps: 54,
        stepsSinceLastCapture: 5,
        aiEval: -0.8
      }).reason
    ).toBe('cooldown');

    // After cooldown expires, accepts losing position
    expect(
      evaluateHumanDrawRequest({
        state: st,
        tier: corps,
        totalSteps: 50 + HUMAN_REJECT_COOLDOWN_STEPS,
        stepsSinceLastCapture: 5,
        aiEval: -0.10
      }).accepted
    ).toBe(true);

    // Relaxed stalemate draw threshold
    expect(
      evaluateHumanDrawRequest({
        state: createDrawNegotiationState(),
        tier: corps,
        totalSteps: 80,
        stepsSinceLastCapture: STALEMATE_ACCEPT_NO_CAPTURE_STEPS,
        aiEval: 0.20
      }).reason
    ).toBe('accept_stalemate');

    // Recruit is much more generous than Corps at identical advantage
    expect(
      evaluateHumanDrawRequest({
        state: createDrawNegotiationState(),
        tier: recruit,
        totalSteps: 50,
        stepsSinceLastCapture: 0,
        aiEval: 0.20
      }).accepted
    ).toBe(true);
  });

  it('triggers AI draw offers only on stalled/repetitive balanced games with strict count and cooldown caps', () => {
    const tier = getDifficultyTier('battalion');
    let st = createDrawNegotiationState();

    // Early game never offers
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: AI_OFFER_MIN_STEP - 1,
        stepsSinceLastCapture: 40,
        aiEval: 0.0,
        hasRepetition: true
      })
    ).toBe(false);

    // Winning AI never offers
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: 80,
        stepsSinceLastCapture: AI_OFFER_MIN_NO_CAPTURE_STEPS,
        aiEval: 0.45,
        hasRepetition: false
      })
    ).toBe(false);

    // Balanced stalled game triggers offer #1
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: 80,
        stepsSinceLastCapture: AI_OFFER_MIN_NO_CAPTURE_STEPS,
        aiEval: 0.02,
        hasRepetition: false
      })
    ).toBe(true);

    st = markAiDrawOffered(st, 80);
    st = markAiDrawDeclined(st, 81);
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: 80 + AI_OFFER_COOLDOWN_STEPS - 1,
        stepsSinceLastCapture: 40,
        aiEval: 0.0,
        hasRepetition: true
      })
    ).toBe(false);

    // Repetition triggers offer #2 after cooldown
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: 81 + AI_OFFER_COOLDOWN_STEPS,
        stepsSinceLastCapture: 5,
        aiEval: -0.05,
        hasRepetition: true
      })
    ).toBe(true);

    st = markAiDrawOffered(st, 81 + AI_OFFER_COOLDOWN_STEPS);
    expect(st.aiOffersMade).toBe(AI_OFFER_MAX_COUNT);
    expect(
      evaluateAiDrawOffer({
        state: st,
        tier,
        totalSteps: 200,
        stepsSinceLastCapture: 60,
        aiEval: 0.0,
        hasRepetition: true
      })
    ).toBe(false);
  });

  it('detects 2-ply A<->B move repetition', () => {
    expect(hasRecentMoveRepetition(['1->2', '2->1', '1->2', '2->1'])).toBe(true);
    expect(hasRecentMoveRepetition(['1->2', '2->3', '3->4', '4->5'])).toBe(false);
    expect(hasRecentMoveRepetition(['1->2', '2->1'])).toBe(false);
  });

  it('supports blunderProb in pure 0-search NeuralIsmcts mode', async () => {
    const engine = new JunqiGameEngine(createDefaultRules());
    engine.startNewRandomGame(42);
    const legal = engine.getLegalActionsForCurrentTurn();
    expect(legal.length).toBeGreaterThan(2);
    // Assign highest logit strictly to legal[0]
    const bestId = legal[0].type === ActionType.Flip ? legal[0].fromNode * 60 + legal[0].fromNode : legal[0].fromNode * 60 + legal[0].toNode;
    const mcts = new NeuralIsmcts();
    const mockEval = async () => {
      const policyLogits = new Float32Array(NEURAL_ACTION_SPACE);
      policyLogits[bestId] = 10.0;
      return { policyLogits, values: new Float32Array([0.1]) };
    };
    const rGreedy = await mcts.chooseActionWithEval(engine, mockEval, {
      simsPerDet: 0,
      temperature: 0,
      blunderProb: 0
    });
    expect(rGreedy.action?.fromNode).toBe(legal[0].fromNode);

    const rBlunder = await mcts.chooseActionWithEval(engine, mockEval, {
      simsPerDet: 0,
      temperature: 0,
      blunderProb: 1.0,
      rng: () => 0.5 // picks middle legal action deterministically
    });
    expect(rBlunder.action?.fromNode).not.toBe(legal[0].fromNode);
  });
});
