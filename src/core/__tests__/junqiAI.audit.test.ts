import { describe, expect, it } from 'vitest';
import { createInitialAIBrain, evolveAIBrain, sanitizeAIBrain } from '../aiBrain';
import { BoardGraph } from '../boardGraph';
import {
  ActionType,
  CaptureSpecialRule,
  DrawRule,
  GamePhase,
  HeadquartersAttackRule,
  PieceRank,
  PlayerSlot,
  Side
} from '../enums';
import { ClassicIsmcts } from '../classicIsmcts';
import { JunqiAI } from '../junqiAI';
import { JunqiGameEngine } from '../junqiEngine';
import {
  determinizeEngineFair,
  encodeNeuralObservation,
  NEURAL_ACTION_SPACE,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_SPATIAL_CHANNELS
} from '../neuralEncoder';
import { NeuralIsmcts } from '../neuralIsmcts';
import { flipAction, GameRulesConfig, Piece } from '../types';

function makePiece(
  id: number,
  side: Side,
  rank: PieceRank,
  nodeIndex: number,
  isRevealed = true
): Piece {
  return { id, side, rank, nodeIndex, isRevealed, isAlive: true };
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

describe('JunqiAI Deep Audit & Verification', () => {
  it('sanitizeAIBrain_RecoversFromCorruptedNaNAndOutOfRangeValues', () => {
    const corrupted = {
      version: 99,
      skill: Number.NaN,
      gamesPlayed: -5,
      aiWins: Number.POSITIVE_INFINITY,
      playerWins: 'bad' as unknown as number,
      draws: -1,
      streak: 999,
      weights: {
        campSafety: Number.NaN,
        mobility: 999,
        threatCaution: -50,
        bombConservation: Number.POSITIVE_INFINITY,
        engineerPriority: 'oops' as unknown as number,
        attentionBias: 10
      },
      opponent: {
        flipTendency: Number.NaN,
        campTendency: 5,
        bombAggression: -3,
        mineHuntAggression: Number.NEGATIVE_INFINITY
      }
    };

    const clean = sanitizeAIBrain(corrupted as unknown as Parameters<typeof sanitizeAIBrain>[0]);
    expect(Number.isFinite(clean.skill)).toBe(true);
    expect(clean.skill).toBeGreaterThanOrEqual(0.15);
    expect(clean.skill).toBeLessThanOrEqual(1.0);
    expect(clean.gamesPlayed).toBe(0);
    expect(clean.aiWins).toBe(0);
    expect(clean.playerWins).toBe(0);
    expect(clean.streak).toBe(20);

    for (const [k, v] of Object.entries(clean.weights)) {
      expect(Number.isFinite(v), `weight ${k} should be finite`).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0.5);
      expect(v).toBeLessThanOrEqual(1.75);
    }
    for (const [k, v] of Object.entries(clean.opponent)) {
      expect(Number.isFinite(v), `opponent ${k} should be finite`).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }

    // Evolving with NaN avgPredictedEval must also stay finite
    const evolved = evolveAIBrain(clean, {
      aiResult: -1,
      totalSteps: 20,
      playerFlips: 5,
      playerMoves: 5,
      playerCampMoves: 2,
      playerBombTrades: 1,
      playerMinesCleared: 2,
      aiMinesCleared: 0,
      avgPredictedEval: Number.NaN
    });
    for (const v of Object.values(evolved.weights)) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('ZeroCheating_AIOutputIsBitwiseInvariantToPermutingHiddenPieces', () => {
    const engineA = new JunqiGameEngine();
    engineA.startNewRandomGame(2026);

    // Reveal 6 specific nodes to establish colors and mid-early board state
    const revealNodes = [
      BoardGraph.toIndex(0, 0),
      BoardGraph.toIndex(1, 0),
      BoardGraph.toIndex(5, 0),
      BoardGraph.toIndex(6, 0),
      BoardGraph.toIndex(10, 4),
      BoardGraph.toIndex(11, 4)
    ];
    for (const n of revealNodes) {
      engineA.tryExecuteAction(flipAction(n));
    }

    // Build engineB with identical revealed pieces, but completely REVERSED hidden piece identities!
    const snapA = engineA.exportSnapshot();
    const snapB = engineA.exportSnapshot();
    const hiddenIndices: number[] = [];
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = snapB.board[i];
      if (p && p.isAlive && !p.isRevealed) hiddenIndices.push(i);
    }
    for (let i = 0; i < Math.floor(hiddenIndices.length / 2); i++) {
      const aIdx = hiddenIndices[i];
      const bIdx = hiddenIndices[hiddenIndices.length - 1 - i];
      const pa = snapB.board[aIdx]!;
      const pb = snapB.board[bIdx]!;
      snapB.board[aIdx] = { ...pb, nodeIndex: aIdx };
      snapB.board[bIdx] = { ...pa, nodeIndex: bIdx };
    }

    const engineB = new JunqiGameEngine();
    engineB.importSnapshot(snapB);

    const ai = new JunqiAI();
    for (const skill of [0.2, 0.55, 1.0]) {
      const brain = { ...createInitialAIBrain(), skill };
      const resA = ai.chooseActionWithEval(engineA, { brain, rng: makeRng(777) });
      const resB = ai.chooseActionWithEval(engineB, { brain, rng: makeRng(777) });
      expect(resA.action).toEqual(resB.action);
      expect(resA.predictedEval).toBeCloseTo(resB.predictedEval, 10);
    }

    void snapA;
  });

  it('Tactical_DefendsThreatenedFlagInsteadOfFlippingRandomHiddenPiece', () => {
    const flagNode = BoardGraph.toIndex(0, 1);
    const enemyEngNode = BoardGraph.toIndex(0, 0);
    const myPlatoonNode = BoardGraph.toIndex(1, 0);

    const pieces: Piece[] = [
      makePiece(1, Side.Blue, PieceRank.Flag, flagNode, true),
      makePiece(2, Side.Red, PieceRank.Engineer, enemyEngNode, true),
      makePiece(3, Side.Blue, PieceRank.Platoon, myPlatoonNode, true),
      makePiece(4, Side.Red, PieceRank.Flag, BoardGraph.toIndex(11, 3), true),
      makePiece(5, Side.Red, PieceRank.Commander, BoardGraph.toIndex(10, 4), true),
      // Add many unrevealed hidden pieces to tempt a buggy Flip!
      makePiece(6, Side.Blue, PieceRank.Division, BoardGraph.toIndex(5, 2), false),
      makePiece(7, Side.Red, PieceRank.Company, BoardGraph.toIndex(6, 2), false),
      makePiece(8, Side.Blue, PieceRank.Company, BoardGraph.toIndex(5, 3), false),
      makePiece(9, Side.Red, PieceRank.Battalion, BoardGraph.toIndex(6, 3), false)
    ];

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(pieces, PlayerSlot.Player1, Side.Red);

    const ai = new JunqiAI();
    for (const skill of [0.2, 0.6, 1.0]) {
      const res = ai.chooseActionWithEval(engine, {
        brain: { ...createInitialAIBrain(), skill },
        rng: makeRng(11)
      });
      expect(res.action).not.toBeNull();
      expect(res.action!.type).toBe(ActionType.Move);
      expect(res.action!.fromNode).toBe(myPlatoonNode);
      expect(res.action!.toNode).toBe(enemyEngNode);
    }
  });

  it('Tactical_NeverSuicidesLastMovablePieceWhenSafeMoveExists', () => {
    const myLastNode = BoardGraph.toIndex(5, 0);
    const enemyCmdNode = BoardGraph.toIndex(5, 1);

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Platoon, myLastNode, true),
        makePiece(2, Side.Blue, PieceRank.Flag, BoardGraph.toIndex(0, 1), true),
        makePiece(3, Side.Red, PieceRank.Commander, enemyCmdNode, true),
        makePiece(4, Side.Red, PieceRank.Battalion, BoardGraph.toIndex(11, 4), true),
        makePiece(5, Side.Red, PieceRank.Flag, BoardGraph.toIndex(11, 1), true)
      ],
      PlayerSlot.Player1,
      Side.Red
    );

    const ai = new JunqiAI();
    for (const skill of [0.2, 0.55, 1.0]) {
      const res = ai.chooseActionWithEval(engine, {
        brain: { ...createInitialAIBrain(), skill },
        rng: makeRng(22)
      });
      expect(res.action).not.toBeNull();
      expect(res.action!.toNode).not.toBe(enemyCmdNode);
    }
  });

  it('Tactical_DetectsUncoveredRailwayThreatBehindVacatedSquare', () => {
    // Red Commander at (1,0), Blue Division at (3,0) on left railway.
    // Sliding along railway to (4,0) or (5,0) STILL leaves Division exposed to Red Commander!
    // Stepping diagonally into Camp (2,1) or (4,1) is completely safe!
    const divNode = BoardGraph.toIndex(3, 0);
    const cmdNode = BoardGraph.toIndex(1, 0);
    const camp1 = BoardGraph.toIndex(2, 1);
    const camp2 = BoardGraph.toIndex(4, 1);

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Division, divNode, true),
        makePiece(2, Side.Blue, PieceRank.Flag, BoardGraph.toIndex(0, 3), true),
        makePiece(3, Side.Red, PieceRank.Commander, cmdNode, true),
        makePiece(4, Side.Red, PieceRank.Flag, BoardGraph.toIndex(11, 3), true)
      ],
      PlayerSlot.Player1,
      Side.Red
    );

    const ai = new JunqiAI();
    const res = ai.chooseActionWithEval(engine, {
      brain: { ...createInitialAIBrain(), skill: 0.9 },
      rng: makeRng(33)
    });
    expect(res.action).not.toBeNull();
    // Must escape off the left railway (into safe Camp or off-rail), NOT stay on col 0!
    expect(BoardGraph.getCol(res.action!.toNode)).not.toBe(0);
    expect([camp1, camp2, BoardGraph.toIndex(3, 1)]).toContain(res.action!.toNode);
  });

  it('Tactical_SmallestMovableRule_PlatoonClearsMineWhenEngineersAreDead', () => {
    const platoonNode = BoardGraph.toIndex(10, 0);
    const mineNode = BoardGraph.toIndex(10, 1);

    const engine = new JunqiGameEngine({
      mineCaptureRule: CaptureSpecialRule.SmallestMovable,
      flagCaptureRule: CaptureSpecialRule.SmallestMovable
    });
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Platoon, platoonNode, true),
        makePiece(2, Side.Blue, PieceRank.Commander, BoardGraph.toIndex(0, 0), true),
        makePiece(3, Side.Blue, PieceRank.Flag, BoardGraph.toIndex(0, 1), true),
        makePiece(4, Side.Red, PieceRank.Landmine, mineNode, true),
        makePiece(5, Side.Red, PieceRank.Flag, BoardGraph.toIndex(11, 1), true),
        makePiece(6, Side.Red, PieceRank.Company, BoardGraph.toIndex(11, 4), true)
      ],
      PlayerSlot.Player1,
      Side.Red
    );

    const ai = new JunqiAI();
    const res = ai.chooseActionWithEval(engine, {
      brain: { ...createInitialAIBrain(), skill: 0.85 },
      rng: makeRng(44)
    });
    expect(res.action).not.toBeNull();
    expect(res.action!.fromNode).toBe(platoonNode);
    expect(res.action!.toNode).toBe(mineNode);
  });

  it('FuzzSelfPlay_18FullGamesAcrossRulesAndSkillLevels_100PercentLegalAndStable', () => {
    const ruleVariants: Array<Partial<GameRulesConfig>> = [
      {
        drawRule: DrawRule.NoCapture70Steps,
        hqAttackRule: HeadquartersAttackRule.ProtectedExceptMineAndFlag,
        mineCaptureRule: CaptureSpecialRule.SmallestMovable,
        flagCaptureRule: CaptureSpecialRule.SmallestMovable
      },
      {
        drawRule: DrawRule.NoCapture70Steps,
        hqAttackRule: HeadquartersAttackRule.AllowAttack,
        mineCaptureRule: CaptureSpecialRule.EngineerOnly,
        flagCaptureRule: CaptureSpecialRule.EngineerOnly
      }
    ];

    const ai = new JunqiAI();
    let evolvingBrain = createInitialAIBrain();
    let totalPlies = 0;

    for (let g = 0; g < 18; g++) {
      const rules = ruleVariants[g % ruleVariants.length];
      const engine = new JunqiGameEngine(rules);
      engine.startNewRandomGame(1000 + g * 37);

      const rng = makeRng(5000 + g * 19);
      const recentP0: string[] = [];
      const recentP1: string[] = [];
      let lastFocus: number | null = null;
      let evalSum = 0;
      let evalCnt = 0;

      let safetyPlies = 0;
      while (engine.phase === GamePhase.Playing && safetyPlies < 320) {
        const isP1 = engine.currentTurn === PlayerSlot.Player1;
        const brain = isP1
          ? evolvingBrain
          : { ...createInitialAIBrain(), skill: g % 3 === 0 ? 0.2 : g % 3 === 1 ? 0.6 : 1.0 };

        const res = ai.chooseActionWithEval(engine, {
          brain,
          recentMoves: isP1 ? recentP1 : recentP0,
          lastFocusNode: lastFocus,
          rng
        });

        expect(res.action, `game ${g} ply ${safetyPlies} must return action`).not.toBeNull();
        expect(Number.isFinite(res.predictedEval)).toBe(true);
        expect(res.predictedEval).toBeGreaterThanOrEqual(-1);
        expect(res.predictedEval).toBeLessThanOrEqual(1);
        expect(engine.canExecuteAction(res.action!)).toBe(true);

        const evt = engine.tryExecuteAction(res.action!);
        expect(evt).not.toBeNull();

        if (isP1) {
          evalSum += res.predictedEval;
          evalCnt++;
          if (res.action!.type === ActionType.Move) {
            recentP1.push(`${res.action!.fromNode}->${res.action!.toNode}`);
            if (recentP1.length > 6) recentP1.shift();
          }
        } else if (res.action!.type === ActionType.Move) {
          recentP0.push(`${res.action!.fromNode}->${res.action!.toNode}`);
          if (recentP0.length > 6) recentP0.shift();
        }
        lastFocus = res.action!.toNode;
        safetyPlies++;
        totalPlies++;
      }

      const aiResult: 1 | -1 | 0 =
        engine.phase === GamePhase.Player1Win ? 1 : engine.phase === GamePhase.Player0Win ? -1 : 0;
      evolvingBrain = evolveAIBrain(evolvingBrain, {
        aiResult,
        totalSteps: engine.stats.totalSteps,
        playerFlips: 12,
        playerMoves: 15,
        playerCampMoves: 4,
        playerBombTrades: 1,
        playerMinesCleared: 2,
        aiMinesCleared: 1,
        avgPredictedEval: evalCnt > 0 ? evalSum / evalCnt : 0
      });

      for (const v of Object.values(evolvingBrain.weights)) {
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(0.5);
        expect(v).toBeLessThanOrEqual(1.75);
      }
    }

    expect(totalPlies).toBeGreaterThan(500);
    expect(evolvingBrain.gamesPlayed).toBe(18);
  });

  it('StrengthBenchmark_HighSkillClearlyOutperformsLowSkill', () => {
    const ai = new JunqiAI();
    const lowBrain = { ...createInitialAIBrain(), skill: 0.2 };
    const highBrain = { ...createInitialAIBrain(), skill: 1.0 };

    let highWins = 0;
    let lowWins = 0;
    let draws = 0;

    for (let g = 0; g < 16; g++) {
      const engine = new JunqiGameEngine({ drawRule: DrawRule.NoCapture70Steps });
      engine.startNewRandomGame(7000 + g * 101);
      const highIsP0 = g % 2 === 0;
      const rng = makeRng(9000 + g * 43);
      const recentP0: string[] = [];
      const recentP1: string[] = [];
      let lastFocus: number | null = null;

      let plies = 0;
      while (engine.phase === GamePhase.Playing && plies < 350) {
        const isP0 = engine.currentTurn === PlayerSlot.Player0;
        const brain = (isP0 && highIsP0) || (!isP0 && !highIsP0) ? highBrain : lowBrain;
        const res = ai.chooseActionWithEval(engine, {
          brain,
          recentMoves: isP0 ? recentP0 : recentP1,
          lastFocusNode: lastFocus,
          rng
        });
        if (!res.action) break;
        const evt = engine.tryExecuteAction(res.action);
        if (!evt) break;
        if (res.action.type === ActionType.Move) {
          const arr = isP0 ? recentP0 : recentP1;
          arr.push(`${res.action.fromNode}->${res.action.toNode}`);
          if (arr.length > 6) arr.shift();
        }
        lastFocus = res.action.toNode;
        plies++;
      }

      if (engine.phase === GamePhase.Player0Win) {
        if (highIsP0) highWins++;
        else lowWins++;
      } else if (engine.phase === GamePhase.Player1Win) {
        if (highIsP0) lowWins++;
        else highWins++;
      } else {
        draws++;
      }
    }

    // High-skill AI must decisively outperform Low-skill sparring AI
    expect(highWins).toBeGreaterThan(lowWins);
    void draws;
  });

  it('NeuralEncoder_EncodesAll4RuleTogglesAndIsBitwiseZeroCheating', () => {
    const engine = new JunqiGameEngine({
      mineCaptureRule: CaptureSpecialRule.SmallestMovable,
      flagCaptureRule: CaptureSpecialRule.EngineerOnly,
      hqAttackRule: HeadquartersAttackRule.AllowAttack,
      drawRule: DrawRule.NoCapture70Steps
    });
    engine.startNewRandomGame(8888);
    for (const n of [0, 1, 5, 10, 55, 59]) {
      engine.tryExecuteAction(flipAction(n));
    }

    const spA = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
    const glA = new Float32Array(NEURAL_GLOBAL_FEATURES);
    encodeNeuralObservation(engine, 59, spA, glA);

    // Exact rule toggles match junqi-zero/rust/src/engine.rs
    expect(glA[0]).toBe(1); // colors assigned
    expect(glA[1]).toBe(1); // mine_is_smallest
    expect(glA[2]).toBe(0); // flag_is_smallest (EngineerOnly)
    expect(glA[3]).toBe(1); // hq_allow_attack
    expect(glA[4]).toBe(1); // draw_70_enabled
    expect(spA[33 * NEURAL_NODES + 59]).toBe(1); // lastToNode channel

    // Determinizing hidden squares must leave observation 100% bitwise identical!
    const det = determinizeEngineFair(engine, makeRng(1234));
    const spB = new Float32Array(NEURAL_SPATIAL_CHANNELS * NEURAL_NODES);
    const glB = new Float32Array(NEURAL_GLOBAL_FEATURES);
    encodeNeuralObservation(det, 59, spB, glB);

    expect(Array.from(spA)).toEqual(Array.from(spB));
    expect(Array.from(glA)).toEqual(Array.from(glB));
  });

  it('NeuralIsmcts_CapturesExposedFlagAndObeysVariableRules', async () => {
    const engNode = BoardGraph.toIndex(11, 0);
    const flagNode = BoardGraph.toIndex(11, 1);

    const engine = new JunqiGameEngine({
      mineCaptureRule: CaptureSpecialRule.SmallestMovable,
      flagCaptureRule: CaptureSpecialRule.SmallestMovable
    });
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Platoon, engNode, true),
        makePiece(2, Side.Red, PieceRank.Flag, flagNode, true),
        makePiece(3, Side.Red, PieceRank.Commander, BoardGraph.toIndex(0, 0), true)
      ],
      PlayerSlot.Player1,
      Side.Red
    );

    const zeroEvaluator = async (batchSize: number) => ({
      policyLogits: new Float32Array(batchSize * NEURAL_ACTION_SPACE),
      values: new Float32Array(batchSize)
    });

    const mcts = new NeuralIsmcts();
    const res = await mcts.chooseActionWithEval(engine, zeroEvaluator, {
      determinizations: 2,
      simsPerDet: 20,
      rng: makeRng(42)
    });
    expect(res.action).not.toBeNull();
    expect(res.action!.fromNode).toBe(engNode);
    expect(res.action!.toNode).toBe(flagNode);
    expect(res.predictedEval).toBeGreaterThan(0.5);

    // Switch rule to EngineerOnly -> Platoon is NO LONGER allowed to capture Flag!
    const engOnlyEngine = new JunqiGameEngine({
      mineCaptureRule: CaptureSpecialRule.EngineerOnly,
      flagCaptureRule: CaptureSpecialRule.EngineerOnly
    });
    engOnlyEngine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Platoon, engNode, true),
        makePiece(2, Side.Red, PieceRank.Flag, flagNode, true),
        makePiece(3, Side.Red, PieceRank.Commander, BoardGraph.toIndex(0, 0), true)
      ],
      PlayerSlot.Player1,
      Side.Red
    );
    const res2 = await mcts.chooseActionWithEval(engOnlyEngine, zeroEvaluator, {
      determinizations: 2,
      simsPerDet: 12,
      rng: makeRng(42)
    });
    expect(res2.action).not.toBeNull();
    expect(res2.action!.toNode).not.toBe(flagNode);
    expect(engOnlyEngine.canExecuteAction(res2.action!)).toBe(true);
  });

  it('ClassicIsmcts_IsStrictlyZeroCheatingAndCapturesExposedFlag', () => {
    const classic = new ClassicIsmcts();
    const eng = new JunqiGameEngine();
    eng.startNewRandomGame(777);
    for (const node of [0, 5, 10, 55, 59]) {
      eng.tryExecuteAction(flipAction(node));
    }
    const permuted = new JunqiGameEngine(eng.rules, eng.graph);
    const snap = eng.exportSnapshot();
    const hiddenSlots: number[] = [];
    const hiddenPieces: Piece[] = [];
    for (let i = 0; i < snap.board.length; i++) {
      const p = snap.board[i];
      if (p && p.isAlive && !p.isRevealed) {
        hiddenSlots.push(i);
        hiddenPieces.push({ ...p });
      }
    }
    hiddenPieces.reverse();
    const nextBoard = snap.board.slice();
    for (let k = 0; k < hiddenSlots.length; k++) {
      nextBoard[hiddenSlots[k]] = { ...hiddenPieces[k], nodeIndex: hiddenSlots[k] };
    }
    permuted.importSnapshot({ ...snap, board: nextBoard });

    const r1 = classic.chooseActionWithEval(eng, {
      determinizations: 2,
      simsPerDet: 8,
      rng: makeRng(12345)
    });
    const r2 = classic.chooseActionWithEval(permuted, {
      determinizations: 2,
      simsPerDet: 8,
      rng: makeRng(12345)
    });
    expect(r1.action).toEqual(r2.action);
    expect(r1.predictedEval).toBeCloseTo(r2.predictedEval, 6);

    const flagEng = new JunqiGameEngine({ flagCaptureRule: CaptureSpecialRule.EngineerOnly });
    const flagNode = BoardGraph.toIndex(11, 1);
    flagEng.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Engineer, BoardGraph.toIndex(11, 0), true),
        makePiece(2, Side.Blue, PieceRank.Flag, flagNode, true),
        makePiece(3, Side.Blue, PieceRank.Platoon, BoardGraph.toIndex(0, 0), true)
      ],
      PlayerSlot.Player0,
      Side.Red
    );
    const flagRes = classic.chooseActionWithEval(flagEng, {
      determinizations: 2,
      simsPerDet: 8,
      rng: makeRng(99)
    });
    expect(flagRes.action?.type).toBe(ActionType.Move);
    if (flagRes.action?.type === ActionType.Move) {
      expect(flagRes.action.toNode).toBe(flagNode);
    }
  });
});
