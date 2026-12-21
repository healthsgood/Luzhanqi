import { describe, expect, it } from 'vitest';
import { createInitialAIBrain, evolveAIBrain, getAIBrainLevel } from '../aiBrain';
import { BoardGraph } from '../boardGraph';
import { JunqiAI } from '../junqiAI';
import {
  CaptureSpecialRule,
  CombatOutcome,
  DrawRule,
  EndReason,
  GamePhase,
  HeadquartersAttackRule,
  NodeType,
  oppositeSide,
  PieceRank,
  PlayerSlot,
  Side
} from '../enums';
import { JunqiGameEngine } from '../junqiEngine';
import { flipAction, moveAction, Piece } from '../types';

function makePiece(
  id: number,
  side: Side,
  rank: PieceRank,
  nodeIndex: number,
  isRevealed = true
): Piece {
  return { id, side, rank, nodeIndex, isRevealed, isAlive: true };
}

describe('JunqiCore', () => {
  it('RandomSetup_Places50FaceDownPieces_Leaves10CampsEmpty', () => {
    const engine = new JunqiGameEngine();
    engine.startNewRandomGame(42);

    let pieceCount = 0;
    let campPieceCount = 0;
    let revealedCount = 0;

    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (p) {
        pieceCount++;
        if (p.isRevealed) revealedCount++;
        if (engine.graph.nodes[i].type === NodeType.Camp) campPieceCount++;
      }
    }

    expect(pieceCount).toBe(50);
    expect(campPieceCount).toBe(0);
    expect(revealedCount).toBe(0);

    // Verify exact 25 Red + 25 Blue pieces (including both Commanders and Corps!)
    let redCount = 0;
    let blueCount = 0;
    let redCmd = 0;
    let blueCmd = 0;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      const p = engine.getPieceAt(i);
      if (!p) continue;
      if (p.side === Side.Red) {
        redCount++;
        if (p.rank === PieceRank.Commander) redCmd++;
      } else if (p.side === Side.Blue) {
        blueCount++;
        if (p.rank === PieceRank.Commander) blueCmd++;
      }
    }
    expect(redCount).toBe(25);
    expect(blueCount).toBe(25);
    expect(redCmd).toBe(1);
    expect(blueCmd).toBe(1);
  });

  it('BoardViewProjector_StrictlyHidesFaceDownSideAndRank', () => {
    const engine = new JunqiGameEngine();
    engine.startNewRandomGame(123);

    const view = engine.getProjectedBoard();
    for (const cell of view) {
      if (cell.isOccupied) {
        expect(cell.isRevealed).toBe(false);
        expect(cell.visibleSide).toBeNull();
        expect(cell.visibleRank).toBeNull();
      }
    }
  });

  it('FirstFlip_AssignsPlayerColors', () => {
    const engine = new JunqiGameEngine();
    engine.startNewRandomGame(7);

    let firstNode = -1;
    for (let i = 0; i < BoardGraph.NODE_COUNT; i++) {
      if (engine.getPieceAt(i)) {
        firstNode = i;
        break;
      }
    }

    const expectedSide = engine.getPieceAt(firstNode)!.side;
    const evt = engine.tryExecuteAction(flipAction(firstNode));
    expect(evt).not.toBeNull();
    expect(evt!.assignedColors).toBe(true);
    expect(engine.player0Side).toBe(expectedSide);
    expect(engine.player1Side).toBe(oppositeSide(expectedSide));
  });

  it('Railway_NonEngineerMovesStraightAndIsBlocked', () => {
    const graph = new BoardGraph();
    const from = BoardGraph.toIndex(1, 0);
    const straightTo = BoardGraph.toIndex(5, 0);
    const turnTo = BoardGraph.toIndex(5, 2);
    const blocker = BoardGraph.toIndex(3, 0);

    const path = graph.findPath(from, straightTo, false, () => false);
    expect(path).not.toBeNull();
    expect(path!.length).toBe(5);

    expect(graph.findPath(from, straightTo, false, (idx) => idx === blocker)).toBeNull();
    expect(graph.findPath(from, turnTo, false, () => false)).toBeNull();
  });

  it('Railway_EngineerCanTurn_AndMountainBlocksCols1And3', () => {
    const graph = new BoardGraph();
    const from = BoardGraph.toIndex(1, 0);
    const turnTo = BoardGraph.toIndex(5, 2);

    const path = graph.findPath(from, turnTo, true, () => false);
    expect(path).not.toBeNull();
    expect(path!.length).toBeGreaterThan(4);

    expect(graph.hasDirectEdge(BoardGraph.toIndex(5, 1), BoardGraph.toIndex(6, 1))).toBe(false);
    expect(graph.hasDirectEdge(BoardGraph.toIndex(5, 3), BoardGraph.toIndex(6, 3))).toBe(false);
  });

  it('Camp_ProtectsOccupantFromAttack', () => {
    const engine = new JunqiGameEngine();
    const attackerNode = BoardGraph.toIndex(2, 0);
    const campNode = BoardGraph.toIndex(2, 1);

    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Commander, attackerNode),
        makePiece(2, Side.Blue, PieceRank.Platoon, campNode)
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    expect(engine.canExecuteAction(moveAction(attackerNode, campNode))).toBe(false);
  });

  it('Headquarters_ProtectedToggle', () => {
    const hqNode = BoardGraph.toIndex(11, 1);
    const adjNode = BoardGraph.toIndex(11, 0);

    const engineProtected = new JunqiGameEngine({
      hqAttackRule: HeadquartersAttackRule.ProtectedExceptMineAndFlag
    });
    engineProtected.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Commander, adjNode),
        makePiece(2, Side.Blue, PieceRank.Platoon, hqNode)
      ],
      PlayerSlot.Player0,
      Side.Red
    );
    expect(engineProtected.canExecuteAction(moveAction(adjNode, hqNode))).toBe(false);

    const engineAllow = new JunqiGameEngine({
      hqAttackRule: HeadquartersAttackRule.AllowAttack
    });
    engineAllow.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Commander, adjNode),
        makePiece(2, Side.Blue, PieceRank.Platoon, hqNode)
      ],
      PlayerSlot.Player0,
      Side.Red
    );
    expect(engineAllow.canExecuteAction(moveAction(adjNode, hqNode))).toBe(true);
  });

  it('Flag_RequiresAllMinesCleared_AndBombCannotDestroyFlag', () => {
    const flagNode = BoardGraph.toIndex(11, 1);
    const engNode = BoardGraph.toIndex(11, 0);
    const mineNode = BoardGraph.toIndex(10, 0);
    const bombNode = BoardGraph.toIndex(11, 2);

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Engineer, engNode),
        makePiece(2, Side.Red, PieceRank.Bomb, bombNode),
        makePiece(3, Side.Blue, PieceRank.Landmine, mineNode),
        makePiece(4, Side.Blue, PieceRank.Flag, flagNode)
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    expect(engine.canExecuteAction(moveAction(engNode, flagNode))).toBe(false);
    expect(engine.canExecuteAction(moveAction(bombNode, flagNode))).toBe(false);

    const evt = engine.tryExecuteAction(moveAction(engNode, mineNode));
    expect(evt).not.toBeNull();
    expect(engine.countRemainingMines(Side.Blue)).toBe(0);
    expect(engine.stats.redMinesCleared).toBe(1);
  });

  it('BombVsLandmine_CountsAsMineCleared', () => {
    const bombNode = BoardGraph.toIndex(10, 0);
    const mineNode = BoardGraph.toIndex(10, 1);

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Bomb, bombNode),
        makePiece(2, Side.Red, PieceRank.Engineer, BoardGraph.toIndex(0, 0)),
        makePiece(3, Side.Blue, PieceRank.Landmine, mineNode),
        makePiece(4, Side.Blue, PieceRank.Commander, BoardGraph.toIndex(11, 4))
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    const evt = engine.tryExecuteAction(moveAction(bombNode, mineNode));
    expect(evt).not.toBeNull();
    expect(evt!.outcome).toBe(CombatOutcome.BothDestroyed);
    expect(engine.countRemainingMines(Side.Blue)).toBe(0);
    expect(engine.stats.redMinesCleared).toBe(1);
    expect(engine.stats.redBombTrades).toBe(1);
  });

  it('SmallestMovableRule_TransfersToPlatoonWhenEngineersGone', () => {
    const platoonNode = BoardGraph.toIndex(11, 0);
    const flagNode = BoardGraph.toIndex(11, 1);

    const engine = new JunqiGameEngine({
      mineCaptureRule: CaptureSpecialRule.SmallestMovable,
      flagCaptureRule: CaptureSpecialRule.SmallestMovable
    });
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Platoon, platoonNode),
        makePiece(2, Side.Red, PieceRank.Bomb, BoardGraph.toIndex(0, 0)),
        makePiece(3, Side.Blue, PieceRank.Flag, flagNode)
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    const evt = engine.tryExecuteAction(moveAction(platoonNode, flagNode));
    expect(evt).not.toBeNull();
    expect(evt!.resultingPhase).toBe(GamePhase.Player0Win);
    expect(evt!.resultingReason).toBe(EndReason.FlagCaptured);
  });

  it('EqualRank_MutuallyDestroyed', () => {
    const a = BoardGraph.toIndex(5, 0);
    const b = BoardGraph.toIndex(5, 1);

    const engine = new JunqiGameEngine();
    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Division, a),
        makePiece(2, Side.Red, PieceRank.Platoon, BoardGraph.toIndex(0, 0)),
        makePiece(3, Side.Blue, PieceRank.Division, b),
        makePiece(4, Side.Blue, PieceRank.Platoon, BoardGraph.toIndex(11, 4))
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    const evt = engine.tryExecuteAction(moveAction(a, b));
    expect(evt).not.toBeNull();
    expect(evt!.outcome).toBe(CombatOutcome.BothDestroyed);
    expect(engine.getPieceAt(a)).toBeNull();
    expect(engine.getPieceAt(b)).toBeNull();
  });

  it('DrawAfter70StepsWithoutCapture', () => {
    const engine = new JunqiGameEngine({
      drawRule: DrawRule.NoCapture70Steps,
      noCaptureDrawLimit: 70
    });
    const r0 = BoardGraph.toIndex(0, 0);
    const r1 = BoardGraph.toIndex(0, 1);
    const b0 = BoardGraph.toIndex(11, 4);
    const b1 = BoardGraph.toIndex(11, 3);

    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Platoon, r0),
        makePiece(2, Side.Blue, PieceRank.Platoon, b0)
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    for (let step = 0; step < 35; step++) {
      expect(engine.tryExecuteAction(moveAction(step % 2 === 0 ? r0 : r1, step % 2 === 0 ? r1 : r0))).not.toBeNull();
      if (engine.phase !== GamePhase.Playing) break;
      expect(engine.tryExecuteAction(moveAction(step % 2 === 0 ? b0 : b1, step % 2 === 0 ? b1 : b0))).not.toBeNull();
    }

    expect(engine.phase).toBe(GamePhase.Draw);
    expect(engine.endReason).toBe(EndReason.DrawNoCapture70);
  });

  it('Undo_RevertsFullRoundInPvE_AndRestoresExactState', () => {
    const engine = new JunqiGameEngine({ isPvE: true, allowUndo: true });
    const r0 = BoardGraph.toIndex(0, 0);
    const r1 = BoardGraph.toIndex(0, 1);
    const b0 = BoardGraph.toIndex(11, 4);
    const b1 = BoardGraph.toIndex(11, 3);

    engine.loadCustomBoard(
      [
        makePiece(1, Side.Red, PieceRank.Commander, r0),
        makePiece(2, Side.Blue, PieceRank.Commander, b0)
      ],
      PlayerSlot.Player0,
      Side.Red
    );

    expect(engine.tryExecuteAction(moveAction(r0, r1))).not.toBeNull();
    expect(engine.tryExecuteAction(moveAction(b0, b1))).not.toBeNull();
    expect(engine.stats.totalSteps).toBe(2);

    expect(engine.undo()).toBe(true);
    expect(engine.stats.totalSteps).toBe(0);
    expect(engine.currentTurn).toBe(PlayerSlot.Player0);
    expect(engine.getPieceAt(r0)).not.toBeNull();
    expect(engine.getPieceAt(r1)).toBeNull();
    expect(engine.getPieceAt(b0)).not.toBeNull();
    expect(engine.getPieceAt(b1)).toBeNull();
    expect(engine.stats.undoCount).toBe(1);
  });

  it('AIBrain_StartsGentleAndGrowsStrongerOverMatches', () => {
    let brain = createInitialAIBrain();
    expect(getAIBrainLevel(brain)).toBe(1);
    expect(brain.skill).toBeCloseTo(0.2, 2);

    for (let i = 0; i < 15; i++) {
      brain = evolveAIBrain(brain, {
        aiResult: -1,
        totalSteps: 48,
        playerFlips: 14,
        playerMoves: 10,
        playerCampMoves: 4,
        playerBombTrades: 2,
        playerMinesCleared: 3,
        aiMinesCleared: 1,
        avgPredictedEval: 0.1
      });
    }

    expect(brain.gamesPlayed).toBe(15);
    expect(getAIBrainLevel(brain)).toBeGreaterThanOrEqual(6);
    expect(brain.weights.threatCaution).toBeGreaterThan(1.0);
    expect(brain.weights.threatCaution).toBeLessThanOrEqual(1.75);
    expect(brain.opponent.bombAggression).toBeGreaterThan(0.5);
  });

  it('JunqiAI_CapturesExposedFlagImmediately_EvenAtLowSkill', () => {
    const engine = new JunqiGameEngine();
    const engNode = BoardGraph.toIndex(11, 0);
    const flagNode = BoardGraph.toIndex(11, 1);

    engine.loadCustomBoard(
      [
        makePiece(1, Side.Blue, PieceRank.Engineer, engNode),
        makePiece(2, Side.Red, PieceRank.Flag, flagNode),
        makePiece(3, Side.Red, PieceRank.Platoon, BoardGraph.toIndex(0, 0))
      ],
      PlayerSlot.Player1,
      Side.Red
    );

    const ai = new JunqiAI();
    const res = ai.chooseActionWithEval(engine, { brain: createInitialAIBrain() });
    expect(res.action).not.toBeNull();
    expect(res.action!.fromNode).toBe(engNode);
    expect(res.action!.toNode).toBe(flagNode);
  });

  it('JunqiAI_HighSkillDecidesFastWithinBudget', () => {
    const engine = new JunqiGameEngine();
    engine.startNewRandomGame(99);
    // Flip a few pieces to create a mid-game position
    engine.tryExecuteAction(flipAction(BoardGraph.toIndex(0, 0)));
    engine.tryExecuteAction(flipAction(BoardGraph.toIndex(11, 0)));
    engine.tryExecuteAction(flipAction(BoardGraph.toIndex(5, 0)));

    const maxBrain = { ...createInitialAIBrain(), skill: 1.0 };
    const ai = new JunqiAI();
    const t0 = performance.now();
    const res = ai.chooseActionWithEval(engine, { brain: maxBrain });
    const elapsed = performance.now() - t0;

    expect(res.action).not.toBeNull();
    expect(elapsed).toBeLessThan(150);
  });
});
