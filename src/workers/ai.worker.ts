import { AIBrainState } from '../core/aiBrain';
import { JunqiAI } from '../core/junqiAI';
import { JunqiGameEngine } from '../core/junqiEngine';
import { GameRulesConfig, MoveAction } from '../core/types';
import { GameSnapshot } from '../core/undoStack';

export interface AIWorkerRequest {
  requestId: number;
  snapshot: GameSnapshot;
  rules: GameRulesConfig;
  brain: AIBrainState;
  recentMoves: string[];
  lastFocusNode: number | null;
}

export interface AIWorkerResponse {
  requestId: number;
  action: MoveAction | null;
  predictedEval: number;
}

const ai = new JunqiAI();

self.onmessage = (event: MessageEvent<AIWorkerRequest>) => {
  const { requestId, snapshot, rules, brain, recentMoves, lastFocusNode } = event.data;
  try {
    const engine = new JunqiGameEngine(rules);
    engine.importSnapshot(snapshot);
    const { action, predictedEval } = ai.chooseActionWithEval(engine, {
      brain,
      recentMoves,
      lastFocusNode
    });
    const response: AIWorkerResponse = { requestId, action, predictedEval };
    self.postMessage(response);
  } catch {
    const response: AIWorkerResponse = { requestId, action: null, predictedEval: 0 };
    self.postMessage(response);
  }
};
