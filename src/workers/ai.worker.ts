import { AIDifficulty } from '../core/enums';
import { JunqiAI } from '../core/junqiAI';
import { JunqiGameEngine } from '../core/junqiEngine';
import { GameRulesConfig, MoveAction } from '../core/types';
import { GameSnapshot } from '../core/undoStack';

export interface AIWorkerRequest {
  requestId: number;
  snapshot: GameSnapshot;
  rules: GameRulesConfig;
  difficulty: AIDifficulty;
}

export interface AIWorkerResponse {
  requestId: number;
  action: MoveAction | null;
}

const ai = new JunqiAI();

self.onmessage = (event: MessageEvent<AIWorkerRequest>) => {
  const { requestId, snapshot, rules, difficulty } = event.data;
  const engine = new JunqiGameEngine(rules);
  engine.importSnapshot(snapshot);
  const action = ai.chooseAction(engine, difficulty);
  const response: AIWorkerResponse = { requestId, action };
  self.postMessage(response);
};
