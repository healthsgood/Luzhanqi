import { createSignal, onCleanup, onMount, Show } from 'solid-js';
import { getAIBrainLevel } from './core/aiBrain';
import {
  CaptureSpecialRule,
  DrawRule,
  EndReason,
  GamePhase,
  HeadquartersAttackRule,
  PieceRank,
  PlayerSlot,
  Side
} from './core/enums';
import { createEmptyStats, GameRulesConfig } from './core/types';
import { JunqiSceneController, RankCardInfo, SceneGameState } from './scene/junqiSceneController';
import { loadAIBrain, loadSavedRules } from './scene/persistence';
import { resolveAutoWeatherPreset } from './scene/weatherPresets';
import GameCanvas from './ui/GameCanvas';

const RANK_DESCRIPTIONS: Record<PieceRank, string> = {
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

const END_REASON_LABELS: Record<EndReason, string> = {
  [EndReason.None]: '',
  [EndReason.FlagCaptured]: '军旗被扛走',
  [EndReason.AllMovablePiecesEliminated]: '可移动棋子全部阵亡',
  [EndReason.StalemateNoMoves]: '无棋可走（困毙）',
  [EndReason.Resigned]: '认输',
  [EndReason.DrawAgreed]: '双方求和',
  [EndReason.DrawNoCapture70]: '连续 70 步未吃子判和',
  [EndReason.DrawMaxTotalSteps1000]: '总步数达到 1000 步判和'
};

export default function App() {
  const initialBrain = loadAIBrain();
  const [game, setGame] = createSignal<SceneGameState>({
    activePreset: resolveAutoWeatherPreset(),
    viewMode: 'menu',
    phase: GamePhase.Playing,
    endReason: EndReason.None,
    currentTurn: PlayerSlot.Player0,
    player0Side: Side.None,
    player1Side: Side.None,
    isAiThinking: false,
    canUndo: false,
    aiLevel: getAIBrainLevel(initialBrain),
    aiGamesPlayed: initialBrain.gamesPlayed,
    aiModelName: null,
    aiBackend: null,
    aiModelError: null,
    stats: createEmptyStats(),
    remainingRedMines: 3,
    remainingBlueMines: 3,
    lastToast: ''
  });
  const [rules, setRules] = createSignal<GameRulesConfig>(loadSavedRules());
  const [rankCard, setRankCard] = createSignal<RankCardInfo | null>(null);
  const [showRules, setShowRules] = createSignal(false);
  const checkWideLayout = () =>
    typeof window !== 'undefined'
      ? window.innerWidth / Math.max(1, window.innerHeight) >= 0.95
      : true;

  const [isWideLayout, setIsWideLayout] = createSignal(checkWideLayout());

  let controller: JunqiSceneController | null = null;
  let modelFileInput: HTMLInputElement | undefined;

  const updateLayout = () => {
    setIsWideLayout(checkWideLayout());
  };

  onMount(() => {
    updateLayout();
    window.addEventListener('resize', updateLayout);
  });

  onCleanup(() => {
    window.removeEventListener('resize', updateLayout);
  });

  const applyRuleUpdate = (partial: Partial<GameRulesConfig>) => {
    const next = { ...rules(), ...partial };
    setRules(next);
    controller?.updateRules(partial);
  };

  const hasStartedMatch = () => game().stats.totalSteps > 0 && game().phase === GamePhase.Playing;

  return (
    <div
      class="app-shell"
      style="position:relative;width:100vw;height:100vh;overflow:hidden;background:#1e1712;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;"
    >
      <GameCanvas
        onControllerReady={(ctrl) => {
          controller = ctrl;
          setRules(ctrl.getRules());
        }}
        onStateChange={setGame}
        onRankCard={setRankCard}
      />

      {/* MENU VIEW: Clean title + Start/Continue + Rules directly over courtyard */}
      <Show when={game().viewMode === 'menu'}>
        <div
          class="menu-overlay"
          style="position:fixed;z-index:10;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0;gap:28px;pointer-events:none;"
        >
          <div style="text-align:center;text-shadow:0 6px 24px rgba(0,0,0,0.68);">
            <h1 style="margin:0;color:#fff4db;font-size:clamp(46px,6.8vw,72px);font-weight:900;letter-spacing:18px;padding-left:18px;">
              军棋
            </h1>
          </div>

          <div style="display:flex;flex-direction:column;align-items:center;gap:14px;pointer-events:auto;">
            <div style="display:flex;gap:14px;">
              <Show when={hasStartedMatch()}>
                <button
                  type="button"
                  class="junqi-btn junqi-btn-jade"
                  style="padding:14px 36px;font-size:20px;letter-spacing:3px;border-radius:16px;"
                  onClick={() => controller?.setViewMode('play')}
                >
                  继续对局
                </button>
              </Show>

              <button
                type="button"
                class="junqi-btn junqi-btn-primary"
                style="padding:14px 46px;font-size:21px;letter-spacing:4px;border-radius:16px;"
                onClick={() => {
                  if (game().phase !== GamePhase.Playing || game().stats.totalSteps > 0) {
                    controller?.startNewGame();
                  }
                  controller?.setViewMode('play');
                }}
              >
                {hasStartedMatch() ? '重开新局' : '开始游戏'}
              </button>
            </div>

            <button
              type="button"
              class="junqi-btn"
              style="padding:10px 34px;font-size:16px;letter-spacing:3px;border-radius:14px;"
              onClick={() => setShowRules(true)}
            >
              规则
            </button>
          </div>
        </div>
      </Show>

      {/* PLAY VIEW: Adaptive dock (right vertical rail on wide screens, top horizontal bar on tall/narrow screens) */}
      <Show when={game().viewMode === 'play'}>
        <div class={`junqi-dock ${isWideLayout() ? 'junqi-dock-vertical' : 'junqi-dock-horizontal'}`}>
          {/* Curved hollow back arrow to Menu */}
          <button
            type="button"
            class="junqi-btn junqi-icon-btn"
            aria-label="返回菜单"
            title="返回菜单"
            onClick={() => controller?.setViewMode('menu')}
          >
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
            >
              <path d="M9 14L4 9l5-5" />
              <path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11" />
            </svg>
          </button>

          <button
            type="button"
            class="junqi-btn"
            disabled={!game().canUndo}
            onClick={() => controller?.undoMove()}
          >
            悔棋
          </button>

          <button
            type="button"
            class="junqi-btn"
            disabled={game().phase !== GamePhase.Playing}
            onClick={() => controller?.agreeDraw()}
          >
            求和
          </button>

          <button
            type="button"
            class="junqi-btn junqi-btn-danger"
            disabled={game().phase !== GamePhase.Playing}
            onClick={() => controller?.resign()}
          >
            认输
          </button>

          <div
            style={
              isWideLayout()
                ? 'margin-top:4px;padding-top:8px;border-top:1px solid rgba(231,194,125,0.22);display:flex;flex-direction:column;align-items:center;gap:3px;color:#e6d5b2;font-size:12px;font-weight:700;line-height:1.25;white-space:nowrap;'
                : 'margin-left:2px;padding-left:8px;border-left:1px solid rgba(231,194,125,0.22);display:flex;flex-direction:row;align-items:center;gap:8px;color:#e6d5b2;font-size:12px;font-weight:700;white-space:nowrap;'
            }
          >
            <span>红雷:{game().remainingRedMines}</span>
            <span>蓝雷:{game().remainingBlueMines}</span>
            <span>步:{game().stats.totalSteps}</span>
          </div>
        </div>
      </Show>

      {/* Long-Press Large Elder-Friendly Rank Card */}
      <Show when={rankCard()}>
        {(card) => (
          <div
            style={`position:fixed;z-index:30;left:50%;bottom:max(20px,env(safe-area-inset-bottom));transform:translateX(-50%);min-width:280px;max-width:90vw;padding:18px 28px;border-radius:18px;background:rgba(24,18,13,0.94);border:2.5px solid ${
              card().side === Side.Red ? '#ff8a80' : '#82b1ff'
            };color:#fff4db;text-align:center;box-shadow:0 16px 40px rgba(0,0,0,0.6);pointer-events:none;`}
          >
            <div style="font-size:15px;font-weight:700;opacity:0.9;">
              {card().side === Side.Red ? '红方棋子' : '蓝方棋子'}
            </div>
            <div
              style={`font-size:44px;font-weight:900;letter-spacing:4px;margin:4px 0;color:${
                card().side === Side.Red ? '#ff8a80' : '#82b1ff'
              };`}
            >
              {card().label}
            </div>
            <div style="font-size:15px;color:#f2dfbc;line-height:1.45;">
              {RANK_DESCRIPTIONS[card().rank]}
            </div>
          </div>
        )}
      </Show>

      {/* Rules & Settings Modal (includes Difficulty; closed via top-right × or backdrop click) */}
      <Show when={showRules()}>
        <div class="junqi-modal-backdrop" onClick={() => setShowRules(false)}>
          <div class="junqi-modal-card" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              class="junqi-btn junqi-close-btn"
              aria-label="关闭"
              onClick={() => setShowRules(false)}
            >
              ×
            </button>

            <h2 style="margin:0 0 12px;font-size:22px;color:#ffe1a3;letter-spacing:2px;">规则与设置</h2>
            <p style="margin:0 0 16px;font-size:14px;line-height:1.65;color:#e6d6b8;">
              翻棋模式：开局 50 子背面朝上（10 个行营留空），先翻定色。司令＞军长＞师长＞旅长＞团长＞营长＞连长＞排长＞工兵；同级同归于尽；炸弹可与非军旗棋子同归（可炸雷）。须先清完对方 3 颗地雷方可扛走军旗。长按任意明子可放大查看军衔说明。
            </p>

            <div style="display:flex;flex-direction:column;gap:12px;font-size:14px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
                <span style="color:#f2dfbc;font-weight:700;">对手棋力</span>
                <div style="display:flex;align-items:center;gap:10px;">
                  <span style="color:#ffe1a3;font-weight:700;">
                    Lv.{game().aiLevel} · 已对弈 {game().aiGamesPlayed} 局
                  </span>
                  <button
                    type="button"
                    class="junqi-btn junqi-btn-chip"
                    onClick={() => controller?.resetAIBrain()}
                  >
                    重置
                  </button>
                </div>
              </div>

              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
                <span style="color:#f2dfbc;font-weight:700;">神经网络</span>
                <div style="display:flex;align-items:center;gap:8px;">
                  <input
                    ref={modelFileInput}
                    type="file"
                    accept=".onnx"
                    style="display:none;"
                    onChange={(e) => {
                      const file = e.currentTarget.files?.[0];
                      if (file) controller?.loadLocalOnnxModel(file);
                      e.currentTarget.value = '';
                    }}
                  />
                  <Show
                    when={game().aiModelName}
                    fallback={
                      <button
                        type="button"
                        class="junqi-btn junqi-btn-chip"
                        onClick={() => modelFileInput?.click()}
                      >
                        加载 .onnx
                      </button>
                    }
                  >
                    {(name) => (
                      <>
                        <span style="color:#a5d6a7;font-size:12px;font-weight:700;max-width:155px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                          {name()} ({game().aiBackend})
                        </span>
                        <button
                          type="button"
                          class="junqi-btn junqi-btn-chip"
                          onClick={() => controller?.unloadOnnxModel()}
                        >
                          卸载
                        </button>
                      </>
                    )}
                  </Show>
                </div>
              </div>
              <Show when={game().aiModelError}>
                {(err) => (
                  <div style="font-size:12px;color:#ff8a80;text-align:right;margin-top:-6px;">
                    {err()}
                  </div>
                )}
              </Show>

              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#f2dfbc;font-weight:700;">和棋规则</span>
                <button
                  type="button"
                  class="junqi-btn junqi-btn-chip junqi-btn-chip-active"
                  onClick={() =>
                    applyRuleUpdate({
                      drawRule:
                        rules().drawRule === DrawRule.NoCapture70Steps
                          ? DrawRule.Unlimited
                          : DrawRule.NoCapture70Steps
                    })
                  }
                >
                  {rules().drawRule === DrawRule.NoCapture70Steps ? '70步未吃子和棋' : '不限步数'}
                </button>
              </div>

              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#f2dfbc;font-weight:700;">大本营攻击</span>
                <button
                  type="button"
                  class="junqi-btn junqi-btn-chip junqi-btn-chip-active"
                  onClick={() =>
                    applyRuleUpdate({
                      hqAttackRule:
                        rules().hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag
                          ? HeadquartersAttackRule.AllowAttack
                          : HeadquartersAttackRule.ProtectedExceptMineAndFlag
                    })
                  }
                >
                  {rules().hqAttackRule === HeadquartersAttackRule.ProtectedExceptMineAndFlag
                    ? '保护（雷/旗可吃）'
                    : '允许吃子'}
                </button>
              </div>

              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#f2dfbc;font-weight:700;">挖雷 / 扛旗资格</span>
                <button
                  type="button"
                  class="junqi-btn junqi-btn-chip junqi-btn-chip-active"
                  onClick={() => {
                    const next =
                      rules().mineCaptureRule === CaptureSpecialRule.EngineerOnly
                        ? CaptureSpecialRule.SmallestMovable
                        : CaptureSpecialRule.EngineerOnly;
                    applyRuleUpdate({ mineCaptureRule: next, flagCaptureRule: next });
                  }}
                >
                  {rules().mineCaptureRule === CaptureSpecialRule.EngineerOnly ? '仅工兵' : '最小可移动子'}
                </button>
              </div>
            </div>
          </div>
        </div>
      </Show>

      {/* Result & Match Stats Modal */}
      <Show when={game().phase !== GamePhase.Playing && game().viewMode === 'play'}>
        <div class="junqi-modal-backdrop">
          <div class="junqi-modal-card" style="text-align:center;width:min(400px,92vw);">
            <h2 style="margin:0;font-size:32px;color:#ffe1a3;">
              {game().phase === GamePhase.Player0Win
                ? '🎉 胜利！'
                : game().phase === GamePhase.Player1Win
                ? '惜败'
                : '和棋'}
            </h2>
            <p style="margin:8px 0 18px;font-size:15px;color:#e6d6b8;">
              {END_REASON_LABELS[game().endReason]}
            </p>

            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;text-align:left;background:rgba(0,0,0,0.28);padding:12px 14px;border-radius:12px;font-size:14px;margin-bottom:20px;">
              <span>总步数：{game().stats.totalSteps}</span>
              <span>悔棋次数：{game().stats.undoCount}</span>
              <span>红方翻棋：{game().stats.redFlips}</span>
              <span>蓝方翻棋：{game().stats.blueFlips}</span>
              <span>红方吃子：{game().stats.redCaptures}</span>
              <span>蓝方吃子：{game().stats.blueCaptures}</span>
              <span>红方排雷：{game().stats.redMinesCleared}</span>
              <span>蓝方排雷：{game().stats.blueMinesCleared}</span>
            </div>

            <div style="display:flex;gap:12px;justify-content:center;">
              <button
                type="button"
                class="junqi-btn junqi-btn-primary"
                style="padding:11px 28px;font-size:16px;"
                onClick={() => controller?.startNewGame()}
              >
                再来一局
              </button>
              <button
                type="button"
                class="junqi-btn"
                style="padding:11px 22px;font-size:16px;"
                onClick={() => controller?.setViewMode('menu')}
              >
                返回菜单
              </button>
            </div>
          </div>
        </div>
      </Show>
    </div>
  );
}
