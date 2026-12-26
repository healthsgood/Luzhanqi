import { For, Show, createEffect, createSignal, onCleanup, onMount } from 'solid-js';
import { ArchSceneController, type SceneGraphBundle } from './archScene';
import {
  ARCH_COMPARE_ROWS,
  JUNQI_EDGES,
  JUNQI_GROUP_META,
  JUNQI_NODES,
  JUNQI_STAGE_LABELS,
  JUNQI_TOTAL_PARAMS,
} from './junqiSpec';
import {
  ARCH_EDGES,
  ARCH_NODES,
  BUCKET_PRESETS,
  GROUP_META,
  STAGE_LABELS,
  getTotalParams,
  type ArchNodeSpec,
  type BucketPreset,
} from './modelSpec';
import './archStyles.css';

type ViewMode = 'doudizhu' | 'junqi' | 'compare';

const DDZ_BUNDLE: SceneGraphBundle = {
  id: 'doudizhu',
  nodes: ARCH_NODES,
  edges: ARCH_EDGES,
  loopZonePos: [0.1, 1.45, 0.0],
  loopZoneSize: [6.3, 4.4, 4.1],
  banners: [
    ['输入 & 编码器', '#4cc9f0', [-10.8, 4.1, 0.2]],
    ['事件主干  1 + 2×K + 1', '#f9a825', [0.2, 5.15, 0.0]],
    ['双流动作头  CrossActionBlock', '#ff6b6b', [1.4, -1.55, 3.8]],
    ['输出头  (仅 99 参数 / 0.10%)', '#72efdd', [11.0, 4.1, -0.8]],
  ],
  hasGodWall: true,
};

const JUNQI_BUNDLE: SceneGraphBundle = {
  id: 'junqi',
  nodes: JUNQI_NODES,
  edges: JUNQI_EDGES,
  loopZonePos: [0.1, 1.25, 0.0],
  loopZoneSize: [7.6, 4.3, 3.7],
  banners: [
    ['固定 60 格棋盘 & 全局规则', '#4cc9f0', [-10.8, 4.1, 0.2]],
    ['事件主干  1 + 4×K + 1 (图偏置)', '#f9a825', [0.1, 5.1, 0.0]],
    ['双线性策略头  From(60×16) × To(60×16)', '#ff6b6b', [7.2, -1.8, 3.4]],
    ['节点价值头  (1,723 参数)', '#72efdd', [10.6, 4.5, -1.0]],
  ],
  hasGodWall: false,
};

export default function ArchVisualizerApp() {
  let canvasHost!: HTMLDivElement;
  let controller: ArchSceneController | null = null;

  const qMode = new URLSearchParams(window.location.search).get('mode');
  const initialMode: ViewMode = qMode === 'junqi' || qMode === 'compare' ? qMode : 'doudizhu';
  const [mode, setMode] = createSignal<ViewMode>(initialMode);
  const [backend, setBackend] = createSignal<'WebGPU' | 'WebGL2' | '初始化中'>('初始化中');
  const [kLoops, setKLoops] = createSignal(initialMode === 'junqi' ? 2 : 3);
  const [heads, setHeads] = createSignal<2 | 4>(4);
  const [bucket, setBucket] = createSignal<BucketPreset>(BUCKET_PRESETS[0]);
  const [showGodCritic, setShowGodCritic] = createSignal(false);
  const [explode, setExplode] = createSignal(0);
  const [playing, setPlaying] = createSignal(true);
  const [speed, setSpeed] = createSignal(1.0);
  const [lockedStage, setLockedStage] = createSignal<number | null>(null);
  const [activeStage, setActiveStage] = createSignal(0);
  const [loopIdx, setLoopIdx] = createSignal(0);
  const [selected, setSelected] = createSignal<ArchNodeSpec | null>(null);

  const isJunqi = () => mode() === 'junqi';
  const activeBundle = () => (isJunqi() ? JUNQI_BUNDLE : DDZ_BUNDLE);
  const stageLabels = () => (isJunqi() ? JUNQI_STAGE_LABELS : STAGE_LABELS);
  const groupMeta = () => (isJunqi() ? JUNQI_GROUP_META : GROUP_META);
  const totalParams = () => (isJunqi() ? JUNQI_TOTAL_PARAMS : getTotalParams(heads()));
  const effDepth = () => (isJunqi() ? 1 + 4 * kLoops() + 1 : 1 + 2 * kLoops() + 1);
  const activeHeads = (): 2 | 4 => (isJunqi() ? 2 : heads());

  const currentParams = () => ({
    kLoops: kLoops(),
    heads: activeHeads(),
    bucket: bucket(),
    showGodCritic: !isJunqi() && showGodCritic(),
    explode: explode(),
  });

  onMount(() => {
    controller = new ArchSceneController(
      canvasHost,
      initialMode === 'junqi' ? JUNQI_BUNDLE : DDZ_BUNDLE,
      currentParams(),
      {
      onBackendReady: (b) => setBackend(b),
      onSelectNode: (n) => setSelected(n),
      onStageTick: (st, li) => {
        setActiveStage(st);
        setLoopIdx(li);
      },
    });
  });

  const switchMode = (next: ViewMode) => {
    const prevScene = mode() === 'junqi' ? 'junqi' : 'doudizhu';
    setMode(next);
    if (next === 'compare') return;
    setLockedStage(null);
    if (next === 'junqi') {
      setKLoops(2); // champion U6_1_4x2_1 default K=2
    } else if (prevScene === 'junqi') {
      setKLoops(3); // DouLoopNet DL_d32_K3 default K=3
    }
    if (next !== prevScene) {
      controller?.loadBundle(next === 'junqi' ? JUNQI_BUNDLE : DDZ_BUNDLE, {
        kLoops: next === 'junqi' ? 2 : 3,
        heads: next === 'junqi' ? 2 : heads(),
        bucket: bucket(),
        showGodCritic: next === 'doudizhu' && showGodCritic(),
        explode: explode(),
      });
    }
  };

  createEffect(() => {
    if (mode() === 'compare') return;
    controller?.applyParams(currentParams());
  });

  createEffect(() => controller?.setPlaying(playing()));
  createEffect(() => controller?.setSpeed(speed()));
  createEffect(() => controller?.setLockedStage(lockedStage()));

  onCleanup(() => {
    controller?.dispose();
    controller = null;
  });

  const stageInfo = () => stageLabels()[activeStage()] ?? stageLabels()[0];

  return (
    <div class="arch-root">
      <div class="arch-canvas" ref={canvasHost} />

      <div class="arch-topbar">
        <div class="arch-brand">
          <span class="arch-title">{isJunqi() ? 'JunqiZeroNet U6' : 'DouLoopNet'} 3D</span>
          <span class="arch-sub">
            d=32 · H={activeHeads()} (hd={32 / activeHeads()}) · {isJunqi() ? `1+4×${kLoops()}+1` : `1+2×${kLoops()}+1`}={effDepth()}L · {totalParams().toLocaleString()} params
          </span>
          <span class={`arch-badge ${backend() === 'WebGPU' ? 'arch-badge--gpu' : ''}`}>{backend()}</span>
        </div>

        <div class="arch-mode-switch">
          <button class={`arch-btn ${mode() === 'doudizhu' ? 'arch-btn--active' : ''}`} onClick={() => switchMode('doudizhu')}>
            斗地主 DouLoop
          </button>
          <button class={`arch-btn arch-btn--amber ${mode() === 'junqi' ? 'arch-btn--active' : ''}`} onClick={() => switchMode('junqi')}>
            军棋 U6_1_4x2_1
          </button>
          <button class={`arch-btn ${mode() === 'compare' ? 'arch-btn--active' : ''}`} onClick={() => switchMode('compare')}>
            架构对比
          </button>
        </div>

        <a class="arch-back" href="/">← 返回军棋</a>
      </div>

      {/* Left Control Panel */}
      <Show when={mode() !== 'compare'}>
        <div class="arch-panel arch-controls">
          <div class="arch-ctrl-group">
            <div class="arch-ctrl-label">
              <span>循环深度 K</span>
              <span class="arch-ctrl-val">K={kLoops()} (有效 {effDepth()} 层)</span>
            </div>
            <input
              class="arch-range"
              type="range"
              min={1}
              max={6}
              step={1}
              value={kLoops()}
              onInput={(e) => setKLoops(Number(e.currentTarget.value))}
            />
          </div>

          <Show when={!isJunqi()}>
            <div class="arch-ctrl-group">
              <div class="arch-ctrl-label">
                <span>注意力头数 H</span>
                <span class="arch-ctrl-val">hd = {32 / heads()}</span>
              </div>
              <div class="arch-seg">
                <button class={`arch-btn ${heads() === 4 ? 'arch-btn--active' : ''}`} onClick={() => setHeads(4)}>
                  4 头 (hd=8)
                </button>
                <button class={`arch-btn ${heads() === 2 ? 'arch-btn--active' : ''}`} onClick={() => setHeads(2)}>
                  2 头 (hd=16)
                </button>
              </div>
            </div>

            <div class="arch-ctrl-group">
              <div class="arch-ctrl-label">
                <span>(H, M) 长度分桶</span>
                <span class="arch-ctrl-val">{bucket().sharePct}% 样本</span>
              </div>
              <div class="arch-seg arch-seg--4">
                <For each={BUCKET_PRESETS}>
                  {(bp) => (
                    <button class={`arch-btn ${bucket().id === bp.id ? 'arch-btn--active' : ''}`} onClick={() => setBucket(bp)}>
                      {bp.label}
                    </button>
                  )}
                </For>
              </div>
            </div>
          </Show>

          <Show when={isJunqi()}>
            <div class="arch-ins-kv">
              <span class="arch-ins-k">棋盘节点</span>
              <span class="arch-ins-v">固定 60 (12×5)</span>
              <span class="arch-ins-k">头数</span>
              <span class="arch-ins-v">H=2 (hd=16)</span>
              <span class="arch-ins-k">线上文件</span>
              <span class="arch-ins-v">94.09 KB INT8</span>
            </div>
          </Show>

          <div class="arch-ctrl-group">
            <div class="arch-ctrl-label">
              <span>爆炸视图</span>
              <span class="arch-ctrl-val">{Math.round(explode() * 100)}%</span>
            </div>
            <input
              class="arch-range"
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={explode()}
              onInput={(e) => setExplode(Number(e.currentTarget.value))}
            />
          </div>

          <div class="arch-ctrl-group">
            <div class="arch-ctrl-label">
              <span>流速 / 播放</span>
              <span class="arch-ctrl-val">{speed().toFixed(1)}×</span>
            </div>
            <input
              class="arch-range"
              type="range"
              min={0.4}
              max={2.4}
              step={0.1}
              value={speed()}
              onInput={(e) => setSpeed(Number(e.currentTarget.value))}
            />
            <div class="arch-seg">
              <button class={`arch-btn ${playing() ? 'arch-btn--active' : ''}`} onClick={() => setPlaying(!playing())}>
                {playing() ? '暂停脉冲' : '播放脉冲'}
              </button>
              <button class="arch-btn" onClick={() => controller?.resetCamera()}>
                重置视角
              </button>
            </div>
          </div>

          <Show when={!isJunqi()}>
            <button
              class={`arch-btn arch-btn--amber ${showGodCritic() ? 'arch-btn--active' : ''}`}
              onClick={() => setShowGodCritic(!showGodCritic())}
            >
              {showGodCritic() ? '隐藏 M2 God Critic' : '显示 M2 God Critic (规划)'}
            </button>
          </Show>

          <div class="arch-hint">拖拽旋转 · 滚轮缩放 · 点击模块看详情</div>
        </div>

        {/* Right Inspector */}
        <div class="arch-panel arch-inspector">
          <Show
            when={selected()}
            fallback={
              <>
                <div class="arch-ins-title">当前阶段：{stageInfo().name}</div>
                <div class="arch-ins-desc">{stageInfo().desc}</div>
                <Show when={activeStage() === 3}>
                  <div class="arch-ins-formula">
                    推演轮次: k = {loopIdx() + 1} / {kLoops()} ({isJunqi() ? '4 块' : '2 块'}共享权重)
                  </div>
                </Show>
                <div class="arch-ins-kv">
                  <span class="arch-ins-k">模型</span>
                  <span class="arch-ins-v">{isJunqi() ? 'JunqiZeroNet U6' : 'DouLoopNet d32'}</span>
                  <span class="arch-ins-k">总参数</span>
                  <span class="arch-ins-v">{totalParams().toLocaleString()}</span>
                  <span class="arch-ins-k">渲染后端</span>
                  <span class="arch-ins-v">{backend()}</span>
                </div>
                <div class="arch-legend">
                  <For each={Object.entries(groupMeta()).filter(([k]) => !(isJunqi() && k === 'god'))}>
                    {([, m]) => (
                      <span class="arch-legend-item">
                        <span class="arch-dot" style={{ background: m.color }} />
                        {m.label}
                      </span>
                    )}
                  </For>
                </div>
              </>
            }
          >
            {(node) => {
              const pCount = () => node().params(currentParams());
              const pct = () => ((pCount() / totalParams()) * 100).toFixed(2);
              return (
                <>
                  <div class="arch-ins-head">
                    <span class="arch-ins-title">{node().label}</span>
                    <span class="arch-ins-tag" style={{ color: groupMeta()[node().group].color }}>
                      {groupMeta()[node().group].label}
                    </span>
                  </div>
                  <div class="arch-ins-desc">{node().subtitle}</div>
                  <div class="arch-ins-kv">
                    <span class="arch-ins-k">张量形状</span>
                    <span class="arch-ins-v">{node().shape(currentParams())}</span>
                    <span class="arch-ins-k">参数量</span>
                    <span class="arch-ins-v">
                      {pCount() === 0 ? '— (无参数)' : `${pCount().toLocaleString()} (${pct()}%)`}
                    </span>
                    <span class="arch-ins-k">执行阶段</span>
                    <span class="arch-ins-v">{stageLabels()[node().stage]?.name}</span>
                  </div>
                  <div class="arch-ins-formula">{node().formula}</div>
                  <div class="arch-ins-desc">{node().detail}</div>
                  <button class="arch-btn" onClick={() => controller?.selectNodeById(null)}>
                    关闭详情
                  </button>
                </>
              );
            }}
          </Show>
        </div>

        {/* Bottom Stage Timeline */}
        <div class="arch-panel arch-timeline">
          <button
            class={`arch-stage-btn ${lockedStage() === null ? 'arch-stage-btn--active' : ''}`}
            onClick={() => setLockedStage(null)}
          >
            自动循环
          </button>
          <For each={stageLabels()}>
            {(st) => {
              const isActive = () => activeStage() === st.stage;
              const isLocked = () => lockedStage() === st.stage;
              return (
                <button
                  class={`arch-stage-btn ${isActive() ? 'arch-stage-btn--active' : ''} ${isLocked() ? 'arch-stage-btn--locked' : ''}`}
                  onClick={() => setLockedStage(isLocked() ? null : st.stage)}
                >
                  {st.stage + 1}. {st.name}
                  {st.stage === 3 && activeStage() === 3 ? ` (${loopIdx() + 1}/${kLoops()})` : ''}
                </button>
              );
            }}
          </For>
        </div>
      </Show>

      {/* Side-by-side Architecture Comparison Overlay */}
      <Show when={mode() === 'compare'}>
        <div class="arch-compare-overlay">
          <div class="arch-compare-card">
            <div class="arch-ins-head">
              <span class="arch-ins-title">DouLoopNet（斗地主）vs JunqiZeroNet U6（军棋）架构对比</span>
              <span class="arch-badge">同源 nano_ml 骨架</span>
            </div>
            <div class="arch-ins-desc" style={{ 'margin-top': '6px' }}>
              两者共享 4 大现代 Transformer 改造（<strong>Looped 共享权重 + RMSNorm/QK-Norm + SwiGLU + AdaLN-Zero</strong>），差异全部集中在“变长动态动作 vs 固定 60 格棋盘图”。
            </div>
            <table class="arch-compare-table">
              <thead>
                <tr>
                  <th>维度</th>
                  <th>斗地主 DouLoopNet (DL_d32_K3)</th>
                  <th>军棋 JunqiZeroNet (U6_1_4x2_1)</th>
                  <th>设计原因</th>
                </tr>
              </thead>
              <tbody>
                <For each={ARCH_COMPARE_ROWS}>
                  {(row) => (
                    <tr>
                      <td style={{ color: '#e2e8f0', 'font-weight': 600 }}>{row.dim}</td>
                      <td class="arch-col-ddz">{row.doudizhu}</td>
                      <td class="arch-col-jq">{row.junqi}</td>
                      <td style={{ color: '#94a3b8' }}>{row.why}</td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
            <div class="arch-compare-actions">
              <button class="arch-btn arch-btn--active" onClick={() => switchMode('doudizhu')}>
                打开斗地主 3D
              </button>
              <button class="arch-btn arch-btn--amber arch-btn--active" onClick={() => switchMode('junqi')}>
                打开军棋 3D
              </button>
            </div>
          </div>
        </div>
      </Show>
    </div>
  );
}
