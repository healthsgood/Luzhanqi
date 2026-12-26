/**
 * Single source of truth for the DouLoopNet (DL_d32_K3) 3D Architecture Visualizer.
 * Every dimension, parameter count, formula, and bucket share matches the verified Python/MLX source:
 *   - douloop/python/douloop/model.py
 *   - douloop/python/douloop/mlx_model.py
 */

export type ArchGroup =
  | 'input'
  | 'encoder'
  | 'trunk'
  | 'loop'
  | 'action'
  | 'output'
  | 'cond'
  | 'god';

export interface BucketPreset {
  id: string;
  label: string;
  h: number;
  m: number;
  sharePct: number;
  note: string;
}

export const BUCKET_PRESETS: BucketPreset[] = [
  { id: '24x16', label: '24×16', h: 24, m: 16, sharePct: 61.5, note: '绝大多数短/中局（61.5% 样本）' },
  { id: '32x32', label: '32×32', h: 32, m: 32, sharePct: 19.7, note: '常规对局（19.7% 样本）' },
  { id: '48x48', label: '48×48', h: 48, m: 48, sharePct: 12.8, note: '复杂手牌/较长对局（12.8% 样本）' },
  { id: '64x96', label: '64×96', h: 64, m: 96, sharePct: 6.1, note: '长尾满容量（仅 6.1% 样本）' },
];

export interface ArchSimParams {
  kLoops: number;      // 1..6 (default 3)
  heads: 2 | 4;        // default 4 (hd=8)
  bucket: BucketPreset;
  showGodCritic: boolean;
  explode: number;     // 0..1
}

export interface ArchNodeSpec {
  id: string;
  label: string;
  subtitle: string;
  group: ArchGroup;
  position: [number, number, number];
  size: [number, number, number];
  color: string;
  params: (p: ArchSimParams) => number;
  shape: (p: ArchSimParams) => string;
  formula: string;
  detail: string;
  kind?: 'box' | 'token_h' | 'token_a' | 'norm' | 'anchor' | 'head' | 'god' | 'board_60' | 'rel_matrix' | 'bilinear_grid';
  hasHeads?: boolean;
  isLoopCore?: boolean;
  isGod?: boolean;
  /** Execution stage index (for highlighting during step/play). */
  stage: number;
}

export interface ArchEdgeSpec {
  id: string;
  from: string;
  to: string;
  kind: 'event' | 'cond' | 'loop' | 'cross' | 'action' | 'out' | 'god';
  label: string;
  /** Optional intermediate world-space control points for clean non-overlapping splines. */
  via?: [number, number, number][];
  /** Execution stage index when pulses travel along this edge. */
  stage: number;
}

export const GROUP_META: Record<ArchGroup, { label: string; color: string }> = {
  input: { label: '输入张量', color: '#4cc9f0' },
  cond: { label: '规则条件 (AdaLN-Zero)', color: '#c77dff' },
  encoder: { label: '嵌入编码器', color: '#56cfe1' },
  trunk: { label: '事件主干 (AdaLNBlock)', color: '#43aa8b' },
  loop: { label: '循环核心 (共享权重 ×K)', color: '#f9a825' },
  action: { label: '双流动作头 (CrossAction)', color: '#ff6b6b' },
  output: { label: '输出头 (0.10%)', color: '#72efdd' },
  god: { label: 'M2 上帝 Critic (仅训练)', color: '#9aa5b1' },
};

export const BASE_D = 32;
export const BASE_FFN_H = 80;
export const TOTAL_PARAMS_H4 = 100_387; // exact verified from MLX tree_flatten
export const TOTAL_PARAMS_H2 = 100_483; // exact verified (extra +96 from 2x larger q_norm_w/k_norm_w per attention site)

export function getTotalParams(heads: 2 | 4): number {
  return heads === 4 ? TOTAL_PARAMS_H4 : TOTAL_PARAMS_H2;
}

function qkNormDelta(heads: 2 | 4): number {
  // Each attention site has q_norm_w + k_norm_w of length head_dim (8 for H=4, 16 for H=2 -> +16 per site).
  return heads === 4 ? 0 : 16;
}

export const STAGE_LABELS: { stage: number; name: string; desc: string }[] = [
  { stage: 0, name: '输入编码', desc: 'r_vec / s_vec / h_vec / a_vec 映射到 D=32，拼接 s_tok 与右对齐 h_tok' },
  { stage: 1, name: 'AdaLN 条件广播', desc: 'cond (B,32) 通过零初始化线性层向各 Block 注入 (γ, β)' },
  { stage: 2, name: 'Prelude 前奏', desc: 'pre_blocks[0] 整理初始局面与历史，保存残差锚点 x0' },
  { stage: 3, name: 'Loop 循环核心 ×K', desc: '2 个共享权重的 AdaLNBlock 反复执行 K 轮（每轮注入 0.25·x0 + step_emb[k]）' },
  { stage: 4, name: 'Postlude 尾声', desc: 'post_blocks[0] 收拢 → out_norm → ctx (B, 1+H, 32)' },
  { stage: 5, name: 'Cross-Action 交叉', desc: '动作 Q 读局面 ctx 的 K/V → 动作间横向 SA 互相“比价” → SwiGLU' },
  { stage: 6, name: '输出打分', desc: 'ctx[:,0] → WP/EV 双头；a_out + a_valid mask → action_logits' },
];

export const ARCH_NODES: ArchNodeSpec[] = [
  // ---- Inputs & Rule Condition ----
  {
    id: 'r_vec',
    label: 'r_vec',
    subtitle: '规则向量',
    group: 'input',
    position: [-12.0, 5.2, -3.5],
    size: [1.55, 0.9, 1.3],
    color: '#c77dff',
    params: () => 0,
    shape: () => '(B, 12)',
    formula: '规则特征: 3P/4P · 欢乐/标准 · 不洗牌 · 明牌',
    detail: '全局规则向量，不进入 token 序列，经 rule_enc 编码为 cond 后通过 AdaLN-Zero 动态调制每一层。',
    stage: 0,
  },
  {
    id: 'rule_enc',
    label: 'rule_enc',
    subtitle: 'MLP 规则编码',
    group: 'cond',
    position: [-9.0, 5.2, -3.5],
    size: [2.0, 1.1, 1.5],
    color: '#c77dff',
    params: () => 1472,
    shape: () => '(B, 32)',
    formula: 'cond = Linear(32→32)(SiLU(Linear(12→32)(r_vec)))',
    detail: '输出 cond (B, 32)，是全网所有 AdaLN-Zero 层的条件源。参数: rule_enc0(416) + rule_enc1(1,056) = 1,472。',
    stage: 1,
  },
  {
    id: 's_vec',
    label: 's_vec',
    subtitle: '静态局面',
    group: 'input',
    position: [-12.4, 2.2, 0.0],
    size: [1.6, 1.6, 1.6],
    color: '#4cc9f0',
    params: () => 0,
    shape: () => '(B, 182)',
    formula: '手牌 + 牌型平面 + 公共记牌 + Oracle min_steps',
    detail: '严格零作弊：仅含己方手牌、公共可见信息与本地启发式牌型/步数统计。',
    stage: 0,
  },
  {
    id: 'static_enc',
    label: 'static_enc',
    subtitle: 'MLP → s_tok',
    group: 'encoder',
    position: [-9.5, 2.2, 0.0],
    size: [2.0, 1.35, 1.5],
    color: '#56cfe1',
    params: () => 6912,
    shape: () => '(B, 1, 32)',
    formula: 's_tok = Linear(32→32)(SiLU(Linear(182→32)(s_vec)))',
    detail: '占据事件序列第 0 位（类似 [CLS]），永远有效 (s_ok=True)，最终 ctx[:,0] 送给 WP/EV 头。参数: 5,856 + 1,056 = 6,912。',
    stage: 0,
  },
  {
    id: 'h_vec',
    label: 'h_vec',
    subtitle: '出牌历史 (右对齐)',
    group: 'input',
    position: [-12.4, -0.5, 0.0],
    size: [1.7, 1.6, 2.4],
    color: '#4cc9f0',
    kind: 'token_h',
    params: () => 0,
    shape: (p) => `(B, ${p.bucket.h}, 24)`,
    formula: `桶容量 H=${64} 上限 · 右对齐 · 有效掩码 h_valid`,
    detail: '每条历史出牌事件占 1 个 token，最新出牌永远在最右端。分桶裁剪 -H: 时零信息丢失，74.1% 无效 padding 被跳过。',
    stage: 0,
  },
  {
    id: 'hist_enc',
    label: 'hist_enc + pos',
    subtitle: '右对齐位置编码',
    group: 'encoder',
    position: [-9.5, -0.5, 0.0],
    size: [2.0, 1.3, 1.8],
    color: '#56cfe1',
    params: () => 2848, // hist_enc(800) + hist_pos(2048)
    shape: (p) => `(B, ${p.bucket.h}, 32)`,
    formula: 'h_tok = Linear(24→32)(h_vec) + hist_pos[:, -H:, :]',
    detail: 'hist_pos 总表 (1, 64, 32) = 2,048 参数，永远切片尾段 -H:，保证“距今第几步”严格对齐。hist_enc = 800 参数。',
    stage: 0,
  },
  {
    id: 'a_vec',
    label: 'a_vec',
    subtitle: '候选合法动作',
    group: 'input',
    position: [-12.4, -4.4, 3.6],
    size: [1.7, 1.3, 2.6],
    color: '#ff9f9f',
    kind: 'token_a',
    params: () => 0,
    shape: (p) => `(B, ${p.bucket.m}, 32)`,
    formula: '牌型 + Δmin_steps + 拆牌/队友管上标记',
    detail: '中位数仅 4 个合法动作（88.9% 传统 padding 浪费）。通过 (H,M) 分桶和 Metal kernel 统一 skip 无效 key。',
    stage: 0,
  },
  {
    id: 'act_enc',
    label: 'act_enc',
    subtitle: 'MLP → a_tok',
    group: 'encoder',
    position: [-9.2, -4.4, 3.6],
    size: [2.0, 1.2, 1.6],
    color: '#ff8787',
    params: () => 2112,
    shape: (p) => `(B, ${p.bucket.m}, 32)`,
    formula: 'a_tok = Linear(32→32)(SiLU(Linear(32→32)(a_vec)))',
    detail: '双流之一“动作流”的入口编码器。参数: 1,056 + 1,056 = 2,112。',
    stage: 0,
  },

  // ---- Event Trunk (1 + 2*K + 1) ----
  {
    id: 'pre_block',
    label: 'pre_blocks[0]',
    subtitle: 'AdaLNBlock (前奏)',
    group: 'trunk',
    position: [-5.8, 1.0, 0.0],
    size: [2.2, 2.5, 2.6],
    color: '#43aa8b',
    hasHeads: true,
    params: (p) => 16080 + qkNormDelta(p.heads),
    shape: (p) => `(B, ${1 + p.bucket.h}, 32)`,
    formula: 'AdaLN→QK-Norm MHA→Proj(+x) → AdaLN→SwiGLU(32→80→32)(+x)',
    detail: '独立权重。norms 80 + qkv 3,072 + proj 1,024 + SwiGLU 7,680 + ada(32→128) 4,224 = 16,080（H=4）。',
    stage: 2,
  },
  {
    id: 'x0_anchor',
    label: 'x0 锚点',
    subtitle: '残差重注入 + step_emb',
    group: 'loop',
    position: [-3.1, 3.35, 0.0],
    size: [1.85, 0.85, 1.4],
    color: '#ffd166',
    kind: 'anchor',
    params: () => 192, // loop_step_emb (6, 32)
    shape: (p) => `step_emb[${Math.min(p.kLoops - 1, 5)}] (32,)`,
    formula: 'x = x + 0.25 · x0 + loop_step_emb[min(k, 5)]',
    detail: '循环前存下快照 x0，每轮加回 0.25×x0 防止遗忘原始牌局；loop_step_emb (6×32 = 192) 让共享层区分当前第几轮。',
    stage: 3,
  },
  {
    id: 'loop_block_0',
    label: 'loop_blocks[0]',
    subtitle: '共享核心 A (×K)',
    group: 'loop',
    position: [-1.4, 1.0, 0.0],
    size: [2.15, 2.65, 2.65],
    color: '#f9a825',
    hasHeads: true,
    isLoopCore: true,
    params: (p) => 16080 + qkNormDelta(p.heads),
    shape: (p) => `(B, ${1 + p.bucket.h}, 32) · ×${p.kLoops}`,
    formula: 'AdaLN(fused) → QK-Norm Masked Attn(fused) → SwiGLU',
    detail: '与 loop_blocks[1] 串联反复执行 K 次（默认 K=3）。磁盘仅存 1 份权重，换取 2×K 倍有效深度！',
    stage: 3,
  },
  {
    id: 'loop_block_1',
    label: 'loop_blocks[1]',
    subtitle: '共享核心 B (×K)',
    group: 'loop',
    position: [1.6, 1.0, 0.0],
    size: [2.15, 2.65, 2.65],
    color: '#f48c06',
    hasHeads: true,
    isLoopCore: true,
    params: (p) => 16080 + qkNormDelta(p.heads),
    shape: (p) => `(B, ${1 + p.bucket.h}, 32) · ×${p.kLoops}`,
    formula: 'AdaLN(fused) → QK-Norm Masked Attn(fused) → SwiGLU',
    detail: '每轮结束若 k < K-1 则回流至 x0 锚点进入下一轮推演；K=3 时有效事件深度 = 1 + 2×3 + 1 = 8 层。',
    stage: 3,
  },
  {
    id: 'post_block',
    label: 'post_blocks[0]',
    subtitle: 'AdaLNBlock (尾声)',
    group: 'trunk',
    position: [5.0, 1.0, 0.0],
    size: [2.2, 2.5, 2.6],
    color: '#43aa8b',
    hasHeads: true,
    params: (p) => 16080 + qkNormDelta(p.heads),
    shape: (p) => `(B, ${1 + p.bucket.h}, 32)`,
    formula: 'AdaLN → QK-Norm Masked Attn → SwiGLU',
    detail: '独立权重，负责在 K 轮共享迭代后整合最终局面上下文特征，参数结构同 pre_blocks[0]。',
    stage: 4,
  },
  {
    id: 'out_norm',
    label: 'out_norm',
    subtitle: 'RMSNorm → ctx',
    group: 'trunk',
    position: [7.8, 1.0, 0.0],
    size: [1.2, 2.2, 2.2],
    color: '#52b788',
    kind: 'norm',
    params: () => 32,
    shape: (p) => `ctx (B, ${1 + p.bucket.h}, 32)`,
    formula: 'ctx = RMSNorm(x, out_norm_w, 1e-6)',
    detail: '事件流出口：第 0 位 ctx[:,0] 送入 WP/EV 双头，全量 ctx 作为 K/V 供给 CrossActionBlock。',
    stage: 4,
  },

  // ---- Dual State Heads ----
  {
    id: 'wp_head',
    label: 'wp_head',
    subtitle: '胜率 logit',
    group: 'output',
    position: [11.0, 2.5, -0.9],
    size: [1.85, 1.05, 1.4],
    color: '#72efdd',
    kind: 'head',
    params: () => 33,
    shape: () => '(B,)',
    formula: 'wp_logit = Linear(32→1)(ctx[:, 0]) · BCE权=0.30',
    detail: '预测己方最终获胜概率的 logit（仅 33 个参数，占全网 0.03%）。',
    stage: 6,
  },
  {
    id: 'ev_head',
    label: 'ev_head',
    subtitle: 'symlog 得分',
    group: 'output',
    position: [11.0, 0.6, -0.9],
    size: [1.85, 1.05, 1.4],
    color: '#64dfdf',
    kind: 'head',
    params: () => 33,
    shape: () => '(B,)',
    formula: 'ev = Linear(32→1)(ctx[:, 0]) · symlog MSE权=0.20',
    detail: 'symlog(x) = sign(x)·log(1+|x|)，压缩斗地主炸弹翻倍带来的大方差（仅 33 参数）。',
    stage: 6,
  },

  // ---- Action Stream (CrossActionBlock split into 3 visual stages) ----
  {
    id: 'ca_cross',
    label: 'Cross-Attn',
    subtitle: '动作查局面 ctx',
    group: 'action',
    position: [-2.2, -4.4, 3.6],
    size: [2.2, 2.0, 2.3],
    color: '#ff6b6b',
    hasHeads: true,
    params: (p) => 4096 + 64 + qkNormDelta(p.heads) + 64 + 6336, // cross proj + nq/nkv + qk + ada(6*32)
    shape: (p) => `Q(${p.bucket.m}) × K/V(${1 + p.bucket.h})`,
    formula: 'aq=AdaLN(a) · cv=RMSNorm(ctx) · Masked Cross-Attn(ctx_valid)',
    detail: 'CrossActionBlock 第 1 步：每个合法动作主动读取局面与历史上下文。含 CrossAction 共享的 ada(32→192)=6,336 参数。',
    stage: 5,
  },
  {
    id: 'ca_sa',
    label: 'Action SA',
    subtitle: '动作间横向比价',
    group: 'action',
    position: [1.2, -4.4, 3.6],
    size: [2.2, 2.0, 2.3],
    color: '#fa5252',
    hasHeads: true,
    params: (p) => 4096 + 32 + 16 + qkNormDelta(p.heads),
    shape: (p) => `(${p.bucket.m} × ${p.bucket.m}) Masked`,
    formula: 'ah=AdaLN(a) · Masked Self-Attn(a_valid) · sa_out(+a)',
    detail: 'CrossActionBlock 第 2 步：让炸弹、顺子、过牌等全部合法动作彼此直接对比权衡（M1.1 暴涨的核心功臣之一）。',
    stage: 5,
  },
  {
    id: 'ca_ffn',
    label: 'SwiGLU FFN',
    subtitle: '32 → 80 → 32',
    group: 'action',
    position: [4.6, -4.4, 3.6],
    size: [2.05, 1.85, 2.1],
    color: '#e03131',
    params: () => 7680 + 32,
    shape: (p) => `(B, ${p.bucket.m}, 32)`,
    formula: 'h2=AdaLN(a) · w_down(SiLU(w_gate(h2)) * w_up(h2)) (+a)',
    detail: 'CrossActionBlock 第 3 步：门控前馈提炼每个动作最终特征（三步合计 CrossActionBlock = 22,368 参数，H=4）。',
    stage: 5,
  },
  {
    id: 'act_norm',
    label: 'act_norm',
    subtitle: 'RMSNorm',
    group: 'action',
    position: [7.6, -4.4, 3.6],
    size: [1.15, 1.75, 1.8],
    color: '#ff8787',
    kind: 'norm',
    params: () => 32,
    shape: (p) => `(B, ${p.bucket.m}, 32)`,
    formula: 'a_out = RMSNorm(a_tok, act_norm_w, 1e-6)',
    detail: '动作流出口归一化（32 参数）。',
    stage: 6,
  },
  {
    id: 'score_head',
    label: 'score_head',
    subtitle: '合法动作 logits',
    group: 'output',
    position: [11.0, -4.4, 3.6],
    size: [2.0, 1.35, 1.65],
    color: '#72efdd',
    kind: 'head',
    params: () => 33,
    shape: (p) => `(B, ${p.bucket.m})`,
    formula: 'logits = where(a_valid, Linear(32→1)(a_out), -1e4)',
    detail: '逐动作打分并屏蔽非法槽位（仅 33 参数，占全网 0.03%）。',
    stage: 6,
  },

  // ---- Optional M2 Privileged God Critic (training-only ghost) ----
  {
    id: 'god_critic',
    label: 'God Critic (M2)',
    subtitle: '特权全知 · 仅训练期',
    group: 'god',
    position: [2.5, 5.4, -4.4],
    size: [4.6, 1.5, 1.9],
    color: '#9aa5b1',
    kind: 'god',
    isGod: true,
    params: () => 0,
    shape: () => 'Q_god(s_full, a_joint) − b_i',
    formula: 'A_i^cf = Q_god(s_t, a_t) − b_i(s_t, a_-i)',
    detail: '计划中的 M2 CTDE 上帝角色：读取三家手牌 + 底牌构造反事实优势，推理部署时完全断开且不打包，杜绝特权泄漏。',
    stage: 6,
  },
];

export const ARCH_EDGES: ArchEdgeSpec[] = [
  // Encoders
  { id: 'e_r_re', from: 'r_vec', to: 'rule_enc', kind: 'cond', label: '(B,12)', stage: 0 },
  { id: 'e_s_se', from: 's_vec', to: 'static_enc', kind: 'event', label: '(B,182)', stage: 0 },
  { id: 'e_h_he', from: 'h_vec', to: 'hist_enc', kind: 'event', label: '(B,H,24)', stage: 0 },
  { id: 'e_a_ae', from: 'a_vec', to: 'act_enc', kind: 'action', label: '(B,M,32)', stage: 0 },

  // Concat into pre_block
  { id: 'e_se_pre', from: 'static_enc', to: 'pre_block', kind: 'event', label: 's_tok', via: [[-7.6, 1.9, 0.0]], stage: 0 },
  { id: 'e_he_pre', from: 'hist_enc', to: 'pre_block', kind: 'event', label: 'h_tok', via: [[-7.6, 0.1, 0.0]], stage: 0 },

  // AdaLN-Zero condition broadcast
  { id: 'e_c_pre', from: 'rule_enc', to: 'pre_block', kind: 'cond', label: 'cond', via: [[-7.0, 4.4, -2.5]], stage: 1 },
  { id: 'e_c_l0', from: 'rule_enc', to: 'loop_block_0', kind: 'cond', label: 'cond', via: [[-3.8, 5.1, -2.8]], stage: 1 },
  { id: 'e_c_l1', from: 'rule_enc', to: 'loop_block_1', kind: 'cond', label: 'cond', via: [[-0.5, 5.3, -3.1]], stage: 1 },
  { id: 'e_c_post', from: 'rule_enc', to: 'post_block', kind: 'cond', label: 'cond', via: [[2.4, 5.1, -2.8]], stage: 1 },
  { id: 'e_c_ca', from: 'rule_enc', to: 'ca_cross', kind: 'cond', label: 'cond', via: [[-7.6, 3.0, 3.2], [-4.8, -1.6, 3.9]], stage: 1 },

  // Prelude -> x0 & Loop Core
  { id: 'e_pre_x0', from: 'pre_block', to: 'x0_anchor', kind: 'loop', label: 'snapshot x0', via: [[-4.8, 2.9, 0.0]], stage: 2 },
  { id: 'e_pre_l0', from: 'pre_block', to: 'loop_block_0', kind: 'event', label: 'x', stage: 2 },
  { id: 'e_x0_l0', from: 'x0_anchor', to: 'loop_block_0', kind: 'loop', label: '0.25·x0 + step', stage: 3 },
  { id: 'e_l0_l1', from: 'loop_block_0', to: 'loop_block_1', kind: 'loop', label: 'x', stage: 3 },
  // Loop return arc!
  {
    id: 'e_l1_back',
    from: 'loop_block_1',
    to: 'x0_anchor',
    kind: 'loop',
    label: 'loop ×K',
    via: [[1.6, 3.55, 0.8], [-0.8, 3.95, 0.9]],
    stage: 3,
  },

  // Loop -> Post -> out_norm
  { id: 'e_l1_post', from: 'loop_block_1', to: 'post_block', kind: 'event', label: 'x', stage: 4 },
  { id: 'e_post_on', from: 'post_block', to: 'out_norm', kind: 'event', label: 'x', stage: 4 },

  // out_norm -> Dual Heads
  { id: 'e_on_wp', from: 'out_norm', to: 'wp_head', kind: 'out', label: 'ctx[:,0]', via: [[9.4, 2.1, -0.5]], stage: 6 },
  { id: 'e_on_ev', from: 'out_norm', to: 'ev_head', kind: 'out', label: 'ctx[:,0]', via: [[9.4, 0.8, -0.5]], stage: 6 },

  // out_norm -> Cross-Attention K/V bridge!
  {
    id: 'e_on_cross',
    from: 'out_norm',
    to: 'ca_cross',
    kind: 'cross',
    label: 'ctx (K/V)',
    via: [[7.8, -1.6, 1.4], [2.4, -2.0, 2.6], [-1.8, -2.5, 3.4]],
    stage: 5,
  },

  // Action stream
  { id: 'e_ae_cross', from: 'act_enc', to: 'ca_cross', kind: 'action', label: 'a_tok', stage: 5 },
  { id: 'e_cross_sa', from: 'ca_cross', to: 'ca_sa', kind: 'action', label: 'a', stage: 5 },
  { id: 'e_sa_ffn', from: 'ca_sa', to: 'ca_ffn', kind: 'action', label: 'a', stage: 5 },
  { id: 'e_ffn_an', from: 'ca_ffn', to: 'act_norm', kind: 'action', label: 'a', stage: 6 },
  { id: 'e_an_sh', from: 'act_norm', to: 'score_head', kind: 'out', label: 'a_out', stage: 6 },

  // Optional M2 God Critic dotted feedback links (training-only)
  { id: 'e_god_l0', from: 'god_critic', to: 'loop_block_0', kind: 'god', label: 'A_i^cf (sg)', via: [[0.5, 4.1, -2.5]], stage: 6 },
  { id: 'e_god_sh', from: 'god_critic', to: 'score_head', kind: 'god', label: '优势信号', via: [[9.2, 4.3, -2.8], [11.6, 0.5, 1.5]], stage: 6 },
];
