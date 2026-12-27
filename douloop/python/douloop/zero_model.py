"""Next-gen DouLoop RL-Zero model (v2 & v3 trunks + M3 Max presets + optional belief head).

Strictly zero-cheating:
  - Actor inputs NEVER include any hidden opponent cards or privileged belief targets.
  - `feat_ver=2` preserves `MlxDouLoopNet` (`182/32`) 100% untouched for all existing checkpoints.
  - `feat_ver=3` uses `MlxDouLoopV3Net` (`479/80`, 4 semantic tokens, `4x15` thermometer,
    `role_in_adaln` from `s_vec[:, 472:475]`).
  - Optional `belief_head` is TRAINING-ONLY (stripped in `save_actor_weights()`):
      * `"basic6"`: 6 binary logits `[next/prev has_joker, has_2, has_bomb]`
      * `"full30"`: `(B, 30, 5)` 5-class CE logits predicting exact `0..4` rank counts for `next[15], prev[15]`
  - Optional `opp_style_dim` slot is pre-wired for Phase 3 cross-game opponent style conditioning (`z_opp`).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from douloop import _core
from douloop.mlx_model import MlxAdaLNBlock, MlxCrossActionBlock, MlxDouLoopNet
from douloop.model import DouLoopConfig
from nano_ml.mlx_fused_kernels import fused_msl_enabled


@dataclass
class ZeroConfig:
    static_dim: int = _core.DL_STATIC_FEATS
    hist_dim: int = _core.DL_HIST_DIM
    act_dim: int = _core.DL_ACT_DIM
    rule_dim: int = _core.DL_RULE_DIM
    max_hist: int = 64
    d_model: int = 128
    num_heads: int = 8
    ffn_mult: float = 2.5
    num_prelude: int = 1
    num_loop_blocks: int = 2
    num_postlude: int = 1
    default_loops: int = 3
    cond_dim: int = 32
    role_in_adaln: bool = True
    semantic_tokens: bool = True
    act_loops: int = 2
    feat_ver: int = 2
    # Pre-wired future switches (zero cost when 0 / False Day 1):
    opp_style_dim: int = 0
    use_belief_head: bool = False
    belief_mode: str = "basic6"  # "basic6" | "full30"
    belief_dim: int = _core.DL_BELIEF_DIM

    def to_douloop_cfg(self) -> DouLoopConfig:
        return DouLoopConfig(
            static_dim=self.static_dim,
            hist_dim=self.hist_dim,
            act_dim=self.act_dim,
            rule_dim=self.rule_dim + self.opp_style_dim,
            max_hist=self.max_hist,
            d_model=self.d_model,
            num_heads=self.num_heads,
            ffn_mult=self.ffn_mult,
            num_prelude=self.num_prelude,
            num_loop_blocks=self.num_loop_blocks,
            num_postlude=self.num_postlude,
            default_loops=self.default_loops,
            role_in_adaln=self.role_in_adaln,
            cond_dim=self.cond_dim,
            semantic_tokens=self.semantic_tokens,
            act_loops=self.act_loops,
        )


PRESETS: dict[str, dict] = {
    "d32_lite": dict(d_model=32, num_heads=4, num_prelude=0, num_loop_blocks=1, num_postlude=0, default_loops=8, cond_dim=16),
    "d32_champ": dict(d_model=32, num_heads=4, num_prelude=1, num_loop_blocks=4, num_postlude=1, default_loops=2, cond_dim=16),
    "d64_fast": dict(d_model=64, num_heads=4, num_prelude=1, num_loop_blocks=2, num_postlude=1, default_loops=3, cond_dim=16),
    "m3max_1m": dict(d_model=128, num_heads=8, num_prelude=1, num_loop_blocks=2, num_postlude=1, default_loops=3, cond_dim=32),
    "m3max_1m6": dict(d_model=128, num_heads=8, num_prelude=1, num_loop_blocks=4, num_postlude=1, default_loops=2, cond_dim=32),
}


def build_zero_config(
    preset: str,
    use_belief_head: bool = False,
    opp_style_dim: int = 0,
    feat_ver: int = 2,
    belief_mode: str = "basic6",
) -> ZeroConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}', expected one of {list(PRESETS)}")
    if feat_ver not in (2, 3):
        raise ValueError(f"Unsupported feat_ver={feat_ver}, expected 2 or 3")
    if belief_mode not in ("basic6", "full30"):
        raise ValueError(f"Unsupported belief_mode='{belief_mode}', expected 'basic6' or 'full30'")
    static_dim = _core.DL3_STATIC_DIM if feat_ver == 3 else _core.DL_STATIC_FEATS
    act_dim = _core.DL3_ACT_DIM if feat_ver == 3 else _core.DL_ACT_DIM
    belief_dim = _core.DL3_BELIEF_FULL_DIM if belief_mode == "full30" else _core.DL_BELIEF_DIM
    return ZeroConfig(
        **PRESETS[preset],
        static_dim=static_dim,
        act_dim=act_dim,
        feat_ver=feat_ver,
        use_belief_head=use_belief_head,
        belief_mode=belief_mode,
        belief_dim=belief_dim,
        opp_style_dim=opp_style_dim,
    )


class MlxDouLoopV3Net(nn.Module):
    """DouLoop v3 Actor/Value trunk (`479/80` features, 4 semantic state tokens, `role_in_adaln` @ `472:475`)."""

    def __init__(self, cfg: DouLoopConfig, use_fused_msl: bool | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_fused_msl = use_fused_msl
        d = cfg.d_model
        cd = cfg.cond_dim if getattr(cfg, "cond_dim", 0) > 0 else d
        self.semantic_tokens = True
        self.act_loops = max(1, int(getattr(cfg, "act_loops", 1)))
        self.n_state_tok = 4
        ffn_h = max(8, int(round(d * cfg.ffn_mult / 8) * 8))
        cond_in_dim = cfg.rule_dim + (3 if getattr(cfg, "role_in_adaln", False) else 0)
        self.rule_enc0 = nn.Linear(cond_in_dim, cd)
        self.rule_enc1 = nn.Linear(cd, cd)
        # Exact 1:1 partition of 479-dim v3 `s_vec` into 4 semantic tokens:
        #   own  [0:122]   (122): own 4x15 + chains + bombs + rocket + min_steps
        #   pool [122:245] (123): others 4x15 + played_all 4x15 + others threat stats
        #   pub  [245:425] (180): bottom 4x15 + open_next 4x15 + open_prev 4x15
        #   meta [425:479] (54) : one-hot counts + d12 + last_rel + role(472:475) + bomb + open_flags(476:478) + own_tot
        self.tok_own = nn.Linear(122, d)
        self.tok_pool = nn.Linear(123, d)
        self.tok_pub = nn.Linear(180, d)
        self.tok_meta = nn.Linear(54, d)
        self.state_pos = mx.random.normal((1, 4, d)) * 0.02
        self.hist_enc = nn.Linear(cfg.hist_dim, d)
        self.hist_pos = mx.random.normal((1, cfg.max_hist, d)) * 0.02
        self.act_enc0 = nn.Linear(cfg.act_dim, d)
        self.act_enc1 = nn.Linear(d, d)
        self.loop_step_emb = mx.random.normal((cfg.max_loops, d)) * 0.02
        if self.act_loops > 1:
            self.act_step_emb = mx.random.normal((self.act_loops, d)) * 0.02

        self.pre_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd, use_fused_msl=use_fused_msl) for _ in range(cfg.num_prelude)]
        self.loop_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd, use_fused_msl=use_fused_msl) for _ in range(cfg.num_loop_blocks)]
        self.post_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd, use_fused_msl=use_fused_msl) for _ in range(cfg.num_postlude)]
        self.cross_blocks = [MlxCrossActionBlock(d, cfg.num_heads, ffn_h, cond_dim=cd, use_fused_msl=use_fused_msl) for _ in range(cfg.num_cross_layers)]

        self.out_norm_w = mx.ones((d,))
        self.act_norm_w = mx.ones((d,))
        self.score_head = nn.Linear(d, 1)
        self.wp_head = nn.Linear(d, 1)
        self.ev_head = nn.Linear(d, 1)

    def _encode_trunk(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        bsz, h_len, _ = h_vec.shape
        cond_in = mx.concatenate([r_vec, s_vec[:, 472:475]], axis=-1) if getattr(self.cfg, "role_in_adaln", False) else r_vec
        cond = self.rule_enc1(nn.silu(self.rule_enc0(cond_in)))
        t_own = self.tok_own(s_vec[:, 0:122])
        t_pool = self.tok_pool(s_vec[:, 122:245])
        t_pub = self.tok_pub(s_vec[:, 245:425])
        t_meta = self.tok_meta(s_vec[:, 425:479])
        s_tok = mx.stack([t_own, t_pool, t_pub, t_meta], axis=1) + self.state_pos.astype(h_vec.dtype)
        h_tok = self.hist_enc(h_vec) + self.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
        x = mx.concatenate([s_tok, h_tok], axis=1)
        s_ok = mx.ones((bsz, self.n_state_tok), dtype=mx.bool_)
        ctx_valid = mx.concatenate([s_ok, h_valid], axis=1)
        use_fused = fused_msl_enabled(self.use_fused_msl)
        ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
        for blk in self.pre_blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)
        x0 = x
        loops = self.cfg.default_loops if num_loops is None else int(num_loops)
        for k in range(loops):
            step = self.loop_step_emb[min(k, self.cfg.max_loops - 1)][None, None, :].astype(x.dtype)
            x = x + self.cfg.loop_inject_scale * x0 + step
            for blk in self.loop_blocks:
                x = blk(x, cond, ctx_bias, ctx_valid)
        for blk in self.post_blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)
        ctx = mx.fast.rms_norm(x, self.out_norm_w, 1e-6)
        state_out = mx.mean(ctx[:, : self.n_state_tok, :], axis=1)
        return ctx, state_out, cond, ctx_valid

    def _score_actions(
        self,
        a_vec: mx.array,
        ctx: mx.array,
        cond: mx.array,
        ctx_valid: mx.array,
        a_valid: mx.array,
    ) -> mx.array:
        use_fused = fused_msl_enabled(self.use_fused_msl)
        ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=ctx.dtype), mx.array(-1e4, dtype=ctx.dtype))
        a_bias = None if use_fused else mx.where(a_valid[:, None, None, :], mx.array(0.0, dtype=ctx.dtype), mx.array(-1e4, dtype=ctx.dtype))
        a_tok = self.act_enc1(nn.silu(self.act_enc0(a_vec)))
        if self.act_loops > 1:
            a0 = a_tok
            for ak in range(self.act_loops):
                astep = self.act_step_emb[ak][None, None, :].astype(a_tok.dtype)
                a_tok = a_tok + 0.25 * a0 + astep if ak > 0 else a_tok + astep
                for cblk in self.cross_blocks:
                    a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)
        else:
            for cblk in self.cross_blocks:
                a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)
        a_out = mx.fast.rms_norm(a_tok, self.act_norm_w, 1e-6)
        logits = self.score_head(a_out).squeeze(-1)
        return mx.where(a_valid, logits, mx.array(-1e4, dtype=logits.dtype))

    def __call__(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        a_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        a_valid: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        ctx, state_out, cond, ctx_valid = self._encode_trunk(s_vec, h_vec, r_vec, h_valid, num_loops=num_loops)
        logits = self._score_actions(a_vec, ctx, cond, ctx_valid, a_valid)
        wp_logit = self.wp_head(state_out).squeeze(-1)
        ev_pred = self.ev_head(state_out).squeeze(-1)
        return logits, wp_logit, ev_pred


def build_actor_core(zcfg: ZeroConfig, use_fused_msl: bool = True) -> MlxDouLoopNet | MlxDouLoopV3Net:
    cfg = zcfg.to_douloop_cfg()
    if zcfg.feat_ver == 3:
        return MlxDouLoopV3Net(cfg, use_fused_msl=use_fused_msl)
    return MlxDouLoopNet(cfg, use_fused_msl=use_fused_msl)


class DouLoopZeroNet(nn.Module):
    """Wraps `MlxDouLoopNet` (v2) or `MlxDouLoopV3Net` (v3) with optional training-only belief head."""

    def __init__(self, zcfg: ZeroConfig, use_fused_msl: bool = True) -> None:
        super().__init__()
        self.zcfg = zcfg
        self.feat_ver = int(zcfg.feat_ver)
        self.belief_mode = zcfg.belief_mode
        self.core = build_actor_core(zcfg, use_fused_msl=use_fused_msl)
        self.use_belief_head = bool(zcfg.use_belief_head)
        if self.use_belief_head:
            out_dim = (_core.DL3_BELIEF_FULL_DIM * 5) if self.belief_mode == "full30" else _core.DL_BELIEF_DIM
            self.belief_head = nn.Linear(zcfg.d_model, out_dim)

    def _encode_trunk(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        m = self.core
        if self.feat_ver == 3:
            return m._encode_trunk(s_vec, h_vec, r_vec, h_valid, num_loops=num_loops)
        bsz, h_len, _ = h_vec.shape
        cond_in = mx.concatenate([r_vec, s_vec[:, 113:116]], axis=-1) if m.cfg.role_in_adaln else r_vec
        cond = m.rule_enc1(nn.silu(m.rule_enc0(cond_in)))
        if m.semantic_tokens:
            t_own = m.tok_own(mx.concatenate([s_vec[:, 0:15], s_vec[:, 181:182]], axis=-1))
            t_pool = m.tok_pool(mx.concatenate([s_vec[:, 15:30], s_vec[:, 90:105]], axis=-1))
            t_pub = m.tok_pub(s_vec[:, 30:90])
            t_shape = m.tok_shape(s_vec[:, 121:181])
            t_meta = m.tok_meta(s_vec[:, 105:121])
            s_tok = mx.stack([t_own, t_pool, t_pub, t_shape, t_meta], axis=1) + m.state_pos.astype(h_vec.dtype)
        else:
            s_tok = m.static_enc1(nn.silu(m.static_enc0(s_vec)))[:, None, :]
        h_tok = m.hist_enc(h_vec) + m.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
        x = mx.concatenate([s_tok, h_tok], axis=1)
        s_ok = mx.ones((bsz, m.n_state_tok), dtype=mx.bool_)
        ctx_valid = mx.concatenate([s_ok, h_valid], axis=1)
        use_fused = fused_msl_enabled(m.use_fused_msl)
        ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
        for blk in m.pre_blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)
        x0 = x
        loops = m.cfg.default_loops if num_loops is None else int(num_loops)
        for k in range(loops):
            step = m.loop_step_emb[min(k, m.cfg.max_loops - 1)][None, None, :].astype(x.dtype)
            x = x + m.cfg.loop_inject_scale * x0 + step
            for blk in m.loop_blocks:
                x = blk(x, cond, ctx_bias, ctx_valid)
        for blk in m.post_blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)
        ctx = mx.fast.rms_norm(x, m.out_norm_w, 1e-6)
        state_out = mx.mean(ctx[:, : m.n_state_tok, :], axis=1) if m.semantic_tokens else ctx[:, 0, :]
        return ctx, state_out, cond, ctx_valid

    def _project_belief(self, state_out: mx.array) -> mx.array:
        raw = self.belief_head(state_out)
        if self.belief_mode == "full30":
            return raw.reshape(raw.shape[0], _core.DL3_BELIEF_FULL_DIM, 5)
        return raw

    def value_only(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        num_loops: int | None = None,
    ) -> mx.array:
        """Fast trunk-only value head (skips CrossActionBlock + act_loops) for `V_open` baseline."""
        _, state_out, _, _ = self._encode_trunk(s_vec, h_vec, r_vec, h_valid, num_loops=num_loops)
        return self.core.ev_head(state_out).squeeze(-1)

    def __call__(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        a_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        a_valid: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        if not self.use_belief_head:
            lg, wp, ev = self.core(s_vec, h_vec, a_vec, r_vec, h_valid, a_valid, num_loops=num_loops)
            return lg, wp, ev, None
        m = self.core
        ctx, state_out, cond, ctx_valid = self._encode_trunk(s_vec, h_vec, r_vec, h_valid, num_loops=num_loops)
        if self.feat_ver == 3:
            logits = m._score_actions(a_vec, ctx, cond, ctx_valid, a_valid)
        else:
            use_fused = fused_msl_enabled(m.use_fused_msl)
            ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=ctx.dtype), mx.array(-1e4, dtype=ctx.dtype))
            a_bias = None if use_fused else mx.where(a_valid[:, None, None, :], mx.array(0.0, dtype=ctx.dtype), mx.array(-1e4, dtype=ctx.dtype))
            a_tok = m.act_enc1(nn.silu(m.act_enc0(a_vec)))
            if m.act_loops > 1:
                a0 = a_tok
                for ak in range(m.act_loops):
                    astep = m.act_step_emb[ak][None, None, :].astype(a_tok.dtype)
                    a_tok = a_tok + 0.25 * a0 + astep if ak > 0 else a_tok + astep
                    for cblk in m.cross_blocks:
                        a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)
            else:
                for cblk in m.cross_blocks:
                    a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)
            a_out = mx.fast.rms_norm(a_tok, m.act_norm_w, 1e-6)
            logits = m.score_head(a_out).squeeze(-1)
            logits = mx.where(a_valid, logits, mx.array(-1e4, dtype=logits.dtype))
        wp_logit = m.wp_head(state_out).squeeze(-1)
        ev_pred = m.ev_head(state_out).squeeze(-1)
        belief_logits = self._project_belief(state_out)
        return logits, wp_logit, ev_pred, belief_logits

    def save_actor_weights(self, path: str) -> None:
        """Saves pure actor-compatible weights (belief_head excluded)."""
        self.core.save_weights(path)

    def load_actor_weights(self, path: str) -> None:
        self.core.load_weights(path)
