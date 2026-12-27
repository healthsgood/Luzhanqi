"""Next-gen DouLoop RL-Zero model (v2 trunk + pre-wired M3 Max champion presets & optional belief head).

Strictly zero-cheating:
  - Actor inputs NEVER include any hidden opponent cards or privileged belief targets.
  - Optional `belief_head` is a TRAINING-ONLY auxiliary head predicting `[next/prev has_joker, has_2, has_bomb]`,
    forcing the shared trunk to learn Bayesian card reading purely from public history.
  - Optional `opp_style_dim` slot is pre-wired for Phase 3 cross-game opponent style conditioning (`z_opp`).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from douloop import _core
from douloop.mlx_model import MlxDouLoopNet
from douloop.model import DouLoopConfig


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
    # Pre-wired future switches (zero cost when 0 / False Day 1):
    opp_style_dim: int = 0
    use_belief_head: bool = False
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


def build_zero_config(preset: str, use_belief_head: bool = False, opp_style_dim: int = 0) -> ZeroConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}', expected one of {list(PRESETS)}")
    return ZeroConfig(**PRESETS[preset], use_belief_head=use_belief_head, opp_style_dim=opp_style_dim)


class DouLoopZeroNet(nn.Module):
    """Wraps `MlxDouLoopNet` with optional training-only belief head (keeps pure actor weight export clean)."""

    def __init__(self, zcfg: ZeroConfig, use_fused_msl: bool = True) -> None:
        super().__init__()
        self.zcfg = zcfg
        self.core = MlxDouLoopNet(zcfg.to_douloop_cfg(), use_fused_msl=use_fused_msl)
        self.use_belief_head = bool(zcfg.use_belief_head)
        if self.use_belief_head:
            self.belief_head = nn.Linear(zcfg.d_model, zcfg.belief_dim)

    def _encode_trunk(
        self,
        s_vec: mx.array,
        h_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        m = self.core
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
        from nano_ml.mlx_fused_kernels import fused_msl_enabled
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
        from nano_ml.mlx_fused_kernels import fused_msl_enabled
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
        belief_logits = self.belief_head(state_out)
        return logits, wp_logit, ev_pred, belief_logits

    def save_actor_weights(self, path: str) -> None:
        """Saves pure `MlxDouLoopNet`-compatible weights (belief_head excluded)."""
        self.core.save_weights(path)

    def load_actor_weights(self, path: str) -> None:
        self.core.load_weights(path)
