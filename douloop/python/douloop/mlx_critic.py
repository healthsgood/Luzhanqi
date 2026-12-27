"""Training-only Privileged God Critic (PTIE / CTDE) & Turn-Based Counterfactual Baseline.

STRICT ISOLATION CONTRACT:
  - ``MlxGodCritic`` reads ``s_god`` (all 3 hands + bottom + exact Oracle stats) and is ONLY used
    during offline/self-play training.
  - It is NEVER imported into inference/export bundles or merged into Actor checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from douloop.mlx_model import MlxAdaLNBlock, MlxCrossActionBlock
from nano_ml.mlx_fused_kernels import fused_msl_enabled


@dataclass
class GodCriticConfig:
    god_static_dim: int = 112
    hist_dim: int = 24
    act_dim: int = 32
    rule_dim: int = 12
    max_hist: int = 64
    d_model: int = 48
    num_heads: int = 4
    ffn_mult: float = 2.5
    num_layers: int = 2
    num_cross_layers: int = 1
    actor_embed_dim: int = 32  # Optional projection dim for E2 hidden alignment.


class MlxGodCritic(nn.Module):
    """Action-value God Critic scoring ALL legal actions ``Q_god(s_full, a_i)`` in one pass.

    Returns ``(q_wp [B, M], q_ev [B, M], state_emb [B, actor_embed_dim])`` where:
      - ``q_wp``: predicted win-probability logit after playing action ``a_i``
      - ``q_ev``: predicted ``symlog(payoff)`` after playing action ``a_i``
      - ``state_emb``: projected full-info state embedding for optional E2 hidden alignment
    """

    def __init__(self, cfg: GodCriticConfig, use_fused_msl: bool | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_fused_msl = use_fused_msl
        d = cfg.d_model
        ffn_h = max(32, int(round(d * cfg.ffn_mult / 16) * 16))

        self.rule_enc0 = nn.Linear(cfg.rule_dim, d)
        self.rule_enc1 = nn.Linear(d, d)
        self.god_enc0 = nn.Linear(cfg.god_static_dim, d)
        self.god_enc1 = nn.Linear(d, d)
        self.hist_enc = nn.Linear(cfg.hist_dim, d)
        self.hist_pos = mx.random.normal((1, cfg.max_hist, d)) * 0.02
        self.act_enc0 = nn.Linear(cfg.act_dim, d)
        self.act_enc1 = nn.Linear(d, d)

        self.blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h, use_fused_msl=use_fused_msl) for _ in range(cfg.num_layers)]
        self.cross_blocks = [MlxCrossActionBlock(d, cfg.num_heads, ffn_h, use_fused_msl=use_fused_msl) for _ in range(cfg.num_cross_layers)]

        self.out_norm_w = mx.ones((d,))
        self.act_norm_w = mx.ones((d,))
        self.q_wp_head = nn.Linear(d, 1)
        self.q_ev_head = nn.Linear(d, 1)
        self.align_proj = nn.Linear(d, cfg.actor_embed_dim)

    def __call__(
        self,
        s_god: mx.array,
        h_vec: mx.array,
        a_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
        a_valid: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        bsz, h_len, _ = h_vec.shape
        cond = self.rule_enc1(nn.silu(self.rule_enc0(r_vec)))
        s_tok = self.god_enc1(nn.silu(self.god_enc0(s_god)))[:, None, :]
        h_tok = self.hist_enc(h_vec) + self.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
        x = mx.concatenate([s_tok, h_tok], axis=1)

        s_ok = mx.ones((bsz, 1), dtype=mx.bool_)
        ctx_valid = mx.concatenate([s_ok, h_valid], axis=1)
        use_fused = fused_msl_enabled(self.use_fused_msl)
        ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
        a_bias = None if use_fused else mx.where(a_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))

        for blk in self.blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)

        ctx = mx.fast.rms_norm(x, self.out_norm_w, 1e-6)
        state_emb = self.align_proj(ctx[:, 0, :])

        a_tok = self.act_enc1(nn.silu(self.act_enc0(a_vec)))
        for cblk in self.cross_blocks:
            a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)

        a_out = mx.fast.rms_norm(a_tok, self.act_norm_w, 1e-6)
        q_wp = self.q_wp_head(a_out).squeeze(-1)
        q_ev = self.q_ev_head(a_out).squeeze(-1)
        return q_wp, q_ev, state_emb


__all__ = ["GodCriticConfig", "MlxGodCritic", "MlxGodValueCritic", "compute_cf_advantage_np"]


class MlxGodValueCritic(nn.Module):
    """Unbiased state-value God Critic ``V_god(s_full, h, r) -> (v_wp [B], v_ev [B])``.

    Unlike action-value ``Q_god(s, a)``, ``V_god`` never extrapolates over untaken legal actions,
    eliminating OOD overestimation bias while still cutting variance using all 3 hands + bombs.
    Strictly training-only — NEVER exported or saved into Actor checkpoints.
    """

    def __init__(self, cfg: GodCriticConfig, use_fused_msl: bool | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_fused_msl = use_fused_msl
        d = cfg.d_model
        ffn_h = max(32, int(round(d * cfg.ffn_mult / 16) * 16))

        self.rule_enc0 = nn.Linear(cfg.rule_dim, d)
        self.rule_enc1 = nn.Linear(d, d)
        self.god_enc0 = nn.Linear(cfg.god_static_dim, d)
        self.god_enc1 = nn.Linear(d, d)
        self.hist_enc = nn.Linear(cfg.hist_dim, d)
        self.hist_pos = mx.random.normal((1, cfg.max_hist, d)) * 0.02
        self.blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h, use_fused_msl=use_fused_msl) for _ in range(cfg.num_layers)]
        self.out_norm_w = mx.ones((d,))
        self.v_wp_head = nn.Linear(d, 1)
        self.v_ev_head = nn.Linear(d, 1)

    def __call__(
        self,
        s_god: mx.array,
        h_vec: mx.array,
        r_vec: mx.array,
        h_valid: mx.array,
    ) -> tuple[mx.array, mx.array]:
        bsz, h_len, _ = h_vec.shape
        cond = self.rule_enc1(nn.silu(self.rule_enc0(r_vec)))
        s_tok = self.god_enc1(nn.silu(self.god_enc0(s_god)))[:, None, :]
        h_tok = self.hist_enc(h_vec) + self.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
        x = mx.concatenate([s_tok, h_tok], axis=1)

        s_ok = mx.ones((bsz, 1), dtype=mx.bool_)
        ctx_valid = mx.concatenate([s_ok, h_valid], axis=1)
        use_fused = fused_msl_enabled(self.use_fused_msl)
        ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))

        for blk in self.blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)

        state_out = mx.fast.rms_norm(x, self.out_norm_w, 1e-6)[:, 0, :]
        return self.v_wp_head(state_out).squeeze(-1), self.v_ev_head(state_out).squeeze(-1)


def compute_cf_advantage_np(
    q_all: "np.ndarray",
    pi_all: "np.ndarray",
    a_valid: "np.ndarray",
    a_taken: "np.ndarray",
    is_pass: "np.ndarray",
    top_k: int = 8,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Compute vectorized turn-based top-k counterfactual baseline & advantage in NumPy.

    Args:
      q_all:    ``(B, M)`` scalar action values ``Q_god(s, a)`` (e.g. ``0.6*wp + 0.4*ev``).
      pi_all:   ``(B, M)`` blind Actor probabilities over legal actions.
      a_valid:  ``(B, M)`` bool valid-action mask.
      a_taken:  ``(B,)`` int index of the action actually played.
      is_pass:  ``(B, M)`` bool flag marking the legal PASS anchor (if any).
      top_k:    number of highest-probability actions included in ``C_k`` (+ PASS anchor + taken action).

    Returns:
      ``(adv_taken [B], baseline [B])``
    """
    import numpy as np

    bsz, m_len = q_all.shape
    k = min(max(1, top_k), m_len)
    masked_pi = np.where(a_valid, pi_all, -1.0)
    top_idx = np.argpartition(-masked_pi, kth=k - 1, axis=1)[:, :k]

    cand_mask = np.zeros((bsz, m_len), dtype=bool)
    rows = np.arange(bsz)[:, None]
    cand_mask[rows, top_idx] = True
    cand_mask |= is_pass
    cand_mask[np.arange(bsz), a_taken] = True
    cand_mask &= a_valid

    w = np.where(cand_mask, np.maximum(pi_all, 0.0), 0.0).astype(np.float32)
    w_sum = w.sum(axis=1, keepdims=True)
    # Fallback to uniform over candidate set if probabilities collapsed to zero.
    cand_cnt = np.maximum(cand_mask.sum(axis=1, keepdims=True), 1).astype(np.float32)
    w = np.where(w_sum > 1e-8, w / np.maximum(w_sum, 1e-8), cand_mask.astype(np.float32) / cand_cnt)

    baseline = np.sum(w * q_all.astype(np.float32), axis=1)
    q_taken = q_all[np.arange(bsz), a_taken].astype(np.float32)
    adv = q_taken - baseline
    return adv, baseline
