"""Apple Silicon native MLX implementation of DouLoopNet (with BF16 + @mx.compile + fast SDPA).

Saves & loads standard PyTorch-compatible `.pt` dicts so evaluation/export stays unified.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from douloop.model import DouLoopConfig


def symlog_mx(x: mx.array) -> mx.array:
    return mx.sign(x) * mx.log1p(mx.abs(x))


class MlxSwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class MlxAdaLNBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1_w = mx.ones((d_model,))
        self.norm2_w = mx.ones((d_model,))
        self.q_norm_w = mx.ones((self.head_dim,))
        self.k_norm_w = mx.ones((self.head_dim,))
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = MlxSwiGLU(d_model, ffn_hidden)
        self.ada = nn.Linear(d_model, 4 * d_model)
        self.ada.weight = mx.zeros_like(self.ada.weight)
        self.ada.bias = mx.zeros_like(self.ada.bias)

    def __call__(self, x: mx.array, cond: mx.array, attn_bias: mx.array | None = None) -> mx.array:
        b, t, d = x.shape
        g1, b1, g2, b2 = mx.split(self.ada(cond), 4, axis=-1)

        h = mx.fast.rms_norm(x, self.norm1_w, 1e-6) * (1.0 + 0.25 * mx.tanh(g1[:, None, :])) + 0.25 * b1[:, None, :]
        q, k, v = mx.split(self.qkv(h), 3, axis=-1)
        q = mx.fast.rms_norm(q.reshape(b, t, self.num_heads, self.head_dim), self.q_norm_w, 1e-6).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k.reshape(b, t, self.num_heads, self.head_dim), self.k_norm_w, 1e-6).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_bias)
        y = y.transpose(0, 2, 1, 3).reshape(b, t, d)
        x = x + self.proj(y)

        h2 = mx.fast.rms_norm(x, self.norm2_w, 1e-6) * (1.0 + 0.25 * mx.tanh(g2[:, None, :])) + 0.25 * b2[:, None, :]
        return x + self.ffn(h2)


class MlxCrossActionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.nq_w = mx.ones((d_model,))
        self.nkv_w = mx.ones((d_model,))
        self.nsa_w = mx.ones((d_model,))
        self.nff_w = mx.ones((d_model,))
        self.q_norm_w = mx.ones((self.head_dim,))
        self.k_norm_w = mx.ones((self.head_dim,))
        self.sa_q_norm_w = mx.ones((self.head_dim,))
        self.sa_k_norm_w = mx.ones((self.head_dim,))
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sa_out = nn.Linear(d_model, d_model, bias=False)
        self.ffn = MlxSwiGLU(d_model, ffn_hidden)
        self.ada = nn.Linear(d_model, 6 * d_model)
        self.ada.weight = mx.zeros_like(self.ada.weight)
        self.ada.bias = mx.zeros_like(self.ada.bias)

    def __call__(
        self,
        a: mx.array,
        ctx: mx.array,
        cond: mx.array,
        ctx_bias: mx.array | None = None,
        a_bias: mx.array | None = None,
    ) -> mx.array:
        bsz, m, d = a.shape
        t = ctx.shape[1]
        g1, b1, gs, bs, g2, b2 = mx.split(self.ada(cond), 6, axis=-1)

        aq = mx.fast.rms_norm(a, self.nq_w, 1e-6) * (1.0 + 0.25 * mx.tanh(g1[:, None, :])) + 0.25 * b1[:, None, :]
        cv = mx.fast.rms_norm(ctx, self.nkv_w, 1e-6)
        q = mx.fast.rms_norm(self.q_proj(aq).reshape(bsz, m, self.num_heads, self.head_dim), self.q_norm_w, 1e-6).transpose(0, 2, 1, 3)
        k, v = mx.split(self.kv_proj(cv), 2, axis=-1)
        k = mx.fast.rms_norm(k.reshape(bsz, t, self.num_heads, self.head_dim), self.k_norm_w, 1e-6).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=ctx_bias)
        a = a + self.out_proj(y.transpose(0, 2, 1, 3).reshape(bsz, m, d))

        ah = mx.fast.rms_norm(a, self.nsa_w, 1e-6) * (1.0 + 0.25 * mx.tanh(gs[:, None, :])) + 0.25 * bs[:, None, :]
        sq, sk, sv = mx.split(self.sa_qkv(ah), 3, axis=-1)
        sq = mx.fast.rms_norm(sq.reshape(bsz, m, self.num_heads, self.head_dim), self.sa_q_norm_w, 1e-6).transpose(0, 2, 1, 3)
        sk = mx.fast.rms_norm(sk.reshape(bsz, m, self.num_heads, self.head_dim), self.sa_k_norm_w, 1e-6).transpose(0, 2, 1, 3)
        sv = sv.reshape(bsz, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        sy = mx.fast.scaled_dot_product_attention(sq, sk, sv, scale=self.scale, mask=a_bias)
        a = a + self.sa_out(sy.transpose(0, 2, 1, 3).reshape(bsz, m, d))

        h2 = mx.fast.rms_norm(a, self.nff_w, 1e-6) * (1.0 + 0.25 * mx.tanh(g2[:, None, :])) + 0.25 * b2[:, None, :]
        return a + self.ffn(h2)


class MlxDouLoopNet(nn.Module):
    def __init__(self, cfg: DouLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        ffn_h = max(32, int(round(d * cfg.ffn_mult / 16) * 16))
        self.rule_enc0 = nn.Linear(cfg.rule_dim, d)
        self.rule_enc1 = nn.Linear(d, d)
        self.static_enc0 = nn.Linear(cfg.static_dim, d)
        self.static_enc1 = nn.Linear(d, d)
        self.hist_enc = nn.Linear(cfg.hist_dim, d)
        self.hist_pos = mx.random.normal((1, cfg.max_hist, d)) * 0.02
        self.act_enc0 = nn.Linear(cfg.act_dim, d)
        self.act_enc1 = nn.Linear(d, d)
        self.loop_step_emb = mx.random.normal((cfg.max_loops, d)) * 0.02

        self.pre_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h) for _ in range(cfg.num_prelude)]
        self.loop_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h) for _ in range(cfg.num_loop_blocks)]
        self.post_blocks = [MlxAdaLNBlock(d, cfg.num_heads, ffn_h) for _ in range(cfg.num_postlude)]
        self.cross_blocks = [MlxCrossActionBlock(d, cfg.num_heads, ffn_h) for _ in range(cfg.num_cross_layers)]

        self.out_norm_w = mx.ones((d,))
        self.act_norm_w = mx.ones((d,))
        self.score_head = nn.Linear(d, 1)
        self.wp_head = nn.Linear(d, 1)
        self.ev_head = nn.Linear(d, 1)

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
        bsz, h_len, _ = h_vec.shape
        cond = self.rule_enc1(nn.silu(self.rule_enc0(r_vec)))
        s_tok = self.static_enc1(nn.silu(self.static_enc0(s_vec)))[:, None, :]
        h_tok = self.hist_enc(h_vec) + self.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
        x = mx.concatenate([s_tok, h_tok], axis=1)

        s_ok = mx.ones((bsz, 1), dtype=mx.bool_)
        ctx_valid = mx.concatenate([s_ok, h_valid], axis=1)
        ctx_bias = mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
        a_bias = mx.where(a_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))

        for blk in self.pre_blocks:
            x = blk(x, cond, ctx_bias)

        x0 = x
        loops = self.cfg.default_loops if num_loops is None else int(num_loops)
        for k in range(loops):
            step = self.loop_step_emb[min(k, self.cfg.max_loops - 1)][None, None, :].astype(x.dtype)
            x = x + self.cfg.loop_inject_scale * x0 + step
            for blk in self.loop_blocks:
                x = blk(x, cond, ctx_bias)

        for blk in self.post_blocks:
            x = blk(x, cond, ctx_bias)

        ctx = mx.fast.rms_norm(x, self.out_norm_w, 1e-6)
        state_out = ctx[:, 0, :]

        a_tok = self.act_enc1(nn.silu(self.act_enc0(a_vec)))
        for cblk in self.cross_blocks:
            a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias)

        a_out = mx.fast.rms_norm(a_tok, self.act_norm_w, 1e-6)
        logits = self.score_head(a_out).squeeze(-1)
        logits = mx.where(a_valid, logits, mx.array(-1e4, dtype=logits.dtype))
        wp_logit = self.wp_head(state_out).squeeze(-1)
        ev_pred = self.ev_head(state_out).squeeze(-1)
        return logits, wp_logit, ev_pred
