"""DouLoop Rule-Conditioned Dual-Stream Looped-Transformer (PyTorch).

Architecture (follows DESIGN.md v2 + junqi-zero empirical lessons):
  - 95%+ parameter budget inside trunk + Cross-Action Attention
  - `1 + core×K + 1` Looped-Transformer event encoder (Prelude -> Shared Core x K -> Postlude)
  - Cross-Action Attention over candidate legal actions (horizontal comparison + history lookup)
  - AdaLN-Zero rule conditioning (pre-wired for 3P/4P, no-shuffle, open cards, timing mode)
  - Dual heads: WP (win prob logit) + EV (symlog expected payoff)
  - Strictly zero-cheating: Actor takes only public + own hand + open-card masked inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


@dataclass
class DouLoopConfig:
    static_dim: int = 182
    hist_dim: int = 24
    act_dim: int = 32
    rule_dim: int = 12
    max_hist: int = 64
    d_model: int = 64
    num_heads: int = 4
    ffn_mult: float = 2.5
    num_prelude: int = 1
    num_loop_blocks: int = 2
    num_postlude: int = 1
    num_cross_layers: int = 1
    max_loops: int = 6
    default_loops: int = 3
    loop_inject_scale: float = 0.25
    # When True, feeds the 3-dim role one-hot (s_vec[:, 113:116]) into rule_enc -> AdaLN-Zero (+96 params)
    role_in_adaln: bool = False
    # v2 zero-bloat options (defaults preserve exact v1 checkpoint compatibility)
    cond_dim: int = 0          # 0 => d_model; e.g. 16 shrinks AdaLN projection budget by ~11K params
    semantic_tokens: bool = False  # True => split 182-dim s_vec into 5 semantic tokens
    act_loops: int = 1         # Shared-weight loop count inside CrossActionBlock


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class AdaLNBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Multi-Head Self-Attention + SwiGLU FFN with AdaLN-Zero."""

    def __init__(self, d_model: int, num_heads: int, ffn_hidden: int, cond_dim: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        cd = d_model if cond_dim is None else cond_dim
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = SwiGLU(d_model, ffn_hidden)
        self.ada = nn.Linear(cd, 4 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def _adaln(self, x: torch.Tensor, norm: RMSNorm, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = norm(x)
        return h * (1.0 + 0.25 * torch.tanh(g.unsqueeze(1))) + 0.25 * b.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # attn_mask: [B, 1, 1, T] bool (True = keep)
        b, t, d = x.shape
        g1, b1, g2, b2 = self.ada(cond).chunk(4, dim=-1)

        h = self._adaln(x, self.norm1, g1, b1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(y)

        h2 = self._adaln(x, self.norm2, g2, b2)
        x = x + self.ffn(h2)
        return x


class CrossActionBlock(nn.Module):
    """Candidate action block: cross-attend to state+history, then self-attend across legal moves."""

    def __init__(self, d_model: int, num_heads: int, ffn_hidden: int, cond_dim: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        cd = d_model if cond_dim is None else cond_dim
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.norm_sa = RMSNorm(d_model)
        self.norm_ff = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.sa_q_norm = RMSNorm(self.head_dim)
        self.sa_k_norm = RMSNorm(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sa_out = nn.Linear(d_model, d_model, bias=False)
        self.ffn = SwiGLU(d_model, ffn_hidden)
        self.ada = nn.Linear(cd, 6 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(
        self,
        a: torch.Tensor,
        ctx: torch.Tensor,
        cond: torch.Tensor,
        ctx_valid: torch.Tensor | None = None,
        a_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # a: [B, M, D], ctx: [B, T, D], ctx_valid: [B, T], a_valid: [B, M] bool (True = keep)
        bsz, m, d = a.shape
        t = ctx.size(1)
        g1, b1, gs, bs, g2, b2 = self.ada(cond).chunk(6, dim=-1)

        # 1. Cross-attention: actions read state + play history
        aq = self.norm_q(a) * (1.0 + 0.25 * torch.tanh(g1.unsqueeze(1))) + 0.25 * b1.unsqueeze(1)
        cv = self.norm_kv(ctx)
        q = self.q_norm(self.q_proj(aq).view(bsz, m, self.num_heads, self.head_dim)).transpose(1, 2)
        k, v = self.kv_proj(cv).chunk(2, dim=-1)
        k = self.k_norm(k.view(bsz, t, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, t, self.num_heads, self.head_dim).transpose(1, 2)

        mask = ctx_valid[:, None, None, :] if ctx_valid is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(bsz, m, d)
        a = a + self.out_proj(y)

        # 2. Horizontal self-attention across candidate legal actions (e.g. compare bomb vs pass vs chain)
        ah = self.norm_sa(a) * (1.0 + 0.25 * torch.tanh(gs.unsqueeze(1))) + 0.25 * bs.unsqueeze(1)
        sq, sk, sv = self.sa_qkv(ah).chunk(3, dim=-1)
        sq = self.sa_q_norm(sq.view(bsz, m, self.num_heads, self.head_dim)).transpose(1, 2)
        sk = self.sa_k_norm(sk.view(bsz, m, self.num_heads, self.head_dim)).transpose(1, 2)
        sv = sv.view(bsz, m, self.num_heads, self.head_dim).transpose(1, 2)
        smask = a_valid[:, None, None, :] if a_valid is not None else None
        sy = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=smask)
        sy = sy.transpose(1, 2).contiguous().view(bsz, m, d)
        a = a + self.sa_out(sy)

        # 3. SwiGLU FFN
        h2 = self.norm_ff(a) * (1.0 + 0.25 * torch.tanh(g2.unsqueeze(1))) + 0.25 * b2.unsqueeze(1)
        a = a + self.ffn(h2)
        return a


class DouLoopNet(nn.Module):
    def __init__(self, cfg: DouLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        cd = cfg.cond_dim if cfg.cond_dim > 0 else d
        self.semantic_tokens = bool(cfg.semantic_tokens)
        self.act_loops = max(1, int(cfg.act_loops))
        self.n_state_tok = 5 if self.semantic_tokens else 1
        ffn_h = int(round(d * cfg.ffn_mult / 16) * 16)
        ffn_h = max(32, ffn_h)

        cond_in_dim = cfg.rule_dim + (3 if cfg.role_in_adaln else 0)
        self.rule_enc = nn.Sequential(
            nn.Linear(cond_in_dim, cd),
            nn.SiLU(),
            nn.Linear(cd, cd),
        )
        if self.semantic_tokens:
            self.tok_own = nn.Linear(16, d)
            self.tok_pool = nn.Linear(30, d)
            self.tok_pub = nn.Linear(60, d)
            self.tok_shape = nn.Linear(60, d)
            self.tok_meta = nn.Linear(16, d)
            self.state_pos = nn.Parameter(torch.randn(1, 5, d) * 0.02)
        else:
            self.static_enc = nn.Sequential(
                nn.Linear(cfg.static_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        self.hist_enc = nn.Linear(cfg.hist_dim, d)
        self.hist_pos = nn.Parameter(torch.randn(1, cfg.max_hist, d) * 0.02)
        self.act_enc = nn.Sequential(
            nn.Linear(cfg.act_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.loop_step_emb = nn.Embedding(cfg.max_loops, d)
        nn.init.normal_(self.loop_step_emb.weight, std=0.02)
        if self.act_loops > 1:
            self.act_step_emb = nn.Parameter(torch.randn(self.act_loops, d) * 0.02)

        self.pre_blocks = nn.ModuleList(
            [AdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd) for _ in range(cfg.num_prelude)]
        )
        self.loop_blocks = nn.ModuleList(
            [AdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd) for _ in range(cfg.num_loop_blocks)]
        )
        self.post_blocks = nn.ModuleList(
            [AdaLNBlock(d, cfg.num_heads, ffn_h, cond_dim=cd) for _ in range(cfg.num_postlude)]
        )
        self.cross_blocks = nn.ModuleList(
            [CrossActionBlock(d, cfg.num_heads, ffn_h, cond_dim=cd) for _ in range(cfg.num_cross_layers)]
        )

        self.out_norm = RMSNorm(d)
        self.act_norm = RMSNorm(d)
        # Compact heads (< 2% of total params!)
        self.score_head = nn.Linear(d, 1)
        self.wp_head = nn.Linear(d, 1)
        self.ev_head = nn.Linear(d, 1)

    def forward(
        self,
        s_vec: torch.Tensor,
        h_vec: torch.Tensor,
        a_vec: torch.Tensor,
        r_vec: torch.Tensor,
        h_valid: torch.Tensor | None = None,
        a_valid: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (action_logits [B, M], wp_logit [B], ev_symlog [B])."""
        bsz, h_len, _ = h_vec.shape
        cond_in = torch.cat([r_vec, s_vec[:, 113:116]], dim=-1) if self.cfg.role_in_adaln else r_vec
        cond = self.rule_enc(cond_in)

        if self.semantic_tokens:
            t_own = self.tok_own(torch.cat([s_vec[:, 0:15], s_vec[:, 181:182]], dim=-1))
            t_pool = self.tok_pool(torch.cat([s_vec[:, 15:30], s_vec[:, 90:105]], dim=-1))
            t_pub = self.tok_pub(s_vec[:, 30:90])
            t_shape = self.tok_shape(s_vec[:, 121:181])
            t_meta = self.tok_meta(s_vec[:, 105:121])
            s_tok = torch.stack([t_own, t_pool, t_pub, t_shape, t_meta], dim=1) + self.state_pos
        else:
            s_tok = self.static_enc(s_vec).unsqueeze(1)  # [B, 1, D]
        pos_slice = self.hist_pos[:, -h_len:, :]
        h_tok = self.hist_enc(h_vec) + pos_slice
        x = torch.cat([s_tok, h_tok], dim=1)  # [B, S + H, D]

        if h_valid is not None:
            s_ok = torch.ones((bsz, self.n_state_tok), dtype=torch.bool, device=x.device)
            ctx_valid = torch.cat([s_ok, h_valid], dim=1)
        else:
            ctx_valid = None
        attn_mask = ctx_valid[:, None, None, :] if ctx_valid is not None else None

        for blk in self.pre_blocks:
            x = blk(x, cond, attn_mask)

        x0 = x
        loops = self.cfg.default_loops if num_loops is None else int(num_loops)
        for k in range(loops):
            step = self.loop_step_emb.weight[min(k, self.cfg.max_loops - 1)].view(1, 1, -1)
            x = x + self.cfg.loop_inject_scale * x0 + step
            for blk in self.loop_blocks:
                x = blk(x, cond, attn_mask)

        for blk in self.post_blocks:
            x = blk(x, cond, attn_mask)

        ctx = self.out_norm(x)
        state_out = ctx[:, : self.n_state_tok, :].mean(dim=1) if self.semantic_tokens else ctx[:, 0, :]

        a_tok = self.act_enc(a_vec)  # [B, M, D]
        if self.act_loops > 1:
            a0 = a_tok
            for ak in range(self.act_loops):
                astep = self.act_step_emb[ak].view(1, 1, -1)
                a_tok = a_tok + 0.25 * a0 + astep if ak > 0 else a_tok + astep
                for cblk in self.cross_blocks:
                    a_tok = cblk(a_tok, ctx, cond, ctx_valid, a_valid)
        else:
            for cblk in self.cross_blocks:
                a_tok = cblk(a_tok, ctx, cond, ctx_valid, a_valid)

        a_out = self.act_norm(a_tok)
        logits = self.score_head(a_out).squeeze(-1)
        if a_valid is not None:
            logits = logits.masked_fill(~a_valid, -1e9)

        wp_logit = self.wp_head(state_out).squeeze(-1)
        ev_pred = self.ev_head(state_out).squeeze(-1)
        return logits, wp_logit, ev_pred


def count_params(model: nn.Module) -> tuple[int, int]:
    """Returns (total_params, head_params)."""
    total = sum(p.numel() for p in model.parameters())
    head = 0
    for name in ("score_head", "wp_head", "ev_head"):
        mod = getattr(model, name, None)
        if mod is not None:
            head += sum(p.numel() for p in mod.parameters())
    return total, head


def load_mlx_npz_into_torch(model: DouLoopNet, npz_path: str) -> None:
    """Loads weights saved by MlxDouLoopNet.save_weights() into a matching PyTorch DouLoopNet."""
    import numpy as np

    w = dict(np.load(npz_path))
    sd = model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}

    def _copy(tkey: str, mkey: str) -> None:
        if mkey not in w:
            raise KeyError(f"Missing MLX weight key '{mkey}' for PyTorch key '{tkey}'")
        arr = w[mkey]
        if tuple(arr.shape) != tuple(sd[tkey].shape):
            raise ValueError(f"Shape mismatch for {tkey} <- {mkey}: {arr.shape} vs {tuple(sd[tkey].shape)}")
        new_sd[tkey] = torch.from_numpy(np.asarray(arr, dtype=np.float32))

    # Top-level MLPs / embeddings / norms / heads
    for idx, i in ((0, 0), (1, 2)):
        _copy(f"rule_enc.{i}.weight", f"rule_enc{idx}.weight")
        _copy(f"rule_enc.{i}.bias", f"rule_enc{idx}.bias")
        _copy(f"act_enc.{i}.weight", f"act_enc{idx}.weight")
        _copy(f"act_enc.{i}.bias", f"act_enc{idx}.bias")
    if model.semantic_tokens:
        for name in ("tok_own", "tok_pool", "tok_pub", "tok_shape", "tok_meta"):
            _copy(f"{name}.weight", f"{name}.weight")
            _copy(f"{name}.bias", f"{name}.bias")
        _copy("state_pos", "state_pos")
    else:
        for idx, i in ((0, 0), (1, 2)):
            _copy(f"static_enc.{i}.weight", f"static_enc{idx}.weight")
            _copy(f"static_enc.{i}.bias", f"static_enc{idx}.bias")

    _copy("hist_enc.weight", "hist_enc.weight")
    _copy("hist_enc.bias", "hist_enc.bias")
    _copy("hist_pos", "hist_pos")
    _copy("loop_step_emb.weight", "loop_step_emb")
    if model.act_loops > 1:
        _copy("act_step_emb", "act_step_emb")
    _copy("out_norm.weight", "out_norm_w")
    _copy("act_norm.weight", "act_norm_w")
    for h in ("score_head", "wp_head", "ev_head"):
        _copy(f"{h}.weight", f"{h}.weight")
        _copy(f"{h}.bias", f"{h}.bias")

    for prefix in ("pre_blocks", "loop_blocks", "post_blocks"):
        for bi in range(len(getattr(model, prefix))):
            tp, mp = f"{prefix}.{bi}", f"{prefix}.{bi}"
            _copy(f"{tp}.norm1.weight", f"{mp}.norm1_w")
            _copy(f"{tp}.norm2.weight", f"{mp}.norm2_w")
            _copy(f"{tp}.q_norm.weight", f"{mp}.q_norm_w")
            _copy(f"{tp}.k_norm.weight", f"{mp}.k_norm_w")
            _copy(f"{tp}.qkv.weight", f"{mp}.qkv.weight")
            _copy(f"{tp}.proj.weight", f"{mp}.proj.weight")
            for sw in ("w_gate", "w_up", "w_down"):
                _copy(f"{tp}.ffn.{sw}.weight", f"{mp}.ffn.{sw}.weight")
            _copy(f"{tp}.ada.weight", f"{mp}.ada.weight")
            _copy(f"{tp}.ada.bias", f"{mp}.ada.bias")

    for bi in range(len(model.cross_blocks)):
        tp, mp = f"cross_blocks.{bi}", f"cross_blocks.{bi}"
        _copy(f"{tp}.norm_q.weight", f"{mp}.nq_w")
        _copy(f"{tp}.norm_kv.weight", f"{mp}.nkv_w")
        _copy(f"{tp}.norm_sa.weight", f"{mp}.nsa_w")
        _copy(f"{tp}.norm_ff.weight", f"{mp}.nff_w")
        _copy(f"{tp}.q_norm.weight", f"{mp}.q_norm_w")
        _copy(f"{tp}.k_norm.weight", f"{mp}.k_norm_w")
        _copy(f"{tp}.sa_q_norm.weight", f"{mp}.sa_q_norm_w")
        _copy(f"{tp}.sa_k_norm.weight", f"{mp}.sa_k_norm_w")
        for lin in ("q_proj", "kv_proj", "out_proj", "sa_qkv", "sa_out"):
            _copy(f"{tp}.{lin}.weight", f"{mp}.{lin}.weight")
        for sw in ("w_gate", "w_up", "w_down"):
            _copy(f"{tp}.ffn.{sw}.weight", f"{mp}.ffn.{sw}.weight")
        _copy(f"{tp}.ada.weight", f"{mp}.ada.weight")
        _copy(f"{tp}.ada.bias", f"{mp}.ada.bias")

    model.load_state_dict(new_sd, strict=True)
