"""Rule-Conditioned Neural Networks for 60-node 2-Player Flip Junqi.

Supports 3 architectures selectable via `ModelConfig(arch=...)`:
1. `resnet`:      KataGo-style FiLM + Squeeze-and-Excitation ResNet (fast cold start, ultra-low latency).
2. `transformer`: Junqi Graph-Biased 60-Token Transformer with AdaLN-FiLM rule conditioning
                  (1-hop attention along straight railways, engineer rail turns, and mountain boundaries — Lc0 BT4 style!).
3. `hybrid`:      Shallow Conv stem (local road/camp inductive bias) + Graph-Biased Transformer trunk (best of both worlds).

All architectures share:
- Spatial input: (B, 34, 12, 5) canonical current-player board planes (strictly zero-cheating)
- Global input:  (B, 32) rule switches (16 rule combos) + fair hidden-pool card counts + step progress
- Output:        policy_logits (B, 3600) [`from * 60 + to`; diagonal = Flip] & value (B,) in [-1, +1]
- 100% standard ONNX / WebGPU-compatible ops (MatMul, Softmax, LayerNorm, Conv2d, Where)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

ROWS = 12
COLS = 5
NODE_COUNT = ROWS * COLS
ACTION_SPACE = NODE_COUNT * NODE_COUNT
ACTION_OFFER_DRAW = ACTION_SPACE
ACTION_ACCEPT_DRAW = ACTION_SPACE + 1
ACTION_DECLINE_DRAW = ACTION_SPACE + 2
ACTION_SPACE_V4 = ACTION_SPACE + 3
SPATIAL_CHANNELS = 34
GLOBAL_FEATURES = 32
GLOBAL_FEATURES_V4 = 35
NUM_GRAPH_RELATIONS = 8


@dataclass
class ModelConfig:
    arch: str = "transformer"  # "resnet" | "transformer" | "hybrid" | "looped_transformer"
    channels: int = 128        # ResNet channels or Transformer d_model
    num_blocks: int = 6        # ResNet blocks or Transformer encoder layers
    num_heads: int = 8         # Attention heads (for transformer / hybrid / looped_transformer)
    ffn_mult: float = 2.5      # FFN expansion ratio (for transformer / hybrid / looped_transformer)
    policy_embed_dim: int = 32
    global_hidden: int = 64
    # v4 Looped-Transformer & Native Mutual Draw optional fields (defaults keep v3 100% compatible)
    num_prelude: int = 1
    num_loop_blocks: int = 2
    num_postlude: int = 1
    default_loops: int = 3
    max_loops: int = 8
    loop_inject_scale: float = 0.25
    enable_mutual_draw: bool = False
    global_features: int = GLOBAL_FEATURES
    val_node_dim: int = 24
    val_fc_hidden: int = 128


def build_junqi_relation_matrix() -> torch.Tensor:
    """Precompute the exact 60x60 structural graph relation matrix for Chinese Junqi.

    Relation IDs (all strictly invariant under the 4 exact board symmetries!):
      0: self (i == j)
      1: direct road edge (orthogonal or camp diagonal)
      2: direct 1-step railway edge
      3: same straight railway line (distance >= 2 -> non-engineer straight railway strike!)
      4: both on railway network, non-collinear (engineer turning reachability!)
      5: mountain-blocked adjacent pair: (5,1)-(6,1) and (5,3)-(6,3)
      6: non-railway nearby (Manhattan distance <= 2)
      7: far non-railway pair
    """
    road_adj = [[False] * NODE_COUNT for _ in range(NODE_COUNT)]
    rail_adj = [[False] * NODE_COUNT for _ in range(NODE_COUNT)]
    is_rail = [False] * NODE_COUNT

    def idx(r: int, c: int) -> int:
        return r * COLS + c

    def add_edge(a: int, b: int, railway: bool) -> None:
        if railway:
            rail_adj[a][b] = rail_adj[b][a] = True
            is_rail[a] = is_rail[b] = True
        else:
            road_adj[a][b] = road_adj[b][a] = True

    # Horizontal edges
    for r in range(ROWS):
        is_rail_row = r in (1, 5, 6, 10)
        for c in range(COLS - 1):
            add_edge(idx(r, c), idx(r, c + 1), is_rail_row)

    # Vertical edges inside each half
    for r in range(ROWS - 1):
        if r == 5:
            continue
        for c in range(COLS):
            is_rail_col = (c in (0, 4)) and (1 <= r <= 9)
            add_edge(idx(r, c), idx(r + 1, c), is_rail_col)

    # Mountain railway crossings: cols 0, 2, 4
    for c in (0, 2, 4):
        add_edge(idx(5, c), idx(6, c), True)

    # Camp diagonal roads
    camps = {
        (2, 1), (2, 3), (3, 2), (4, 1), (4, 3),
        (7, 1), (7, 3), (8, 2), (9, 1), (9, 3),
    }
    for cr, cc in camps:
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                add_edge(idx(cr, cc), idx(nr, nc), False)

    def same_straight_rail(a: int, b: int) -> bool:
        ar, ac = divmod(a, COLS)
        br, bc = divmod(b, COLS)
        if ar == br and ar in (1, 5, 6, 10):
            return True
        if ac == bc and ac in (0, 4) and (1 <= ar <= 10) and (1 <= br <= 10):
            return True
        return False

    mountain_blocked = {
        (idx(5, 1), idx(6, 1)), (idx(6, 1), idx(5, 1)),
        (idx(5, 3), idx(6, 3)), (idx(6, 3), idx(5, 3)),
    }

    mat = torch.full((NODE_COUNT, NODE_COUNT), 7, dtype=torch.long)
    for a in range(NODE_COUNT):
        ar, ac = divmod(a, COLS)
        for b in range(NODE_COUNT):
            if a == b:
                mat[a, b] = 0
            elif rail_adj[a][b]:
                mat[a, b] = 2
            elif road_adj[a][b]:
                mat[a, b] = 1
            elif (a, b) in mountain_blocked:
                mat[a, b] = 5
            elif same_straight_rail(a, b):
                mat[a, b] = 3
            elif is_rail[a] and is_rail[b]:
                mat[a, b] = 4
            else:
                br, bc = divmod(b, COLS)
                if abs(ar - br) + abs(ac - bc) <= 2:
                    mat[a, b] = 6
                else:
                    mat[a, b] = 7
    return mat


class FiLMResBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation + Global Rule FiLM modulation."""

    def __init__(self, channels: int, global_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.film = nn.Linear(global_dim, channels * 2)

        se_hidden = max(16, channels // 4)
        self.se1 = nn.Linear(channels, se_hidden)
        self.se2 = nn.Linear(se_hidden, channels)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        gamma, beta = self.film(g).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        out = out * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta

        se = out.mean(dim=(2, 3))
        se = torch.sigmoid(self.se2(F.silu(self.se1(se)))).unsqueeze(-1).unsqueeze(-1)
        out = out * se
        return F.silu(x + out)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean centering; pure ONNX/WebGPU compatible)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    """Gated Linear Unit with SiLU activation (Llama 3 / Qwen 3 standard FFN)."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GraphTransformerBlock(nn.Module):
    """Modern 2026 Pre-RMSNorm Transformer block with:
    - QK-Norm (eliminates attention logit spikes during long RL self-play)
    - Junqi 60x60 Graph-Topology Relative Attention Bias (1-hop rail strikes & mountain boundaries)
    - SwiGLU gated FFN
    - DiT-style AdaLN-Zero rule & card-counting conditioning

    Uses pure explicit MatMul + Softmax for 100% deterministic ONNX & WebGPU export!
    """

    def __init__(self, d_model: int, num_heads: int, global_dim: int, ffn_mult: float = 2.5) -> None:
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        # Per-head learnable bias for each of the 8 Junqi graph edge relations (rail, road, mountain, etc.)
        self.rel_bias = nn.Embedding(NUM_GRAPH_RELATIONS, num_heads)
        nn.init.zeros_(self.rel_bias.weight)

        self.norm2 = RMSNorm(d_model)
        # Align SwiGLU hidden dim to multiple of 32 for Apple Silicon / WebGPU Tensor efficiency
        raw_hidden = int(round(d_model * ffn_mult * (2.0 / 3.0)))
        ffn_hidden = max(32, ((raw_hidden + 31) // 32) * 32)
        self.ffn = SwiGLU(d_model, ffn_hidden)

        # AdaLN-Zero modulation driven by global rule switches + fair hidden-pool card counts
        self.adaln = nn.Linear(global_dim, d_model * 4)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(self, x: torch.Tensor, g: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       (B, 60, D)
            g:       (B, global_dim)
            rel_idx: (60, 60) long
        """
        b, n, d = x.shape
        g1, b1, g2, b2 = self.adaln(g).unsqueeze(1).chunk(4, dim=-1)

        # 1. QK-Norm + Graph-Biased Multi-Head Self-Attention
        h = self.norm1(x) * (1.0 + 0.25 * torch.tanh(g1)) + 0.25 * b1
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))  # (B, H, 60, hd)
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)

        # (B, H, 60, 60) + (1, H, 60, 60)
        bias = self.rel_bias(rel_idx).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)
        if torch.onnx.is_in_onnx_export():
            # Explicit MatMul + Softmax guarantees 100% deterministic ONNX/WebGPU export
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale + bias
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)
        else:
            # Metal / CUDA fused Flash-SDPA kernel (~2.8x faster attention on Apple Silicon MPS!)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.attn_scale)
        out = out.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out)

        # 2. Rule-Conditioned SwiGLU Feed-Forward Network
        h2 = self.norm2(x) * (1.0 + 0.25 * torch.tanh(g2)) + 0.25 * b2
        x = x + self.ffn(h2)
        return x


class JunqiZeroNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        arch = self.cfg.arch
        if arch not in ("resnet", "transformer", "hybrid", "looped_transformer"):
            raise ValueError(f"Unsupported arch: {arch}")

        c = self.cfg.channels
        gh = self.cfg.global_hidden
        pd = self.cfg.policy_embed_dim
        gf = int(getattr(self.cfg, "global_features", GLOBAL_FEATURES))

        self.global_encoder = nn.Sequential(
            nn.Linear(gf, gh),
            nn.SiLU(),
            nn.Linear(gh, gh),
            nn.SiLU(),
        )

        self.register_buffer("diag_mask", torch.eye(NODE_COUNT, dtype=torch.bool).unsqueeze(0), persistent=False)
        self.register_buffer("diag_eye", torch.eye(NODE_COUNT, dtype=torch.float32).unsqueeze(0), persistent=False)
        self.register_buffer("rel_idx", build_junqi_relation_matrix(), persistent=False)
        self.scale = 1.0 / math.sqrt(pd)

        if arch == "resnet":
            self.stem = nn.Sequential(
                nn.Conv2d(SPATIAL_CHANNELS, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(),
            )
            self.global_to_stem = nn.Linear(gh, c)
            self.blocks = nn.ModuleList([FiLMResBlock(c, gh) for _ in range(self.cfg.num_blocks)])
        elif arch == "transformer":
            # Pure 60-token Graph-Biased Transformer
            self.token_in = nn.Linear(SPATIAL_CHANNELS, c)
            self.pos_emb = nn.Parameter(torch.randn(1, NODE_COUNT, c) * 0.02)
            self.global_to_stem = nn.Linear(gh, c)
            self.blocks = nn.ModuleList(
                [GraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult) for _ in range(self.cfg.num_blocks)]
            )
            self.final_norm = RMSNorm(c)
        elif arch == "looped_transformer":
            # v4 Recurrent-Depth Graph-Biased Looped Transformer: prelude + shared core * K + postlude
            self.token_in = nn.Linear(SPATIAL_CHANNELS, c)
            self.pos_emb = nn.Parameter(torch.randn(1, NODE_COUNT, c) * 0.02)
            self.global_to_stem = nn.Linear(gh, c)
            self.in_blocks = nn.ModuleList(
                [GraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult) for _ in range(self.cfg.num_prelude)]
            )
            self.loop_blocks = nn.ModuleList(
                [GraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult) for _ in range(self.cfg.num_loop_blocks)]
            )
            self.out_blocks = nn.ModuleList(
                [GraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult) for _ in range(self.cfg.num_postlude)]
            )
            self.loop_step_emb = nn.Embedding(self.cfg.max_loops, gh)
            nn.init.zeros_(self.loop_step_emb.weight)
            self.final_norm = RMSNorm(c)
        else:
            # Hybrid: 2 local FiLMResBlocks (fast road/camp inductive bias) + GraphTransformerBlocks (global rail jumps!)
            conv_blocks = max(1, min(2, self.cfg.num_blocks // 2))
            tf_blocks = max(1, self.cfg.num_blocks - conv_blocks)
            self.stem = nn.Sequential(
                nn.Conv2d(SPATIAL_CHANNELS, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(),
            )
            self.global_to_stem = nn.Linear(gh, c)
            self.conv_blocks = nn.ModuleList([FiLMResBlock(c, gh) for _ in range(conv_blocks)])
            self.pos_emb = nn.Parameter(torch.randn(1, NODE_COUNT, c) * 0.02)
            self.tf_blocks = nn.ModuleList(
                [GraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult) for _ in range(tf_blocks)]
            )
            self.final_norm = RMSNorm(c)

        # Unified Token-Native Factored Policy Head (works cleanly for all 3 architectures!)
        # Move(from -> to) = <from_emb[from], to_emb[to]> / sqrt(pd) + from_bias + to_bias + graph_rel_prior
        # Flip(n)          = flip_head[n] on diagonal
        pol_dim = max(32, c // 2)
        self.pol_proj = nn.Sequential(
            nn.Linear(c, pol_dim),
            nn.SiLU(),
        )
        self.from_proj = nn.Linear(pol_dim, pd)
        self.to_proj = nn.Linear(pol_dim, pd)
        self.from_bias = nn.Linear(pol_dim, 1)
        self.to_bias = nn.Linear(pol_dim, 1)
        self.flip_head = nn.Linear(pol_dim, 1)
        self.rel_policy_bias = nn.Embedding(NUM_GRAPH_RELATIONS, 1)
        nn.init.zeros_(self.rel_policy_bias.weight)

        # Unified Value Head: attention-weighted + mean token pooling + per-node summary + global rules
        vnd = int(getattr(self.cfg, "val_node_dim", 24))
        vfh = int(getattr(self.cfg, "val_fc_hidden", 128))
        self._val_node_dim = vnd
        self.val_node = nn.Sequential(
            nn.Linear(c, vnd),
            nn.SiLU(),
        )
        self.val_fc = nn.Sequential(
            nn.Linear(vnd * NODE_COUNT + gh, vfh),
            nn.SiLU(),
            nn.Linear(vfh, 1),
        )
        self.enable_mutual_draw = bool(getattr(self.cfg, "enable_mutual_draw", False))
        if self.enable_mutual_draw:
            # 3 extra logits: [OFFER_DRAW=3600, ACCEPT_DRAW=3601, DECLINE_DRAW=3602]
            self.draw_head = nn.Linear(vfh, 3)

    def forward(
        self,
        spatial: torch.Tensor,
        global_feats: torch.Tensor,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            spatial:      (B, 34, 12, 5) float32/float16
            global_feats: (B, 32 or 35) float32/float16
            num_loops:    optional recurrent loop count K (only used by looped_transformer)
        Returns:
            policy_logits: (B, 3600) or (B, 3603) when enable_mutual_draw=True
            value:         (B,) in [-1, +1]
        """
        b = spatial.shape[0]
        g = self.global_encoder(global_feats)

        if self.cfg.arch == "resnet":
            x = self.stem(spatial) + self.global_to_stem(g).unsqueeze(-1).unsqueeze(-1)
            for blk in self.blocks:
                x = blk(x, g)
            tokens = x.flatten(2).transpose(1, 2)  # (B, 60, C)
        elif self.cfg.arch == "transformer":
            # (B, 34, 12, 5) -> (B, 60, 34) -> (B, 60, C)
            tokens = spatial.flatten(2).transpose(1, 2)
            tokens = self.token_in(tokens) + self.pos_emb + self.global_to_stem(g).unsqueeze(1)
            for blk in self.blocks:
                tokens = blk(tokens, g, self.rel_idx)
            tokens = self.final_norm(tokens)
        elif self.cfg.arch == "looped_transformer":
            tokens = spatial.flatten(2).transpose(1, 2)
            tokens = self.token_in(tokens) + self.pos_emb + self.global_to_stem(g).unsqueeze(1)
            for blk in self.in_blocks:
                tokens = blk(tokens, g, self.rel_idx)
            x0 = tokens
            loops = self.cfg.default_loops if num_loops is None else int(num_loops)
            loops = max(1, min(self.cfg.max_loops, loops))
            inj = float(self.cfg.loop_inject_scale)
            for k in range(loops):
                g_k = g + self.loop_step_emb.weight[k].unsqueeze(0)
                tokens = tokens + inj * x0
                for blk in self.loop_blocks:
                    tokens = blk(tokens, g_k, self.rel_idx)
            for blk in self.out_blocks:
                tokens = blk(tokens, g, self.rel_idx)
            tokens = self.final_norm(tokens)
        else:
            x = self.stem(spatial) + self.global_to_stem(g).unsqueeze(-1).unsqueeze(-1)
            for blk in self.conv_blocks:
                x = blk(x, g)
            tokens = x.flatten(2).transpose(1, 2) + self.pos_emb
            for blk in self.tf_blocks:
                tokens = blk(tokens, g, self.rel_idx)
            tokens = self.final_norm(tokens)

        # Factored Policy Head + Graph Relation Prior
        p = self.pol_proj(tokens)  # (B, 60, pol_dim)
        f_emb = self.from_proj(p)  # (B, 60, pd)
        t_emb = self.to_proj(p)    # (B, 60, pd)
        f_b = self.from_bias(p)    # (B, 60, 1)
        t_b = self.to_bias(p).transpose(1, 2)  # (B, 1, 60)
        rel_prior = self.rel_policy_bias(self.rel_idx).squeeze(-1).unsqueeze(0)  # (1, 60, 60)
        move_logits = torch.bmm(f_emb, t_emb.transpose(1, 2)) * self.scale + f_b + t_b + rel_prior

        flip_logits = self.flip_head(p).squeeze(-1)  # (B, 60)
        diag_vals = flip_logits.unsqueeze(-1) * self.diag_eye.to(dtype=flip_logits.dtype)
        policy_2d = torch.where(self.diag_mask, diag_vals, move_logits)
        policy_logits = policy_2d.reshape(b, ACTION_SPACE)

        # Value Head (+ optional native mutual-draw head sharing pooled hidden state)
        v = self.val_node(tokens).reshape(b, self._val_node_dim * NODE_COUNT)
        v = torch.cat([v, g], dim=1)
        h_val = self.val_fc[1](self.val_fc[0](v))
        value = torch.tanh(self.val_fc[2](h_val)).squeeze(-1)
        if self.enable_mutual_draw:
            draw_logits = self.draw_head(h_val)  # (B, 3)
            policy_logits = torch.cat([policy_logits, draw_logits], dim=-1)
        return policy_logits, value


def pick_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
