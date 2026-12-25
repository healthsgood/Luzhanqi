"""Apple Silicon Native MLX Transformer for Junqi-Zero (1:1 Weight-Compatible with PyTorch).

Designed specifically to squeeze maximum throughput out of M1/M2/M3/M4 Apple Silicon:
- Fused Metal `mx.fast.rms_norm` kernels for Pre-RMSNorm and QK-Norm
- Compiled (`@mx.compile`) Graph-Biased 60-Token Multi-Head Attention + SwiGLU + AdaLN-Zero
- Native FP16 inference mirror with Unified Memory zero-copy bridge to Rust `BatchedIsmcts`
- Strict 1:1 bidirectional `.pt` checkpoint bridge:
  - Directly `--resume` any PyTorch `JunqiZeroNet(arch="transformer")` checkpoint in MLX
  - Saves standard `.pt` checkpoints readable by `export_onnx.py`, `eval_arena.py`, and PyTorch `train.py`
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mlx_utils
import numpy as np
import torch

from .mlx_fused_kernels import (
    adaln_supported,
    attn_supported,
    fused_adaln_rms_norm,
    fused_msl_enabled,
    fused_qknorm_graph_attn,
)
from .model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    NODE_COUNT,
    NUM_GRAPH_RELATIONS,
    SPATIAL_CHANNELS,
    ModelConfig,
    build_junqi_relation_matrix,
)

# Sequential submodules in PyTorch use `name.0.weight`; MLX `nn.Sequential` uses `name.layers.0.weight`.
_SEQ_PREFIXES = ("global_encoder.", "pol_proj.", "val_node.", "val_fc.")


def _mlx_key_to_pt_key(key: str) -> str:
    for prefix in _SEQ_PREFIXES:
        seq_prefix = prefix + "layers."
        if key.startswith(seq_prefix):
            return prefix + key[len(seq_prefix) :]
    return key


def _pt_key_to_mlx_key(key: str) -> str:
    for prefix in _SEQ_PREFIXES:
        if key.startswith(prefix) and not key.startswith(prefix + "layers."):
            return prefix + "layers." + key[len(prefix) :]
    return key


class MlxRMSNorm(nn.Module):
    """Metal-fused RMSNorm matching `junqi_zero.model.RMSNorm` bit-for-bit."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MlxSwiGLU(nn.Module):
    """Llama 3 / Qwen 3 SwiGLU FFN matching `junqi_zero.model.SwiGLU`."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class MlxGraphTransformerBlock(nn.Module):
    """Modern 2026 Pre-RMSNorm Graph-Biased Transformer block in pure MLX.

    Note: For T=60, head_dim=16 on Apple Silicon, compiled explicit MatMul+Softmax is ~23% faster
    in both forward and backward than generic long-context Flash-SDPA kernels because the 60x60
    attention matrix fits entirely in Metal threadgroup SRAM.
    """

    def __init__(self, d_model: int, num_heads: int, global_dim: int, ffn_mult: float = 2.5) -> None:
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = MlxRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = MlxRMSNorm(self.head_dim)
        self.k_norm = MlxRMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.rel_bias = nn.Embedding(NUM_GRAPH_RELATIONS, num_heads)
        self.rel_bias.weight = mx.zeros((NUM_GRAPH_RELATIONS, num_heads), dtype=mx.float32)

        self.norm2 = MlxRMSNorm(d_model)
        raw_hidden = int(round(d_model * ffn_mult * (2.0 / 3.0)))
        ffn_hidden = max(32, ((raw_hidden + 31) // 32) * 32)
        self.ffn = MlxSwiGLU(d_model, ffn_hidden)

        self.adaln = nn.Linear(global_dim, d_model * 4, bias=True)
        self.adaln.weight = mx.zeros((d_model * 4, global_dim), dtype=mx.float32)
        self.adaln.bias = mx.zeros((d_model * 4,), dtype=mx.float32)

        # Fused Metal kernel switch (plain Python attr -> NOT part of the parameter tree / checkpoints).
        # None = follow JUNQI_MSL_FUSED env / mlx_fused_kernels.FUSED_MSL_DEFAULT. Resolved at trace time.
        self.use_fused_msl: bool | None = None

    def _fused_call(self, x: mx.array, g: mx.array, rel_idx: mx.array, use_adaln: bool = True) -> mx.array:
        """Same math as the reference path with fused Metal kernels (decoupled attn / adaln)."""
        if use_adaln:
            adaln_out = self.adaln(g)  # (B, 4D)
            g1, b1, g2, b2 = mx.split(adaln_out, 4, axis=-1)  # strided (B, D) views, read in-kernel via strides
            h = fused_adaln_rms_norm(x, self.norm1.weight, g1, b1, self.norm1.eps)
        else:
            adaln_out = self.adaln(g)[:, None, :]  # (B, 1, 4D)
            g1, b1, g2, b2 = mx.split(adaln_out, 4, axis=-1)
            h = self.norm1(x) * (1.0 + 0.25 * mx.tanh(g1)) + 0.25 * b1
        attn = fused_qknorm_graph_attn(
            self.qkv(h),
            self.q_norm.weight,
            self.k_norm.weight,
            self.rel_bias.weight,
            rel_idx,
            scale=self.attn_scale,
            eps=self.q_norm.eps,
        )
        x = x + self.proj(attn)
        if use_adaln:
            h2 = fused_adaln_rms_norm(x, self.norm2.weight, g2, b2, self.norm2.eps)
        else:
            h2 = self.norm2(x) * (1.0 + 0.25 * mx.tanh(g2)) + 0.25 * b2
        return x + self.ffn(h2)

    def __call__(self, x: mx.array, g: mx.array, rel_idx: mx.array) -> mx.array:
        b, n, d = x.shape
        use_msl = fused_msl_enabled(self.use_fused_msl)
        use_attn = use_msl and attn_supported(n, d, self.num_heads)
        use_adaln = use_msl and adaln_supported(d)
        if use_attn:
            return self._fused_call(x, g, rel_idx, use_adaln=use_adaln)
        adaln_out = self.adaln(g)[:, None, :]  # (B, 1, 4D)
        g1, b1, g2, b2 = mx.split(adaln_out, 4, axis=-1)

        # 1. QK-Norm + Graph-Biased Multi-Head Self-Attention (contiguous split + pre-transpose QK-Norm)
        h = self.norm1(x) * (1.0 + 0.25 * mx.tanh(g1)) + 0.25 * b1
        q_raw, k_raw, v_raw = mx.split(self.qkv(h), 3, axis=-1)
        q = mx.transpose(self.q_norm(q_raw.reshape(b, n, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = mx.transpose(self.k_norm(k_raw.reshape(b, n, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        v = mx.transpose(v_raw.reshape(b, n, self.num_heads, self.head_dim), (0, 2, 1, 3))

        bias = mx.transpose(self.rel_bias(rel_idx), (2, 0, 1))[None, :, :, :].astype(q.dtype)  # (1, H, 60, 60)
        attn = mx.matmul(q, mx.swapaxes(k, -2, -1)) * self.attn_scale + bias
        attn = mx.softmax(attn, axis=-1)
        out = mx.matmul(attn, v)
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(b, n, d)
        x = x + self.proj(out)

        # 2. Rule-Conditioned SwiGLU FFN
        h2 = self.norm2(x) * (1.0 + 0.25 * mx.tanh(g2)) + 0.25 * b2
        x = x + self.ffn(h2)
        return x


class MlxJunqiZeroNet(nn.Module):
    """Apple MLX mirror of `JunqiZeroNet(arch="transformer")` with exact weight & math parity."""

    def __init__(self, cfg: ModelConfig | None = None, use_fused_msl: bool | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig(arch="transformer")
        if self.cfg.arch not in ("transformer", "looped_transformer"):
            raise ValueError(
                f"MlxJunqiZeroNet supports arch='transformer' or 'looped_transformer' (got '{self.cfg.arch}'). "
                "Use PyTorch backend for resnet/hybrid."
            )

        c = self.cfg.channels
        gh = self.cfg.global_hidden
        pd = self.cfg.policy_embed_dim
        gf = int(getattr(self.cfg, "global_features", GLOBAL_FEATURES))
        self.scale = 1.0 / math.sqrt(pd)

        self.global_encoder = nn.Sequential(
            nn.Linear(gf, gh),
            nn.SiLU(),
            nn.Linear(gh, gh),
            nn.SiLU(),
        )

        self.token_in = nn.Linear(SPATIAL_CHANNELS, c)
        self.pos_emb = mx.random.normal((1, NODE_COUNT, c)) * 0.02
        self.global_to_stem = nn.Linear(gh, c)
        if self.cfg.arch == "transformer":
            self.blocks = [
                MlxGraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult)
                for _ in range(self.cfg.num_blocks)
            ]
        else:
            self.in_blocks = [
                MlxGraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult)
                for _ in range(self.cfg.num_prelude)
            ]
            self.loop_blocks = [
                MlxGraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult)
                for _ in range(self.cfg.num_loop_blocks)
            ]
            self.out_blocks = [
                MlxGraphTransformerBlock(c, self.cfg.num_heads, gh, self.cfg.ffn_mult)
                for _ in range(self.cfg.num_postlude)
            ]
            self.loop_step_emb = nn.Embedding(self.cfg.max_loops, gh)
            self.loop_step_emb.weight = mx.zeros((self.cfg.max_loops, gh), dtype=mx.float32)
        self.final_norm = MlxRMSNorm(c)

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
        self.rel_policy_bias.weight = mx.zeros((NUM_GRAPH_RELATIONS, 1), dtype=mx.float32)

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
            self.draw_head = nn.Linear(vfh, 3)

        # Non-trainable structural constants (stored outside parameter tree via leading underscore)
        rel_np = build_junqi_relation_matrix().numpy().astype(np.int32)
        self._rel_idx = mx.array(rel_np)
        self._diag_mask = mx.array(np.eye(NODE_COUNT, dtype=np.bool_)[None, :, :])
        self._diag_eye = mx.array(np.eye(NODE_COUNT, dtype=np.float32)[None, :, :])
        if use_fused_msl is not None:
            set_fused_msl(self, use_fused_msl)

    def transformer_blocks(self) -> list[MlxGraphTransformerBlock]:
        if self.cfg.arch == "transformer":
            return list(self.blocks)
        return list(self.in_blocks) + list(self.loop_blocks) + list(self.out_blocks)

    def __call__(
        self,
        spatial: mx.array,
        global_feats: mx.array,
        num_loops: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Forward pass accepting spatial (B, 34, 12, 5) or (B, 34, 60) and global_feats (B, 32 or 35)."""
        b = spatial.shape[0]
        if spatial.ndim == 4:
            tokens = mx.transpose(spatial.reshape(b, SPATIAL_CHANNELS, NODE_COUNT), (0, 2, 1))
        else:
            tokens = mx.transpose(spatial, (0, 2, 1))

        g = self.global_encoder(global_feats)
        tokens = self.token_in(tokens) + self.pos_emb + self.global_to_stem(g)[:, None, :]
        if self.cfg.arch == "transformer":
            for blk in self.blocks:
                tokens = blk(tokens, g, self._rel_idx)
        else:
            for blk in self.in_blocks:
                tokens = blk(tokens, g, self._rel_idx)
            x0 = tokens
            loops = self.cfg.default_loops if num_loops is None else int(num_loops)
            loops = max(1, min(self.cfg.max_loops, loops))
            inj = float(self.cfg.loop_inject_scale)
            emb_w = self.loop_step_emb.weight.astype(g.dtype)
            for k in range(loops):
                g_k = g + emb_w[k][None, :]
                tokens = tokens + inj * x0
                for blk in self.loop_blocks:
                    tokens = blk(tokens, g_k, self._rel_idx)
            for blk in self.out_blocks:
                tokens = blk(tokens, g, self._rel_idx)
        tokens = self.final_norm(tokens)

        # Factored Policy Head + Graph Relation Prior
        p = self.pol_proj(tokens)  # (B, 60, pol_dim)
        f_emb = self.from_proj(p)  # (B, 60, pd)
        t_emb = self.to_proj(p)    # (B, 60, pd)
        f_b = self.from_bias(p)    # (B, 60, 1)
        t_b = mx.swapaxes(self.to_bias(p), 1, 2)  # (B, 1, 60)
        rel_prior = self.rel_policy_bias(self._rel_idx)[:, :, 0][None, :, :]  # (1, 60, 60)
        move_logits = mx.matmul(f_emb, mx.swapaxes(t_emb, 1, 2)) * self.scale + f_b + t_b + rel_prior

        flip_logits = self.flip_head(p)[:, :, 0]  # (B, 60)
        diag_vals = flip_logits[:, :, None] * self._diag_eye.astype(flip_logits.dtype)
        policy_2d = mx.where(self._diag_mask, diag_vals, move_logits)
        policy_logits = policy_2d.reshape(b, ACTION_SPACE)

        # Value Head (+ optional native mutual-draw head sharing pooled hidden state)
        v = self.val_node(tokens).reshape(b, self._val_node_dim * NODE_COUNT)
        v = mx.concatenate([v, g], axis=1)
        h_val = self.val_fc.layers[1](self.val_fc.layers[0](v))
        value = mx.tanh(self.val_fc.layers[2](h_val))[:, 0]
        if self.enable_mutual_draw:
            draw_logits = self.draw_head(h_val)  # (B, 3)
            policy_logits = mx.concatenate([policy_logits, draw_logits], axis=-1)
        return policy_logits, value


def set_fused_msl(model: nn.Module, enabled: bool | None) -> None:
    """Toggle the fused Metal kernels on every `MlxGraphTransformerBlock` (None = follow JUNQI_MSL_FUSED).

    Takes effect for graphs traced afterwards (already-compiled `mx.compile` functions keep their path).
    """
    for _, mod in model.named_modules():
        if isinstance(mod, MlxGraphTransformerBlock):
            mod.use_fused_msl = enabled


def count_mlx_parameters(model: nn.Module) -> int:
    return sum(int(arr.size) for _, arr in mlx_utils.tree_flatten(model.trainable_parameters()))


def cast_mlx_params(params: Any, dtype: mx.Dtype) -> Any:
    return mlx_utils.tree_map(
        lambda x: x.astype(dtype) if isinstance(x, mx.array) and mx.issubdtype(x.dtype, mx.floating) else x,
        params,
    )


def torch_state_dict_to_mlx(model: MlxJunqiZeroNet, state_dict: dict[str, torch.Tensor]) -> None:
    """Loads a PyTorch `JunqiZeroNet` state_dict into an `MlxJunqiZeroNet` with strict key/shape verification."""
    expected = dict(mlx_utils.tree_flatten(model.parameters()))
    flat_updates: list[tuple[str, mx.array]] = []
    seen: set[str] = set()

    for pt_k, tensor in state_dict.items():
        mlx_k = _pt_key_to_mlx_key(pt_k)
        if mlx_k not in expected:
            raise KeyError(f"Unexpected PyTorch state_dict key '{pt_k}' (mapped to '{mlx_k}')")
        arr = mx.array(tensor.detach().to(device="cpu", dtype=torch.float32).numpy())
        if tuple(arr.shape) != tuple(expected[mlx_k].shape):
            raise ValueError(
                f"Shape mismatch for '{pt_k}': checkpoint {tuple(arr.shape)} != MLX {tuple(expected[mlx_k].shape)}"
            )
        flat_updates.append((mlx_k, arr))
        seen.add(mlx_k)

    missing = set(expected.keys()) - seen
    if missing:
        raise KeyError(f"Missing keys in PyTorch checkpoint for MLX model: {sorted(missing)}")

    model.update(mlx_utils.tree_unflatten(flat_updates))
    mx.eval(model.parameters())


def mlx_model_to_torch_state_dict(model: MlxJunqiZeroNet) -> dict[str, torch.Tensor]:
    """Exports an `MlxJunqiZeroNet` to an exact PyTorch FP32 CPU `state_dict`."""
    mx.eval(model.parameters())
    state_dict: dict[str, torch.Tensor] = {}
    for mlx_k, arr in mlx_utils.tree_flatten(model.parameters()):
        pt_k = _mlx_key_to_pt_key(mlx_k)
        np_arr = np.asarray(arr.astype(mx.float32), dtype=np.float32).copy()
        state_dict[pt_k] = torch.from_numpy(np_arr)
    return state_dict


def load_pt_into_mlx(ckpt_path: str | Path) -> tuple[MlxJunqiZeroNet, ModelConfig, int]:
    """Loads any PyTorch `.pt` checkpoint directly into MLX for seamless `--resume`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = MlxJunqiZeroNet(model_cfg)
    torch_state_dict_to_mlx(model, ckpt["model"])
    iteration = int(ckpt.get("iteration", 0))
    return model, model_cfg, iteration


def save_mlx_as_pt(
    model: MlxJunqiZeroNet,
    model_cfg: ModelConfig,
    iteration: int,
    target: Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomically saves MLX weights as a standard PyTorch `.pt` checkpoint (compatible with ONNX/Arena/PyTorch)."""
    payload: dict[str, Any] = {
        "iteration": iteration,
        "model_config": asdict(model_cfg),
        "model": mlx_model_to_torch_state_dict(model),
        "backend": "mlx",
    }
    if extra:
        payload.update(extra)
    tmp = target.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
