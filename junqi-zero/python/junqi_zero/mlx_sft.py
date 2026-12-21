"""Fast Apple MLX Supervised Cold-Start (SFT) Trainer for Junqi-Zero.

Generates thousands of strictly zero-cheating tactical games across all 16 rule combos in pure Rust
(takes ~2-4 seconds on Apple Silicon!) and trains the 2026 Graph-Biased Transformer with compiled
BF16+FP32master + Muon so AlphaZero self-play RL launches with crisp tactical fundamentals
(free captures, recapture awareness, Bomb trades, mine clearing, Flag pursuit, zero shuffling)
instead of spending weeks discovering basic rules from random noise!
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from . import _core
from .mlx_model import (
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    save_mlx_as_pt,
)
from .mlx_train import MlxHybridMuonAdamW
from .model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


@dataclass
class SftConfig:
    out: str = "runs/m3max_tf_v3/sft_init.pt"
    games: int = 4000
    epochs: int = 6
    batch_size: int = 512
    lr: float = 1.2e-3
    min_lr_ratio: float = 0.08
    weight_decay: float = 1e-4
    optimizer: str = "muon"
    channels: int = 128
    num_blocks: int = 8
    num_heads: int = 8
    max_total_steps: int = 360
    seed: int = 2026


def run_sft_warmstart(cfg: SftConfig) -> Path:
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    mx.random.seed(cfg.seed)

    # 1. Generate zero-cheating tactical teacher games in pure Rust
    t0 = time.perf_counter()
    (
        num_pos,
        decisive_games,
        avg_steps,
        sp_bytes,
        gl_bytes,
        val_bytes,
        off_bytes,
        act_bytes,
        prob_bytes,
    ) = _core.generate_teacher_games(cfg.games, seed=cfg.seed, max_total_steps=cfg.max_total_steps)
    gen_sec = time.perf_counter() - t0

    sp_u8 = np.frombuffer(sp_bytes, dtype=np.uint8).reshape(num_pos, SPATIAL_CHANNELS, NODE_COUNT)
    gl_f32 = np.frombuffer(gl_bytes, dtype=np.float32).reshape(num_pos, GLOBAL_FEATURES)
    val_f32 = np.frombuffer(val_bytes, dtype=np.float32)
    pol_offsets = np.frombuffer(off_bytes, dtype=np.uint32)
    pol_actions = np.frombuffer(act_bytes, dtype=np.uint16)
    pol_probs = np.frombuffer(prob_bytes, dtype=np.float32)

    print(
        f"[Junqi-Zero SFT] Generated {cfg.games:,} Rust teacher games in {gen_sec:.2f}s | "
        f"positions={num_pos:,} | decisive={decisive_games}/{cfg.games} ({100.0 * decisive_games / max(1, cfg.games):.1f}%) | "
        f"avg_len={avg_steps:.1f}"
    )

    # 2. Initialize MLX Transformer + Compiled BF16+FP32master Muon Trainer
    model_cfg = ModelConfig(
        arch="transformer",
        channels=cfg.channels,
        num_blocks=cfg.num_blocks,
        num_heads=cfg.num_heads,
    )
    model = MlxJunqiZeroNet(model_cfg)
    mx.eval(model.parameters())
    optimizer = MlxHybridMuonAdamW(model, kind=cfg.optimizer, weight_decay=cfg.weight_decay)
    opt_counts = optimizer.param_counts

    def loss_fn_bf16(
        fp32_params: Any,
        sp_b: mx.array,
        gl_b: mx.array,
        pol_t: mx.array,
        legal_m: mx.array,
        val_t: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
        model.update(cast_mlx_params(fp32_params, mx.bfloat16))
        logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16))
        logits32 = logits.astype(mx.float32)
        pred_v32 = pred_v.astype(mx.float32)
        masked_logits = mx.where(legal_m, logits32, mx.array(-1e9, dtype=mx.float32))
        log_probs = masked_logits - mx.logsumexp(masked_logits, axis=-1, keepdims=True)
        pol_loss = -mx.mean(mx.sum(pol_t * log_probs, axis=-1))
        val_loss = mx.mean((pred_v32 - val_t) ** 2)
        # Top-1 agreement with teacher's best legal move
        pred_best = mx.argmax(masked_logits, axis=-1)
        tgt_best = mx.argmax(pol_t, axis=-1)
        top1_acc = mx.mean((pred_best == tgt_best).astype(mx.float32))
        total = pol_loss + 1.5 * val_loss
        return total, (pol_loss, val_loss, top1_acc)

    vg_bf16 = mx.value_and_grad(loss_fn_bf16, argnums=0)
    compile_state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=compile_state, outputs=compile_state)
    def train_step(
        sp_b: mx.array,
        gl_b: mx.array,
        pol_t: mx.array,
        legal_m: mx.array,
        val_t: mx.array,
        lr_arr: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        fp32_params = model.trainable_parameters()
        (_total, (pl, vl, acc)), grads = vg_bf16(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t)
        model.update(fp32_params)
        optimizer.apply_gradients(grads, model, lr_arr)
        return pl, vl, acc

    steps_per_epoch = max(1, num_pos // cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, min(60, total_steps // 12))

    print(
        f"[Junqi-Zero SFT] Arch=transformer ({cfg.num_blocks}L d={cfg.channels} H={cfg.num_heads}) | "
        f"Params={count_mlx_parameters(model):,} (muon={opt_counts['muon_params']:,}, adamw={opt_counts['adamw_params']:,}) | "
        f"Epochs={cfg.epochs} x {steps_per_epoch} steps (B={cfg.batch_size})"
    )

    bs = min(cfg.batch_size, num_pos)
    sp_batch = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_batch = np.empty((bs, GLOBAL_FEATURES), dtype=np.float32)
    pol_batch = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_batch = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_batch = np.empty((bs,), dtype=np.float32)

    global_step = 0
    order = np.arange(num_pos, dtype=np.int64)

    for ep in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        rng.shuffle(order)
        pl_sum = 0.0
        vl_sum = 0.0
        acc_sum = 0.0

        for s in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = cfg.lr * (0.15 + 0.85 * (global_step / warmup_steps))
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                cur_lr = cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos)

            idxs = order[s * bs : (s + 1) * bs]
            np.copyto(sp_batch, sp_u8[idxs])
            np.copyto(gl_batch, gl_f32[idxs])
            np.copyto(val_batch, val_f32[idxs])
            pol_batch.fill(0.0)
            mask_batch.fill(False)

            for i, pos_idx in enumerate(idxs):
                p0 = int(pol_offsets[pos_idx])
                p1 = int(pol_offsets[pos_idx + 1])
                acts = pol_actions[p0:p1].astype(np.int64)
                pol_batch[i, acts] = pol_probs[p0:p1]
                mask_batch[i, acts] = True

            pl, vl, acc = train_step(
                mx.array(sp_batch),
                mx.array(gl_batch),
                mx.array(pol_batch),
                mx.array(mask_batch),
                mx.array(val_batch),
                mx.array(cur_lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, acc, model.state, optimizer.state)
            pl_sum += float(pl.item())
            vl_sum += float(vl.item())
            acc_sum += float(acc.item())

        ep_sec = time.perf_counter() - t_ep
        print(
            f"[SFT Epoch {ep:02d}/{cfg.epochs:02d}] time={ep_sec:.1f}s | lr={cur_lr:.2e} | "
            f"pol={pl_sum / steps_per_epoch:.4f} | val={vl_sum / steps_per_epoch:.4f} | "
            f"top1_teacher_acc={100.0 * acc_sum / steps_per_epoch:.1f}%"
        )

    save_mlx_as_pt(model, model_cfg, iteration=0, target=out_path, extra={"sft_games": cfg.games})
    print(f"[Junqi-Zero SFT] Saved warmstart checkpoint -> {out_path} (ready for --resume in RL or ONNX export!)")
    return out_path


def parse_args() -> SftConfig:
    p = argparse.ArgumentParser(description="Fast Apple MLX SFT cold-start warmstart for Junqi-Zero")
    p.add_argument("--out", default="runs/m3max_tf_v3/sft_init.pt")
    p.add_argument("--games", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--max-total-steps", type=int, default=360)
    p.add_argument("--seed", type=int, default=2026)
    return SftConfig(**vars(p.parse_args()))


if __name__ == "__main__":
    run_sft_warmstart(parse_args())
