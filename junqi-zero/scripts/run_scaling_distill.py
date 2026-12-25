"""Extreme Small-Parameter Distillation Scaling Experiment (Shared Teacher Dataset).

Collects ONE golden teacher dataset from `pg23_auto` (397-0-3 web champion), then distills
6 logarithmically scaled v4 `looped_transformer` students (from ~0.98M down to ~35K params!)
on the exact same positions, epochs, and seed.

Evaluates every tier against:
  1. Teacher (`pg23_auto`, K=1, K=3, K=6, 400 paired games each, mutual_draw=False, anti_rep=0.1)
  2. `sft_init.pt` (K=3, 400 paired games)
  3. Internal loop-depth scaling (`K=1 vs K=3` and `K=6 vs K=3`, 300 paired games each)

Writes checkpoints & `results.csv` under `runs/scaling_distill_pg23/`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import time
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from junqi_zero.eval_v4 import _pit_runners_pure
from junqi_zero.mlx_distill_v4 import (
    DistillV4Config,
    _collect_teacher_dataset,
    _fill_draw_targets,
)
from junqi_zero.mlx_model import (
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from junqi_zero.mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from junqi_zero.model import (
    ACTION_SPACE,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def build_tiers(loop_choices: list[int]) -> list[tuple[str, ModelConfig, float]]:
    """Returns (name, ModelConfig, peak_lr) across a ~28x logarithmic span."""
    max_l = max(8, max(loop_choices))
    return [
        (
            "S0_d128_977K",
            ModelConfig(
                arch="looped_transformer", channels=128, num_blocks=4, num_heads=8,
                num_prelude=1, num_loop_blocks=2, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=32, global_hidden=64,
                val_node_dim=24, val_fc_hidden=128,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            1.4e-3,
        ),
        (
            "S1_d96_532K",
            ModelConfig(
                arch="looped_transformer", channels=96, num_blocks=4, num_heads=6,
                num_prelude=1, num_loop_blocks=2, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=24, global_hidden=48,
                val_node_dim=16, val_fc_hidden=96,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            1.8e-3,
        ),
        (
            "S2_d64_262K",
            ModelConfig(
                arch="looped_transformer", channels=64, num_blocks=4, num_heads=4,
                num_prelude=1, num_loop_blocks=2, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=20, global_hidden=32,
                val_node_dim=12, val_fc_hidden=64,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            2.2e-3,
        ),
        (
            "S3_d48_125K",
            ModelConfig(
                arch="looped_transformer", channels=48, num_blocks=3, num_heads=3,
                num_prelude=1, num_loop_blocks=1, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=16, global_hidden=32,
                val_node_dim=8, val_fc_hidden=48,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            2.6e-3,
        ),
        (
            "S4_d32_61K",
            ModelConfig(
                arch="looped_transformer", channels=32, num_blocks=3, num_heads=2,
                num_prelude=1, num_loop_blocks=1, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=12, global_hidden=24,
                val_node_dim=6, val_fc_hidden=32,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            3.0e-3,
        ),
        (
            "S5_d16_21K",
            ModelConfig(
                arch="looped_transformer", channels=16, num_blocks=3, num_heads=2,
                num_prelude=1, num_loop_blocks=1, num_postlude=1,
                default_loops=3, max_loops=max_l, ffn_mult=2.5,
                policy_embed_dim=8, global_hidden=16,
                val_node_dim=4, val_fc_hidden=24,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
            ),
            3.5e-3,
        ),
    ]


def train_one_student(
    name: str,
    v4_cfg: ModelConfig,
    peak_lr: float,
    ds: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    loop_choices: list[int],
    out_path: Path,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)

    model = MlxJunqiZeroNet(v4_cfg)
    mx.eval(model.parameters())
    params_n = count_mlx_parameters(model)
    optimizer = MlxHybridMuonAdamW(model, kind="muon", weight_decay=1e-4)

    num_pos = ds["val"].shape[0]
    bs = min(batch_size, num_pos)
    steps_per_epoch = max(1, num_pos // bs)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, min(60, total_steps // 12))

    compile_state = [model.state, optimizer.state]
    step_fn_by_k: dict[int, Any] = {}

    def get_step_fn(k: int) -> Any:
        fn = step_fn_by_k.get(k)
        if fn is not None:
            return fn

        def loss_fn_bf16(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t):
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=k)
            logits32 = logits.astype(mx.float32)
            pred_v32 = pred_v.astype(mx.float32)
            board_logits = logits32[:, :ACTION_SPACE]
            draw_logits = logits32[:, ACTION_SPACE:]

            neg_inf = mx.array(-1e9, dtype=mx.float32)
            masked_l = mx.where(legal_m, board_logits, neg_inf)
            log_probs = masked_l - mx.logsumexp(masked_l, axis=-1, keepdims=True)
            pol_loss = -mx.mean(mx.sum(pol_t * log_probs, axis=-1))
            val_loss = mx.mean((pred_v32 - val_t) ** 2)

            resp_active = draw_m[:, 1]
            resp_l = draw_logits[:, 1:3]
            resp_lp = resp_l - mx.logsumexp(resp_l, axis=-1, keepdims=True)
            resp_ce = -mx.sum(draw_t[:, 1:3] * resp_lp, axis=-1)
            resp_loss = mx.sum(mx.where(resp_active, resp_ce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(resp_active.astype(mx.float32)) + 1e-6
            )
            offer_active = draw_m[:, 0]
            offer_l = draw_logits[:, 0]
            offer_bce = mx.logaddexp(mx.array(0.0, dtype=mx.float32), offer_l) - draw_t[:, 0] * offer_l
            offer_loss = mx.sum(mx.where(offer_active, offer_bce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(offer_active.astype(mx.float32)) + 1e-6
            )
            draw_loss = resp_loss + 0.5 * offer_loss

            pred_best = mx.argmax(masked_l, axis=-1)
            tgt_best = mx.argmax(pol_t, axis=-1)
            top1_acc = mx.mean((pred_best == tgt_best).astype(mx.float32))
            total = pol_loss + 2.0 * val_loss + 0.35 * draw_loss
            return total, (pol_loss, val_loss, draw_loss, top1_acc)

        vg = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def _step(sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t, lr_arr):
            fp32_params = model.trainable_parameters()
            (_tot, metrics), grads = vg(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t)
            model.update(fp32_params)
            optimizer.apply_gradients(grads, model, lr_arr)
            return metrics

        step_fn_by_k[k] = _step
        return _step

    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES_V4), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)
    draw_m_b = np.zeros((bs, 3), dtype=np.bool_)
    draw_t_b = np.zeros((bs, 3), dtype=np.float32)

    order = np.arange(num_pos, dtype=np.int64)
    sp_all, gl_all, val_all = ds["sp"], ds["gl"], ds["val"]
    off_all, act_all, prob_all, meta_all = ds["off"], ds["act"], ds["prob"], ds["meta"]

    print(
        f"\n=== Training {name} | params={params_n:,} (FP16≈{params_n*2/1024/1024:.2f} MB) | "
        f"d={v4_cfg.channels} H={v4_cfg.num_heads} {v4_cfg.num_prelude}+{v4_cfg.num_loop_blocks}xK+{v4_cfg.num_postlude} | "
        f"vn={v4_cfg.val_node_dim} vf={v4_cfg.val_fc_hidden} lr={peak_lr:.1e} ===",
        flush=True,
    )
    t_start = time.perf_counter()
    global_step = 0
    last_pol = last_val = last_acc = 0.0
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        rng.shuffle(order)
        pl_s = vl_s = dl_s = acc_s = 0.0
        for s in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = peak_lr * (0.15 + 0.85 * (global_step / warmup_steps))
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                cur_lr = peak_lr * (0.08 + 0.92 * cos)

            idxs = order[s * bs : (s + 1) * bs]
            np.copyto(sp_b, sp_all[idxs])
            np.copyto(gl_b, gl_all[idxs])
            np.copyto(val_b, val_all[idxs])
            pol_b.fill(0.0)
            mask_b.fill(False)
            for i, pos_idx in enumerate(idxs):
                p0 = int(off_all[pos_idx])
                p1 = int(off_all[pos_idx + 1])
                acts = act_all[p0:p1].astype(np.int64)
                pol_b[i, acts] = prob_all[p0:p1]
                mask_b[i, acts] = True

            _fill_draw_targets(pol_b, mask_b, gl_b, val_b, meta_all[idxs], draw_m_b, draw_t_b, 0.22, rng)
            k = int(loop_choices[int(rng.integers(0, len(loop_choices)))])
            pl, vl, dl, acc = get_step_fn(k)(
                mx.array(sp_b), mx.array(gl_b), mx.array(pol_b), mx.array(mask_b),
                mx.array(val_b), mx.array(draw_m_b), mx.array(draw_t_b),
                mx.array(cur_lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, dl, acc, model.state, optimizer.state)
            pl_s += float(pl.item())
            vl_s += float(vl.item())
            dl_s += float(dl.item())
            acc_s += float(acc.item())

        last_pol = pl_s / steps_per_epoch
        last_val = vl_s / steps_per_epoch
        last_acc = 100.0 * acc_s / steps_per_epoch
        print(
            f"  [Ep {ep}/{epochs}] {time.perf_counter()-t_ep:.1f}s | pol={last_pol:.4f} val={last_val:.4f} "
            f"draw={dl_s/steps_per_epoch:.4f} | top1={last_acc:.1f}%",
            flush=True,
        )

    save_mlx_as_pt(model, v4_cfg, 0, out_path)
    train_sec = time.perf_counter() - t_start
    del optimizer, step_fn_by_k
    mx.clear_cache()
    gc.collect()
    return {
        "model": model,
        "params": params_n,
        "train_sec": train_sec,
        "pol": last_pol,
        "val": last_val,
        "top1": last_acc,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="runs/m1max_g7_nomcts/pg23_auto/latest.pt")
    p.add_argument("--sft-init", default="runs/m1max_g7_nomcts/sft_init.pt")
    p.add_argument("--out-dir", default="runs/scaling_distill_pg23")
    p.add_argument("--games", type=int, default=2400)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-pairs", type=int, default=200)
    p.add_argument("--ladder-pairs", type=int, default=150)
    p.add_argument("--only", default="", help="Optional comma-separated tier prefixes, e.g. S0,S4,S5")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    loop_choices = [1, 2, 3, 4, 6]

    print(f"[Scaling Distill] Collecting {args.games} games from teacher: {args.teacher}", flush=True)
    t_model, t_cfg, t_it = load_pt_into_mlx(args.teacher)
    t_runner = MlxInferenceRunner(t_cfg, use_fp16=True)
    t_runner.sync_from(t_model)
    d_cfg = DistillV4Config(
        teacher=args.teacher,
        games=args.games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    ds = _collect_teacher_dataset(t_runner, d_cfg, np.random.default_rng(args.seed))
    print(f"[Scaling Distill] Collected {ds['val'].shape[0]:,} positions! Shared across all tiers.", flush=True)
    del t_model
    mx.clear_cache()

    s_runner = None
    s_cfg = None
    if Path(args.sft_init).is_file():
        sm, s_cfg, _ = load_pt_into_mlx(args.sft_init)
        s_runner = MlxInferenceRunner(s_cfg, use_fp16=True)
        s_runner.sync_from(sm)
        del sm

    tiers = build_tiers(loop_choices)
    if args.only:
        prefixes = tuple(x.strip() for x in args.only.split(",") if x.strip())
        tiers = [t for t in tiers if t[0].startswith(prefixes)]

    csv_path = out_dir / "results.csv"
    rows: list[dict[str, Any]] = []

    for idx, (name, cfg, lr) in enumerate(tiers):
        ckpt_path = out_dir / f"{name}.pt"
        info = train_one_student(
            name, cfg, lr, ds, args.epochs, args.batch_size, loop_choices, ckpt_path, args.seed + idx * 17
        )
        st_runner = MlxInferenceRunner(cfg, use_fp16=True)
        st_runner.sync_from(info["model"])

        # Eval vs teacher (K=1, K=3, K=6, mutual_draw=False, anti_rep=0.1)
        res_t1 = _pit_runners_pure(st_runner, cfg, 1, t_runner, t_cfg, None, pairs=args.eval_pairs, seed=7100 + idx * 10, mutual_draw=False)
        res_t3 = _pit_runners_pure(st_runner, cfg, 3, t_runner, t_cfg, None, pairs=args.eval_pairs, seed=7200 + idx * 10, mutual_draw=False)
        res_t6 = _pit_runners_pure(st_runner, cfg, 6, t_runner, t_cfg, None, pairs=args.eval_pairs, seed=7300 + idx * 10, mutual_draw=False)
        # Eval vs sft_init (K=3)
        elo_sft = float("nan")
        if s_runner is not None and s_cfg is not None:
            res_s = _pit_runners_pure(st_runner, cfg, 3, s_runner, s_cfg, None, pairs=args.eval_pairs, seed=7400 + idx * 10, mutual_draw=False)
            elo_sft = res_s["elo"]
        # Internal K ladder (mutual_draw=False for clean crisp separation!)
        res_k1 = _pit_runners_pure(st_runner, cfg, 1, st_runner, cfg, 3, pairs=args.ladder_pairs, seed=7500 + idx * 10, mutual_draw=False)
        res_k6 = _pit_runners_pure(st_runner, cfg, 6, st_runner, cfg, 3, pairs=args.ladder_pairs, seed=7600 + idx * 10, mutual_draw=False)

        row = {
            "tier": name,
            "params": info["params"],
            "fp16_mb": round(info["params"] * 2 / 1024 / 1024, 3),
            "train_sec": round(info["train_sec"], 1),
            "pol_loss": round(info["pol"], 4),
            "val_loss": round(info["val"], 4),
            "top1_pct": round(info["top1"], 1),
            "elo_vs_pg23_k1": round(res_t1["elo"], 1),
            "elo_vs_pg23_k3": round(res_t3["elo"], 1),
            "elo_vs_pg23_k6": round(res_t6["elo"], 1),
            "elo_vs_sft_k3": round(elo_sft, 1),
            "k1_vs_k3": round(res_k1["elo"], 1),
            "k6_vs_k3": round(res_k6["elo"], 1),
            "k6_minus_k1": round(res_k6["elo"] - res_k1["elo"], 1),
        }
        rows.append(row)
        print(
            f"  --> [{name}] params={row['params']:,} ({row['fp16_mb']:.2f}MB) | top1={row['top1_pct']:.1f}% | "
            f"vsPG23[K1={row['elo_vs_pg23_k1']:+.1f}, K3={row['elo_vs_pg23_k3']:+.1f}, K6={row['elo_vs_pg23_k6']:+.1f}] | "
            f"vsSFT={row['elo_vs_sft_k3']:+.1f} | Ladder[K1={row['k1_vs_k3']:+.1f}, K6={row['k6_vs_k3']:+.1f}, spread={row['k6_minus_k1']:+.1f}]",
            flush=True,
        )

        # Write incremental CSV after every tier so progress is never lost
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        del info["model"], st_runner
        mx.clear_cache()
        gc.collect()

    print("\n================ EXTREME DISTILLATION SCALING SUMMARY ================")
    for r in rows:
        print(
            f"{r['tier']:14s} | {r['params']:>7,d} ({r['fp16_mb']:.2f}MB) | top1={r['top1_pct']:4.1f}% | "
            f"pol={r['pol_loss']:.3f} val={r['val_loss']:.4f} | "
            f"vsPG23(K1/K3/K6)={r['elo_vs_pg23_k1']:+6.1f}/{r['elo_vs_pg23_k3']:+6.1f}/{r['elo_vs_pg23_k6']:+6.1f} | "
            f"vsSFT={r['elo_vs_sft_k3']:+6.1f} | K6-K1={r['k6_minus_k1']:+5.1f} | {r['train_sec']:.0f}s"
        )
    print(f"CSV saved to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
