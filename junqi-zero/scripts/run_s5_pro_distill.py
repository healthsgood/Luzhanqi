"""Dual-Grandmaster Ensemble Distillation for S5-Pro (<= 21.5K params, NO draw_head).

Deletes the unused `draw_head` (`enable_mutual_draw=False`) and the 3 unused draw global inputs
(`global_features=32`), shrinks `val_head` to ~480 params (~2.5%), and locks a single optimal K
per student (validated by our Fixed-K ablation!).

Compares 4 ultra-compact architectures on the EXACT SAME 800K dual-teacher dataset
(50/50 probability ensemble of v4_pg12 + g7_pg23_auto, seed=20260):
  1. S5Pro_d32_L6      (18,897 params, d=32, 0+1x6+0, ffn=2.5, p=16, gh=12, fused attn+adaln)
  2. S5Pro_d32_L8      (18,897 params, d=32, 0+1x8+0, ffn=2.5, p=16, gh=12, fused attn+adaln)
  3. S5Pro_d32_wide_L6 (21,041 params, d=32, 0+1x6+0, ffn=3.5, p=16, gh=8,  fused attn+adaln)
  4. S5Pro_d16_5L_K3   (21,461 params, d=16, 1+3x3+1=11L, ffn=2.5, p=8, gh=12, fused attn)
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s4_pro_distill import collect_dual_teacher_dataset

from junqi_zero.eval_v4 import _pit_runner_vs_g7, _pit_runners_pure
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
    GLOBAL_FEATURES,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def build_s5_pro_tiers() -> list[tuple[str, ModelConfig, int, float]]:
    """(name, cfg, fixed_k, peak_lr)"""
    no_draw_base = dict(
        arch="looped_transformer",
        enable_mutual_draw=False,
        global_features=GLOBAL_FEATURES,
        max_loops=12,
    )
    return [
        (
            "S5Pro_d32_L6",
            ModelConfig(
                channels=32, num_blocks=1, num_heads=2, ffn_mult=2.5,
                num_prelude=0, num_loop_blocks=1, num_postlude=0,
                policy_embed_dim=16, global_hidden=12,
                val_node_dim=1, val_fc_hidden=6,
                default_loops=6,
                **no_draw_base,
            ),
            6,
            3.2e-3,
        ),
        (
            "S5Pro_d32_L8",
            ModelConfig(
                channels=32, num_blocks=1, num_heads=2, ffn_mult=2.5,
                num_prelude=0, num_loop_blocks=1, num_postlude=0,
                policy_embed_dim=16, global_hidden=12,
                val_node_dim=1, val_fc_hidden=6,
                default_loops=8,
                **no_draw_base,
            ),
            8,
            3.0e-3,
        ),
        (
            "S5Pro_d32_wide_L6",
            ModelConfig(
                channels=32, num_blocks=1, num_heads=2, ffn_mult=3.5,
                num_prelude=0, num_loop_blocks=1, num_postlude=0,
                policy_embed_dim=16, global_hidden=8,
                val_node_dim=1, val_fc_hidden=6,
                default_loops=6,
                **no_draw_base,
            ),
            6,
            3.0e-3,
        ),
        (
            "S5Pro_d16_5L_K3",
            ModelConfig(
                channels=16, num_blocks=5, num_heads=2, ffn_mult=2.5,
                num_prelude=1, num_loop_blocks=3, num_postlude=1,
                policy_embed_dim=8, global_hidden=12,
                val_node_dim=1, val_fc_hidden=8,
                default_loops=3,
                **no_draw_base,
            ),
            3,
            3.4e-3,
        ),
    ]


def train_fixed_k_nodraw(
    name: str,
    cfg: ModelConfig,
    fixed_k: int,
    peak_lr: float,
    ds: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    seed: int,
    out_path: Path,
) -> tuple[MlxJunqiZeroNet, dict[str, Any]]:
    mx.random.seed(seed)
    model = MlxJunqiZeroNet(cfg)
    mx.eval(model.parameters())
    params = count_mlx_parameters(model)
    assert not hasattr(model, "draw_head"), f"{name} unexpectedly has draw_head!"
    optimizer = MlxHybridMuonAdamW(model, kind="muon", weight_decay=1e-4)
    compile_state = [model.state, optimizer.state]

    def loss_fn(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t):
        model.update(cast_mlx_params(fp32_params, mx.bfloat16))
        logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=fixed_k)
        l32 = logits[:, :ACTION_SPACE].astype(mx.float32)
        v32 = pred_v.astype(mx.float32)
        ml = mx.where(legal_m, l32, mx.array(-1e9, dtype=mx.float32))
        lp = ml - mx.logsumexp(ml, axis=-1, keepdims=True)
        pl = -mx.mean(mx.sum(pol_t * lp, axis=-1))
        vl = mx.mean((v32 - val_t) ** 2)
        acc = mx.mean((mx.argmax(ml, axis=-1) == mx.argmax(pol_t, axis=-1)).astype(mx.float32))
        return pl + 2.5 * vl, (pl, vl, acc)

    vg = mx.value_and_grad(loss_fn, argnums=0)

    @partial(mx.compile, inputs=compile_state, outputs=compile_state)
    def step_fn(sp_b, gl_b, pol_t, legal_m, val_t, lr_arr):
        fp32_p = model.trainable_parameters()
        (_t, met), grads = vg(fp32_p, sp_b, gl_b, pol_t, legal_m, val_t)
        model.update(fp32_p)
        optimizer.apply_gradients(grads, model, lr_arr)
        return met

    num_pos = ds["val"].shape[0]
    bs = batch_size
    steps_per_ep = num_pos // bs
    total_steps = steps_per_ep * epochs
    rng = np.random.default_rng(seed)
    order = np.arange(num_pos, dtype=np.int64)
    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)
    off = ds["off"]
    act = ds["act"]
    prob = ds["prob"]
    gl_src = ds["gl"][:, :GLOBAL_FEATURES]

    eff_l = cfg.num_prelude + cfg.num_loop_blocks * fixed_k + cfg.num_postlude
    t0 = time.perf_counter()
    gstep = 0
    last_pol = last_val = last_acc = 0.0
    print(f"\n[{name}] Params={params:,} (NO draw_head, gf=32) | K={fixed_k} ({eff_l}L) | {epochs} ep × {steps_per_ep} st | peak_lr={peak_lr:.1e}", flush=True)
    for ep in range(1, epochs + 1):
        rng.shuffle(order)
        pl_s = vl_s = ac_s = 0.0
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            if prog < 0.05:
                lr = peak_lr * (0.1 + 0.9 * (prog / 0.05))
            else:
                cp = (prog - 0.05) / 0.95
                lr = peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * cp)))
            idxs = order[s * bs : (s + 1) * bs]
            np.copyto(sp_b, ds["sp"][idxs])
            np.copyto(gl_b, gl_src[idxs])
            np.copyto(val_b, ds["val"][idxs])
            pol_b.fill(0.0)
            mask_b.fill(False)
            for i, pi in enumerate(idxs):
                p0, p1 = int(off[pi]), int(off[pi + 1])
                acts_i = act[p0:p1].astype(np.int64)
                pol_b[i, acts_i] = prob[p0:p1]
                mask_b[i, acts_i] = True
            pl, vl, ac = step_fn(
                mx.array(sp_b), mx.array(gl_b), mx.array(pol_b), mx.array(mask_b), mx.array(val_b),
                mx.array(lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, ac, model.state, optimizer.state)
            pl_s += float(pl.item())
            vl_s += float(vl.item())
            ac_s += float(ac.item())
        last_pol = pl_s / steps_per_ep
        last_val = vl_s / steps_per_ep
        last_acc = 100.0 * ac_s / steps_per_ep
        print(f"  [{name} Ep {ep}/{epochs}] pol={last_pol:.4f} val={last_val:.4f} top1={last_acc:.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)

    save_mlx_as_pt(model, cfg, 0, out_path)
    return model, {
        "params": params,
        "eff_layers": eff_l,
        "fixed_k": fixed_k,
        "train_sec": round(time.perf_counter() - t0, 1),
        "pol_loss": round(last_pol, 4),
        "val_loss": round(last_val, 4),
        "top1_pct": round(last_acc, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=800_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=20260)
    p.add_argument("--eval-pairs", type=int, default=500)
    p.add_argument("--out-dir", default="runs/s5_pro_dual_distill")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    t_all = time.perf_counter()

    print("[S5-Pro] Loading dual teachers...", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/best.pt")
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3

    print(f"[S5-Pro] Collecting {args.positions:,} shared dual-teacher positions (seed={args.seed})...", flush=True)
    ds = collect_dual_teacher_dataset(r_v4, r_v3, args.positions, seed=args.seed)

    # Load baselines
    m_old, c_old, _ = load_pt_into_mlx("runs/m1max_s5_g7_killer_v2/rl_pure_k3/latest.pt")
    r_old = MlxInferenceRunner(c_old, use_fp16=True); r_old.sync_from(m_old); del m_old
    m_sft, c_sft, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/sft_init.pt")
    r_sft = MlxInferenceRunner(c_sft, use_fp16=True); r_sft.sync_from(m_sft); del m_sft

    rows: list[dict[str, Any]] = []
    for name, cfg, fixed_k, lr in build_s5_pro_tiers():
        ckpt = out_dir / f"{name}.pt"
        s_model, info = train_fixed_k_nodraw(
            name, cfg, fixed_k, lr, ds,
            epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed + 13, out_path=ckpt,
        )
        r_s = MlxInferenceRunner(cfg, use_fp16=True)
        r_s.sync_from(s_model)

        e_old = _pit_runners_pure(r_s, cfg, fixed_k, r_old, c_old, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_sft = _pit_runners_pure(r_s, cfg, fixed_k, r_sft, c_sft, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_v3 = _pit_runners_pure(r_s, cfg, fixed_k, r_v3, c_v3, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_g7 = _pit_runner_vs_g7(r_s, cfg, fixed_k, g7_temp=0.0, pairs=args.eval_pairs)

        row = {
            "tier": name,
            **info,
            "vs_old_s5_best": round(e_old["elo"], 1),
            "old_wld": f"{int(e_old['w'])}/{int(e_old['l'])}/{int(e_old['d'])}",
            "vs_sft_init": round(e_sft["elo"], 1),
            "vs_v3": round(e_v3["elo"], 1),
            "vs_g7_sharp": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name}] vs_oldS5={row['vs_old_s5_best']:+.1f} ({row['old_wld']}) | "
            f"vs_sft={row['vs_sft_init']:+.1f} | vs_v3={row['vs_v3']:+.1f} | "
            f"vs_G7={row['vs_g7_sharp']:+.1f} ({row['g7_wld']})",
            flush=True,
        )
        del s_model, r_s
        gc.collect()
        mx.clear_cache()

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[S5-Pro] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
