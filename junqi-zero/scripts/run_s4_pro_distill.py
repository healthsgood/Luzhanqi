"""Dual-Grandmaster Ensemble Distillation for S4-Pro (<= 61K params).

Compares 3 architectures on the EXACT SAME large on-policy dataset labeled by the
50/50 ensemble of `v4_pg12` (1.99 MB Looped-Transformer) + `g7_pg23_auto` (3.44 MB 8L Transformer):
  1. S4_base_dual  (60,789 params, 79.2% trunk)  -- control: measures pure dual-teacher + data gain
  2. S4_Pro_Wide   (59,809 params, 95.9% trunk)  -- slimmed val head, widened SwiGLU ffn_mult=3.5 (1+1xK+1)
  3. S4_Pro_Deep   (58,685 params, 97.0% trunk)  -- slimmed val head, full 8 layers at K=3 (1+2xK+1, p=16)

All 3 use 100% fused MSL Attention + AdaLN kernels (d=32, H=2, head_dim=16).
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

from junqi_zero import _core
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
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def build_s4_pro_tiers(loop_choices: list[int]) -> list[tuple[str, ModelConfig, float]]:
    max_l = max(8, max(loop_choices))
    common = dict(
        arch="looped_transformer",
        channels=32,
        num_blocks=4,
        num_heads=2,
        default_loops=3,
        max_loops=max_l,
        enable_mutual_draw=True,
        global_features=GLOBAL_FEATURES_V4,
    )
    return [
        (
            "S4_base_dual",
            ModelConfig(
                num_prelude=1, num_loop_blocks=1, num_postlude=1,
                ffn_mult=2.5, policy_embed_dim=12, global_hidden=24,
                val_node_dim=6, val_fc_hidden=32,
                **common,
            ),
            2.8e-3,
        ),
        (
            "S4_Pro_Wide",
            ModelConfig(
                num_prelude=1, num_loop_blocks=1, num_postlude=1,
                ffn_mult=3.5, policy_embed_dim=12, global_hidden=24,
                val_node_dim=2, val_fc_hidden=16,
                **common,
            ),
            2.8e-3,
        ),
        (
            "S4_Pro_Deep",
            ModelConfig(
                num_prelude=1, num_loop_blocks=2, num_postlude=1,
                ffn_mult=2.5, policy_embed_dim=16, global_hidden=16,
                val_node_dim=2, val_fc_hidden=12,
                **common,
            ),
            2.6e-3,
        ),
    ]


def collect_dual_teacher_dataset(
    t_v4: MlxInferenceRunner,
    t_v3: MlxInferenceRunner,
    target_positions: int,
    seed: int = 20260,
    parallel_games: int = 256,
    max_total_steps: int = 400,
    sample_temp: float = 0.85,
) -> dict[str, np.ndarray]:
    """Generate diverse games playing v4_pg12 vs g7_pg23_auto and label every state with 50/50 ensemble soft targets."""
    env = _core.PgEnvBatch(
        parallel_games,
        seed=seed,
        max_total_steps=max_total_steps,
        mutual_draw=True,
    )
    sp_chunks: list[np.ndarray] = []
    gl_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    prob_chunks: list[np.ndarray] = []
    off_list: list[np.ndarray] = []
    off_cursor = 0
    total_pos = 0
    t0 = time.perf_counter()
    batch_idx = 0
    ply = 0
    global_step = 0

    while total_pos < target_positions:
        active = env.active_indices()
        if not active:
            batch_idx += 1
            ply = 0
            env = _core.PgEnvBatch(
                parallel_games,
                seed=seed + batch_idx * 997,
                max_total_steps=max_total_steps,
                mutual_draw=True,
            )
            active = env.active_indices()
        n = len(active)
        sp_b, gl_b, off_b, act_b = env.encode_batch(active)
        sp_np = np.frombuffer(sp_b, dtype=np.float32).reshape(n, SPATIAL_CHANNELS, NODE_COUNT).copy()
        gl_np = np.frombuffer(gl_b, dtype=np.float32).reshape(n, GLOBAL_FEATURES_V4).copy()
        # Mask mutual draw >= 3600 so ensemble targets are pure board tactics!
        gl_np[:, 32:35] = 0.0
        off_np = np.frombuffer(off_b, dtype=np.uint32)
        act_np = np.frombuffer(act_b, dtype=np.uint16)

        sp_mx = mx.array(sp_np)
        gl_v4_mx = mx.array(gl_np)
        gl_v3_mx = mx.array(gl_np[:, :GLOBAL_FEATURES])
        lg_v4, vl_v4 = t_v4.forward_with_loops(sp_mx, gl_v4_mx, 3)
        lg_v3, vl_v3 = t_v3.forward_with_loops(sp_mx, gl_v3_mx, None)
        mx.eval(lg_v4, vl_v4, lg_v3, vl_v3)

        l4 = np.asarray(lg_v4, dtype=np.float32)[:, :ACTION_SPACE]
        l3 = np.asarray(lg_v3, dtype=np.float32)[:, :ACTION_SPACE]
        v_ens = 0.5 * (np.asarray(vl_v4, dtype=np.float32) + np.asarray(vl_v3, dtype=np.float32))
        l_ens = 0.5 * (l4 + l3)

        # Build compact CSR probability targets strictly over legal board actions (< 3600)
        new_offs = np.empty((n,), dtype=np.int64)
        acts_keep: list[np.ndarray] = []
        probs_keep: list[np.ndarray] = []
        step_logits = np.full((n, ACTION_SPACE + 3), -1e9, dtype=np.float32)
        for i in range(n):
            p0, p1 = int(off_np[i]), int(off_np[i + 1])
            sub_a = act_np[p0:p1]
            sub_a = sub_a[sub_a < ACTION_SPACE]
            if sub_a.size == 0:
                sub_a = np.array([0], dtype=np.int32)
            # Softmax of each teacher separately then average probabilities (better calibration than logit avg!)
            s4 = l4[i, sub_a]; s4 = s4 - s4.max(); p4 = np.exp(s4); p4 /= max(1e-12, float(p4.sum()))
            s3 = l3[i, sub_a]; s3 = s3 - s3.max(); p3 = np.exp(s3); p3 /= max(1e-12, float(p3.sum()))
            p_ens = (0.5 * (p4 + p3)).astype(np.float32)
            p_ens /= max(1e-12, float(p_ens.sum()))
            acts_keep.append(sub_a.astype(np.uint16))
            probs_keep.append(p_ens)
            off_cursor += int(sub_a.size)
            new_offs[i] = off_cursor
            step_logits[i, sub_a] = l_ens[i, sub_a]

        if ply >= 2:
            sp_chunks.append(sp_np)
            gl_chunks.append(gl_np)
            val_chunks.append(v_ens.astype(np.float32))
            act_chunks.append(np.concatenate(acts_keep))
            prob_chunks.append(np.concatenate(probs_keep))
            off_list.append(new_offs)
            total_pos += n
        else:
            off_cursor -= sum(int(a.size) for a in acts_keep)

        # Advance games using ensemble logits with mild exploration temperature
        temp = 1.25 if ply < 8 else sample_temp
        f_offs = np.empty((n + 1,), dtype=np.uint32)
        f_offs[0] = 0
        f_chunks: list[np.ndarray] = []
        for idx_in, sa in enumerate(acts_keep):
            f_chunks.append(sa)
            f_offs[idx_in + 1] = f_offs[idx_in] + sa.size
        f_acts = np.concatenate(f_chunks, axis=0) if f_chunks else np.zeros((0,), dtype=np.uint16)
        env.sample_and_step(active, step_logits.tobytes(), ACTION_SPACE + 3, f_offs.tobytes(), f_acts.tobytes(), temp)
        ply += 1
        global_step += 1
        if global_step % 40 == 0 or total_pos >= target_positions:
            elapsed = time.perf_counter() - t0
            print(
                f"  [Dual Collect] batch={batch_idx} ply={ply:3d} | pos={total_pos:,}/{target_positions:,} | "
                f"{total_pos/max(1e-3,elapsed):,.0f} pos/s | {elapsed:.1f}s",
                flush=True,
            )

    off_all = np.concatenate([np.array([0], dtype=np.int64), *off_list])
    return {
        "sp": np.concatenate(sp_chunks, axis=0)[:target_positions],
        "gl": np.concatenate(gl_chunks, axis=0)[:target_positions],
        "val": np.concatenate(val_chunks, axis=0)[:target_positions],
        "off": off_all[: target_positions + 1],
        "act": np.concatenate(act_chunks, axis=0),
        "prob": np.concatenate(prob_chunks, axis=0),
    }


def train_student(
    name: str,
    cfg: ModelConfig,
    peak_lr: float,
    ds: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    loop_choices: list[int],
    seed: int,
    out_path: Path,
) -> tuple[MlxJunqiZeroNet, dict[str, float]]:
    mx.random.seed(seed)
    model = MlxJunqiZeroNet(cfg)
    mx.eval(model.parameters())
    params = count_mlx_parameters(model)
    optimizer = MlxHybridMuonAdamW(model, kind="muon", weight_decay=1e-4)
    compile_state = [model.state, optimizer.state]

    # Build one compiled step function per K for maximum speed
    step_fns = {}
    for k in loop_choices:
        def make_step(active_k: int):
            def loss_fn(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t):
                model.update(cast_mlx_params(fp32_params, mx.bfloat16))
                logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=active_k)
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

            return step_fn

        step_fns[k] = make_step(k)

    num_pos = ds["val"].shape[0]
    bs = batch_size
    steps_per_ep = num_pos // bs
    total_steps = steps_per_ep * epochs
    rng = np.random.default_rng(seed)
    order = np.arange(num_pos, dtype=np.int64)
    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES_V4), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)
    off = ds["off"]
    act = ds["act"]
    prob = ds["prob"]

    t0 = time.perf_counter()
    gstep = 0
    last_pol = last_val = last_acc = 0.0
    print(f"\n[{name}] Params={params:,} | {epochs} ep × {steps_per_ep} st | K={loop_choices} | peak_lr={peak_lr:.1e}", flush=True)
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
            np.copyto(gl_b, ds["gl"][idxs])
            np.copyto(val_b, ds["val"][idxs])
            pol_b.fill(0.0)
            mask_b.fill(False)
            for i, pi in enumerate(idxs):
                p0, p1 = int(off[pi]), int(off[pi + 1])
                acts_i = act[p0:p1].astype(np.int64)
                pol_b[i, acts_i] = prob[p0:p1]
                mask_b[i, acts_i] = True
            k = loop_choices[(gstep - 1) % len(loop_choices)]
            pl, vl, ac = step_fns[k](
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
        "train_sec": round(time.perf_counter() - t0, 1),
        "pol_loss": round(last_pol, 4),
        "val_loss": round(last_val, 4),
        "top1_pct": round(last_acc, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v4-teacher", default="runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    p.add_argument("--v3-teacher", default="runs/m1max_g7_nomcts/best.pt")
    p.add_argument("--old-s4", default="runs/scaling_distill_pg23/S4_d32_61K.pt")
    p.add_argument("--s4-rl5", default="runs/m3max_s4_61k_rl5_pure_k3/ckpt_0500.pt")
    p.add_argument("--out-dir", default="runs/s4_pro_dual_distill")
    p.add_argument("--positions", type=int, default=900_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--loop-choices", default="1,2,3,4")
    p.add_argument("--eval-pairs", type=int, default=250)  # 500 paired games each
    p.add_argument("--seed", type=int, default=20260)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    loop_choices = [int(x) for x in args.loop_choices.split(",") if x.strip()]

    print(f"[S4-Pro] Loading dual teachers: v4={args.v4_teacher} | v3={args.v3_teacher}", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx(args.v4_teacher)
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx(args.v3_teacher)
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3

    print(f"[S4-Pro] Collecting {args.positions:,} ensemble positions...", flush=True)
    ds = collect_dual_teacher_dataset(r_v4, r_v3, args.positions, seed=args.seed)

    # Load comparison baselines
    m_old, c_old, _ = load_pt_into_mlx(args.old_s4)
    r_old = MlxInferenceRunner(c_old, use_fp16=True); r_old.sync_from(m_old); del m_old
    m_rl5, c_rl5, _ = load_pt_into_mlx(args.s4_rl5)
    r_rl5 = MlxInferenceRunner(c_rl5, use_fp16=True); r_rl5.sync_from(m_rl5); del m_rl5

    rows: list[dict[str, Any]] = []
    for name, cfg, lr in build_s4_pro_tiers(loop_choices):
        ckpt_path = out_dir / f"{name}.pt"
        s_model, info = train_student(
            name, cfg, lr, ds, args.epochs, args.batch_size, loop_choices, args.seed + 7, ckpt_path
        )
        r_s = MlxInferenceRunner(cfg, use_fp16=True)
        r_s.sync_from(s_model)

        e_v4 = _pit_runners_pure(r_s, cfg, 3, r_v4, c_v4, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_v3 = _pit_runners_pure(r_s, cfg, 3, r_v3, c_v3, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_old = _pit_runners_pure(r_s, cfg, 3, r_old, c_old, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_rl5 = _pit_runners_pure(r_s, cfg, 3, r_rl5, c_rl5, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_g7 = _pit_runner_vs_g7(r_s, cfg, 3, g7_temp=0.0, pairs=args.eval_pairs)

        row = {
            "tier": name,
            **info,
            "vs_v4_k3": round(e_v4["elo"], 1),
            "vs_v3": round(e_v3["elo"], 1),
            "vs_old_s4_distill": round(e_old["elo"], 1),
            "vs_s4_rl5_0500": round(e_rl5["elo"], 1),
            "vs_g7_sharp": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name}] vs_v4={row['vs_v4_k3']:+.1f} | vs_v3={row['vs_v3']:+.1f} | "
            f"vs_old_S4={row['vs_old_s4_distill']:+.1f} | vs_RL5={row['vs_s4_rl5_0500']:+.1f} | "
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
    print(f"\n[S4-Pro] Done! Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
