"""3-Teacher Orthogonal Ensemble Distillation for S5Pro_d32_wide_L8 (21,041 params, NO draw_head).

Adds `rl_zero_s5.pt` (iter=2300, 1.72M, 100% pure zero-prior RL from scratch — ZERO G7 heritage!)
as a 3rd orthogonal teacher alongside `v4_pg12` (1.99 MB Looped) and `g7_pg23_auto` (3.44 MB 8L).

Compares on ONE shared 800K-position dataset (seed=20260):
  - Baseline: existing 2-teacher `S5Pro_d32_wide_L8.pt` (0.50 v4 + 0.50 v3)
  - Tri_Equal:    0.333 v4 + 0.333 v3 + 0.333 rl_zero_s5
  - Tri_Weighted: 0.42  v4 + 0.38  v3 + 0.20  rl_zero_s5
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s5_pro_distill import train_fixed_k_nodraw

from junqi_zero import _core
from junqi_zero.eval_v4 import _pit_runner_vs_g7, _pit_runners_pure
from junqi_zero.mlx_model import load_pt_into_mlx
from junqi_zero.mlx_train import MlxInferenceRunner
from junqi_zero.model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def make_cfg() -> ModelConfig:
    return ModelConfig(
        arch="looped_transformer",
        channels=32, num_blocks=1, num_heads=2, ffn_mult=3.5,
        num_prelude=0, num_loop_blocks=1, num_postlude=0,
        policy_embed_dim=16, global_hidden=8,
        val_node_dim=1, val_fc_hidden=6,
        default_loops=8, max_loops=12,
        enable_mutual_draw=False, global_features=GLOBAL_FEATURES,
    )


def collect_tri_teacher_dataset(
    t_v4: MlxInferenceRunner,
    t_v3: MlxInferenceRunner,
    t_z5: MlxInferenceRunner,
    target_positions: int,
    seed: int = 20260,
    parallel_games: int = 256,
    max_total_steps: int = 400,
    sample_temp: float = 0.85,
) -> dict[str, np.ndarray]:
    env = _core.PgEnvBatch(parallel_games, seed=seed, max_total_steps=max_total_steps, mutual_draw=True)
    sp_chunks: list[np.ndarray] = []
    gl_chunks: list[np.ndarray] = []
    val_eq_chunks: list[np.ndarray] = []
    val_wt_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    prob_eq_chunks: list[np.ndarray] = []
    prob_wt_chunks: list[np.ndarray] = []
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
            env = _core.PgEnvBatch(parallel_games, seed=seed + batch_idx * 997, max_total_steps=max_total_steps, mutual_draw=True)
            active = env.active_indices()
        n = len(active)
        sp_b, gl_b, off_b, act_b = env.encode_batch(active)
        sp_np = np.frombuffer(sp_b, dtype=np.float32).reshape(n, SPATIAL_CHANNELS, NODE_COUNT).copy()
        gl_np = np.frombuffer(gl_b, dtype=np.float32).reshape(n, GLOBAL_FEATURES_V4).copy()
        gl_np[:, 32:35] = 0.0
        off_np = np.frombuffer(off_b, dtype=np.uint32)
        act_np = np.frombuffer(act_b, dtype=np.uint16)

        sp_mx = mx.array(sp_np)
        gl_v4_mx = mx.array(gl_np)
        gl_v3_mx = mx.array(gl_np[:, :GLOBAL_FEATURES])
        lg_v4, vl_v4 = t_v4.forward_with_loops(sp_mx, gl_v4_mx, 3)
        lg_v3, vl_v3 = t_v3.forward_with_loops(sp_mx, gl_v3_mx, None)
        lg_z5, vl_z5 = t_z5.forward_with_loops(sp_mx, gl_v3_mx, None)
        mx.eval(lg_v4, vl_v4, lg_v3, vl_v3, lg_z5, vl_z5)

        l4 = np.asarray(lg_v4, dtype=np.float32)[:, :ACTION_SPACE]
        l3 = np.asarray(lg_v3, dtype=np.float32)[:, :ACTION_SPACE]
        lz = np.asarray(lg_z5, dtype=np.float32)[:, :ACTION_SPACE]
        v4 = np.asarray(vl_v4, dtype=np.float32)
        v3 = np.asarray(vl_v3, dtype=np.float32)
        vz = np.asarray(vl_z5, dtype=np.float32)
        v_eq = ((v4 + v3 + vz) / 3.0).astype(np.float32)
        v_wt = (0.42 * v4 + 0.38 * v3 + 0.20 * vz).astype(np.float32)
        l_step = 0.42 * l4 + 0.38 * l3 + 0.20 * lz

        new_offs = np.empty((n,), dtype=np.int64)
        acts_keep: list[np.ndarray] = []
        peq_keep: list[np.ndarray] = []
        pwt_keep: list[np.ndarray] = []
        step_logits = np.full((n, ACTION_SPACE + 3), -1e9, dtype=np.float32)
        for i in range(n):
            p0, p1 = int(off_np[i]), int(off_np[i + 1])
            sub_a = act_np[p0:p1]
            sub_a = sub_a[sub_a < ACTION_SPACE]
            if sub_a.size == 0:
                sub_a = np.array([0], dtype=np.uint16)
            s4 = l4[i, sub_a]; s4 = s4 - s4.max(); p4 = np.exp(s4); p4 /= max(1e-12, float(p4.sum()))
            s3 = l3[i, sub_a]; s3 = s3 - s3.max(); p3 = np.exp(s3); p3 /= max(1e-12, float(p3.sum()))
            sz = lz[i, sub_a]; sz = sz - sz.max(); pz = np.exp(sz); pz /= max(1e-12, float(pz.sum()))
            peq = ((p4 + p3 + pz) / 3.0).astype(np.float32); peq /= max(1e-12, float(peq.sum()))
            pwt = (0.42 * p4 + 0.38 * p3 + 0.20 * pz).astype(np.float32); pwt /= max(1e-12, float(pwt.sum()))
            acts_keep.append(sub_a.astype(np.uint16))
            peq_keep.append(peq)
            pwt_keep.append(pwt)
            off_cursor += int(sub_a.size)
            new_offs[i] = off_cursor
            step_logits[i, sub_a] = l_step[i, sub_a]

        if ply >= 2:
            sp_chunks.append(sp_np)
            gl_chunks.append(gl_np)
            val_eq_chunks.append(v_eq)
            val_wt_chunks.append(v_wt)
            act_chunks.append(np.concatenate(acts_keep))
            prob_eq_chunks.append(np.concatenate(peq_keep))
            prob_wt_chunks.append(np.concatenate(pwt_keep))
            off_list.append(new_offs)
            total_pos += n
        else:
            off_cursor -= sum(int(a.size) for a in acts_keep)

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
                f"  [Tri Collect] batch={batch_idx} ply={ply:3d} | pos={total_pos:,}/{target_positions:,} | "
                f"{total_pos/max(1e-3,elapsed):,.0f} pos/s | {elapsed:.1f}s",
                flush=True,
            )

    off_all = np.concatenate([np.array([0], dtype=np.int64), *off_list])
    return {
        "sp": np.concatenate(sp_chunks, axis=0)[:target_positions],
        "gl": np.concatenate(gl_chunks, axis=0)[:target_positions],
        "val_eq": np.concatenate(val_eq_chunks, axis=0)[:target_positions],
        "val_wt": np.concatenate(val_wt_chunks, axis=0)[:target_positions],
        "off": off_all[: target_positions + 1],
        "act": np.concatenate(act_chunks, axis=0),
        "prob_eq": np.concatenate(prob_eq_chunks, axis=0),
        "prob_wt": np.concatenate(prob_wt_chunks, axis=0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=800_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=20260)
    p.add_argument("--eval-pairs", type=int, default=500)
    p.add_argument("--out-dir", default="runs/s5_tri_teacher")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    t_all = time.perf_counter()

    print("[Tri] Loading 3 teachers: v4_pg12 + g7_pg23_auto + rl_zero_s5...", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/best.pt")
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3
    m_z5, c_z5, _ = load_pt_into_mlx("runs/compare/rl_zero_s5.pt")
    r_z5 = MlxInferenceRunner(c_z5, use_fp16=True); r_z5.sync_from(m_z5); del m_z5

    print(f"[Tri] Collecting {args.positions:,} 3-teacher positions (seed={args.seed})...", flush=True)
    raw = collect_tri_teacher_dataset(r_v4, r_v3, r_z5, args.positions, seed=args.seed)

    cfg = make_cfg()
    trained: list[tuple[str, MlxInferenceRunner, dict[str, Any]]] = []

    # Load 2-teacher baseline for apples-to-apples re-eval on exact same seeds!
    m_2t, c_2t, _ = load_pt_into_mlx("runs/s5_pro_dual_distill/S5Pro_d32_wide_L8.pt")
    r_2t = MlxInferenceRunner(c_2t, use_fp16=True); r_2t.sync_from(m_2t); del m_2t
    trained.append(("Dual_50_50 (ref)", r_2t, {"params": 21041, "pol_loss": 1.8598, "val_loss": 0.0085, "top1_pct": 65.3, "train_sec": 0.0}))

    for name, val_key, prob_key in [
        ("Tri_Equal_33_33_33", "val_eq", "prob_eq"),
        ("Tri_Weighted_42_38_20", "val_wt", "prob_wt"),
    ]:
        ds_view = {
            "sp": raw["sp"],
            "gl": raw["gl"],
            "val": raw[val_key],
            "off": raw["off"],
            "act": raw["act"],
            "prob": raw[prob_key],
        }
        ckpt = out_dir / f"{name}.pt"
        s_model, info = train_fixed_k_nodraw(
            name, cfg, 8, 2.8e-3, ds_view,
            epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed + 13, out_path=ckpt,
        )
        r_s = MlxInferenceRunner(cfg, use_fp16=True); r_s.sync_from(s_model); del s_model
        trained.append((name, r_s, info))
        mx.clear_cache()

    del raw
    gc.collect()

    rows: list[dict[str, Any]] = []
    for name, r_s, info in trained:
        e_v4 = _pit_runners_pure(r_s, cfg, 8, r_v4, c_v4, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_v3 = _pit_runners_pure(r_s, cfg, 8, r_v3, c_v3, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_z5 = _pit_runners_pure(r_s, cfg, 8, r_z5, c_z5, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_g7 = _pit_runner_vs_g7(r_s, cfg, 8, g7_temp=0.0, pairs=args.eval_pairs)
        row = {
            "variant": name,
            "pol_loss": info["pol_loss"],
            "val_loss": info["val_loss"],
            "top1_pct": info["top1_pct"],
            "vs_v4_1000g": round(e_v4["elo"], 1),
            "vs_v3_1000g": round(e_v3["elo"], 1),
            "vs_rlzero5_1000g": round(e_z5["elo"], 1),
            "vs_g7_1000g": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name:21s}] vs_v4={row['vs_v4_1000g']:+.1f} | vs_v3={row['vs_v3_1000g']:+.1f} | "
            f"vs_rlz5={row['vs_rlzero5_1000g']:+.1f} | vs_G7={row['vs_g7_1000g']:+.1f} ({row['g7_wld']})",
            flush=True,
        )

    print("\n=== Direct Head-to-Head vs Dual_50_50 (2,000 paired games, 1σ ≈ ±8 ELO) ===", flush=True)
    for name, r_s, _ in trained[1:]:
        res = _pit_runners_pure(r_s, cfg, 8, r_2t, cfg, 8, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        print(
            f"  {name} vs Dual_50_50: W={res['w']} L={res['l']} D={res['d']} | "
            f"Score={100*res['score']:.1f}% | ELO={res['elo']:+.1f}",
            flush=True,
        )

    # Also compare Tri_Weighted vs Tri_Equal directly (2,000g)
    r_eq, r_wt = trained[1][1], trained[2][1]
    res_ew = _pit_runners_pure(r_wt, cfg, 8, r_eq, cfg, 8, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
    print(
        f"  Tri_Weighted vs Tri_Equal: W={res_ew['w']} L={res_ew['l']} D={res_ew['d']} | "
        f"Score={100*res_ew['score']:.1f}% | ELO={res_ew['elo']:+.1f}",
        flush=True,
    )

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[Tri] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
