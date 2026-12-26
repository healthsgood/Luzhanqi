"""Controlled L10 & Multi-Teacher Ensemble Experiment for S5Pro_d32_wide (21,041 params, NO draw_head).

Uses ONE shared 800K-position dataset rolled out strictly by `0.50 v4_pg12 + 0.50 g7_pg23_auto`
(zero rollout-distribution confounding!) and labels every state with ALL 5 teachers:
  1. v4_pg12                (0.98M, Looped G7-lineage)
  2. g7_pg23_auto           (1.72M, 8L G7-lineage)
  3. rl2_g7mix/ckpt_0100    (58.7K, S4-Pro hybrid G7+RL, +559 vs G7!)
  4. m3max_rl_zero_s6       (1.72M, pure RL from scratch, iter=2500)
  5. m3max_tf_v3_pg4_fix    (1.72M, 50h+ MCTS lineage, iter=3007)

Compares 3 controlled S5Pro_d32_wide_L10 models + existing Dual_L8 reference:
  - Dual_L10:           0.50 v4 + 0.50 v3
  - Tri_Strong_L10:     0.42 v4 + 0.38 v3 + 0.20 rl2_ckpt0100
  - Quad_Bloodline_L10: 0.44 v4 + 0.38 v3 + 0.10 rl_zero_s6 + 0.08 tf_v3_pg4_fix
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


def make_cfg(loops: int) -> ModelConfig:
    return ModelConfig(
        arch="looped_transformer",
        channels=32, num_blocks=1, num_heads=2, ffn_mult=3.5,
        num_prelude=0, num_loop_blocks=1, num_postlude=0,
        policy_embed_dim=16, global_hidden=8,
        val_node_dim=1, val_fc_hidden=6,
        default_loops=loops, max_loops=12,
        enable_mutual_draw=False, global_features=GLOBAL_FEATURES,
    )


def _softmax_rows(logits: np.ndarray, sub_a: np.ndarray) -> np.ndarray:
    s = logits[sub_a]
    s = s - s.max()
    p = np.exp(s)
    p /= max(1e-12, float(p.sum()))
    return p


def collect_five_teacher_dataset(
    t_v4: MlxInferenceRunner,
    t_v3: MlxInferenceRunner,
    t_s4: MlxInferenceRunner,
    t_s6: MlxInferenceRunner,
    t_mcts: MlxInferenceRunner,
    target_positions: int,
    seed: int = 20260,
    parallel_games: int = 256,
    max_total_steps: int = 400,
    sample_temp: float = 0.85,
) -> dict[str, np.ndarray]:
    env = _core.PgEnvBatch(parallel_games, seed=seed, max_total_steps=max_total_steps, mutual_draw=True)
    sp_chunks: list[np.ndarray] = []
    gl_chunks: list[np.ndarray] = []
    v_dual_c, v_tri_c, v_quad_c = [], [], []
    p_dual_c, p_tri_c, p_quad_c = [], [], []
    act_chunks: list[np.ndarray] = []
    off_list: list[np.ndarray] = []
    off_cursor = 0
    total_pos = 0
    t0 = time.perf_counter()
    batch_idx = 0
    ply = 0
    gstep = 0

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
        lg_s4, vl_s4 = t_s4.forward_with_loops(sp_mx, gl_v4_mx, 3)
        lg_s6, vl_s6 = t_s6.forward_with_loops(sp_mx, gl_v3_mx, None)
        lg_mc, vl_mc = t_mcts.forward_with_loops(sp_mx, gl_v3_mx, None)
        mx.eval(lg_v4, vl_v4, lg_v3, vl_v3, lg_s4, vl_s4, lg_s6, vl_s6, lg_mc, vl_mc)

        l4 = np.asarray(lg_v4, dtype=np.float32)[:, :ACTION_SPACE]
        l3 = np.asarray(lg_v3, dtype=np.float32)[:, :ACTION_SPACE]
        ls4 = np.asarray(lg_s4, dtype=np.float32)[:, :ACTION_SPACE]
        ls6 = np.asarray(lg_s6, dtype=np.float32)[:, :ACTION_SPACE]
        lmc = np.asarray(lg_mc, dtype=np.float32)[:, :ACTION_SPACE]

        v4 = np.asarray(vl_v4, dtype=np.float32)
        v3 = np.asarray(vl_v3, dtype=np.float32)
        vs4 = np.asarray(vl_s4, dtype=np.float32)
        vs6 = np.asarray(vl_s6, dtype=np.float32)
        vmc = np.asarray(vl_mc, dtype=np.float32)

        # Rollout strictly controlled by Dual 50/50 grandmasters!
        l_roll = 0.50 * l4 + 0.50 * l3
        v_dual = (0.50 * v4 + 0.50 * v3).astype(np.float32)
        v_tri = (0.42 * v4 + 0.38 * v3 + 0.20 * vs4).astype(np.float32)
        v_quad = (0.44 * v4 + 0.38 * v3 + 0.10 * vs6 + 0.08 * vmc).astype(np.float32)

        new_offs = np.empty((n,), dtype=np.int64)
        acts_keep = []
        pd_keep, pt_keep, pq_keep = [], [], []
        step_logits = np.full((n, ACTION_SPACE + 3), -1e9, dtype=np.float32)
        for i in range(n):
            p0, p1 = int(off_np[i]), int(off_np[i + 1])
            sub_a = act_np[p0:p1]
            sub_a = sub_a[sub_a < ACTION_SPACE]
            if sub_a.size == 0:
                sub_a = np.array([0], dtype=np.uint16)
            p4 = _softmax_rows(l4[i], sub_a)
            p3 = _softmax_rows(l3[i], sub_a)
            ps4 = _softmax_rows(ls4[i], sub_a)
            ps6 = _softmax_rows(ls6[i], sub_a)
            pmc = _softmax_rows(lmc[i], sub_a)

            pd = (0.50 * p4 + 0.50 * p3).astype(np.float32); pd /= max(1e-12, float(pd.sum()))
            pt = (0.42 * p4 + 0.38 * p3 + 0.20 * ps4).astype(np.float32); pt /= max(1e-12, float(pt.sum()))
            pq = (0.44 * p4 + 0.38 * p3 + 0.10 * ps6 + 0.08 * pmc).astype(np.float32); pq /= max(1e-12, float(pq.sum()))

            acts_keep.append(sub_a.astype(np.uint16))
            pd_keep.append(pd)
            pt_keep.append(pt)
            pq_keep.append(pq)
            off_cursor += int(sub_a.size)
            new_offs[i] = off_cursor
            step_logits[i, sub_a] = l_roll[i, sub_a]

        if ply >= 2:
            sp_chunks.append(sp_np)
            gl_chunks.append(gl_np)
            v_dual_c.append(v_dual); v_tri_c.append(v_tri); v_quad_c.append(v_quad)
            p_dual_c.append(np.concatenate(pd_keep))
            p_tri_c.append(np.concatenate(pt_keep))
            p_quad_c.append(np.concatenate(pq_keep))
            act_chunks.append(np.concatenate(acts_keep))
            off_list.append(new_offs)
            total_pos += n
        else:
            off_cursor -= sum(int(a.size) for a in acts_keep)

        temp = 1.25 if ply < 8 else sample_temp
        f_offs = np.empty((n + 1,), dtype=np.uint32)
        f_offs[0] = 0
        f_chunks = []
        for idx_in, sa in enumerate(acts_keep):
            f_chunks.append(sa)
            f_offs[idx_in + 1] = f_offs[idx_in] + sa.size
        f_acts = np.concatenate(f_chunks, axis=0) if f_chunks else np.zeros((0,), dtype=np.uint16)
        env.sample_and_step(active, step_logits.tobytes(), ACTION_SPACE + 3, f_offs.tobytes(), f_acts.tobytes(), temp)
        ply += 1
        gstep += 1
        if gstep % 40 == 0 or total_pos >= target_positions:
            elapsed = time.perf_counter() - t0
            print(
                f"  [5T Collect] batch={batch_idx} ply={ply:3d} | pos={total_pos:,}/{target_positions:,} | "
                f"{total_pos/max(1e-3,elapsed):,.0f} pos/s | {elapsed:.1f}s",
                flush=True,
            )

    off_all = np.concatenate([np.array([0], dtype=np.int64), *off_list])
    return {
        "sp": np.concatenate(sp_chunks, axis=0)[:target_positions],
        "gl": np.concatenate(gl_chunks, axis=0)[:target_positions],
        "off": off_all[: target_positions + 1],
        "act": np.concatenate(act_chunks, axis=0),
        "v_dual": np.concatenate(v_dual_c, axis=0)[:target_positions],
        "v_tri": np.concatenate(v_tri_c, axis=0)[:target_positions],
        "v_quad": np.concatenate(v_quad_c, axis=0)[:target_positions],
        "p_dual": np.concatenate(p_dual_c, axis=0),
        "p_tri": np.concatenate(p_tri_c, axis=0),
        "p_quad": np.concatenate(p_quad_c, axis=0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=800_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=20260)
    p.add_argument("--eval-pairs", type=int, default=500)
    p.add_argument("--out-dir", default="runs/s5_l10_ensembles")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    t_all = time.perf_counter()

    print("[5T] Loading 5 teachers...", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/best.pt")
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3
    m_s4, c_s4, _ = load_pt_into_mlx("runs/m3max_s4_pro_deep_rl2_g7mix/ckpt_0100.pt")
    r_s4 = MlxInferenceRunner(c_s4, use_fp16=True); r_s4.sync_from(m_s4); del m_s4
    m_s6, c_s6, _ = load_pt_into_mlx("runs/m3max_rl_zero_s6/latest.pt")
    r_s6 = MlxInferenceRunner(c_s6, use_fp16=True); r_s6.sync_from(m_s6); del m_s6
    m_mc, c_mc, _ = load_pt_into_mlx("runs/m3max_tf_v3_pg4_fix/latest.pt")
    r_mc = MlxInferenceRunner(c_mc, use_fp16=True); r_mc.sync_from(m_mc); del m_mc

    print("\n=== Teacher Baseline Strengths vs g7_pg23_auto (500 paired games) ===", flush=True)
    for tname, tr, tc in [("rl_zero_s6 (iter=2500)", r_s6, c_s6), ("tf_v3_pg4_fix (MCTS 50h)", r_mc, c_mc)]:
        res = _pit_runners_pure(tr, tc, None, r_v3, c_v3, None, pairs=250, mutual_draw=False, anti_rep_penalty=0.1)
        print(f"  {tname:26s} vs g7_pg23_auto: W={res['w']} L={res['l']} D={res['d']} | Score={100*res['score']:.1f}% | ELO={res['elo']:+.1f}", flush=True)

    print(f"\n[5T] Collecting {args.positions:,} shared Dual-rollout positions labeled by all 5 teachers...", flush=True)
    raw = collect_five_teacher_dataset(r_v4, r_v3, r_s4, r_s6, r_mc, args.positions, seed=args.seed)

    cfg_l10 = make_cfg(10)
    cfg_l8 = make_cfg(8)
    m_l8, c_l8, _ = load_pt_into_mlx("runs/s5_pro_dual_distill/S5Pro_d32_wide_L8.pt")
    r_l8 = MlxInferenceRunner(c_l8, use_fp16=True); r_l8.sync_from(m_l8); del m_l8

    runners: dict[str, tuple[MlxInferenceRunner, ModelConfig, int, dict[str, Any]]] = {
        "Dual_L8 (ref)": (r_l8, cfg_l8, 8, {"pol_loss": 1.8598, "val_loss": 0.0085, "top1_pct": 65.3}),
    }

    for name, vk, pk in [
        ("Dual_L10", "v_dual", "p_dual"),
        ("Tri_Strong_L10", "v_tri", "p_tri"),
        ("Quad_Bloodline_L10", "v_quad", "p_quad"),
    ]:
        ds_view = {
            "sp": raw["sp"],
            "gl": raw["gl"],
            "off": raw["off"],
            "act": raw["act"],
            "val": raw[vk],
            "prob": raw[pk],
        }
        ckpt = out_dir / f"{name}.pt"
        s_model, info = train_fixed_k_nodraw(
            name, cfg_l10, 10, 2.6e-3, ds_view,
            epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed + 13, out_path=ckpt,
        )
        r_s = MlxInferenceRunner(cfg_l10, use_fp16=True); r_s.sync_from(s_model); del s_model
        runners[name] = (r_s, cfg_l10, 10, info)
        mx.clear_cache()

    del raw
    gc.collect()

    print("\n=== External Benchmarks (1,000 paired games each) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for name, (r_s, c_s, k_s, info) in runners.items():
        e_v4 = _pit_runners_pure(r_s, c_s, k_s, r_v4, c_v4, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_v3 = _pit_runners_pure(r_s, c_s, k_s, r_v3, c_v3, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        e_g7 = _pit_runner_vs_g7(r_s, c_s, k_s, g7_temp=0.0, pairs=args.eval_pairs)
        row = {
            "variant": name,
            "k": k_s,
            "pol_loss": info["pol_loss"],
            "val_loss": info["val_loss"],
            "top1_pct": info["top1_pct"],
            "vs_v4_1000g": round(e_v4["elo"], 1),
            "vs_v3_1000g": round(e_v3["elo"], 1),
            "vs_g7_1000g": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name:18s}] vs_v4={row['vs_v4_1000g']:+.1f} | vs_v3={row['vs_v3_1000g']:+.1f} | "
            f"vs_G7={row['vs_g7_1000g']:+.1f} ({row['g7_wld']})",
            flush=True,
        )

    print("\n=== Direct Low-Noise Head-to-Head (2,000 paired games, 1σ ≈ ±8 ELO) ===", flush=True)
    h2h = [
        ("Dual_L10", "Dual_L8 (ref)"),
        ("Tri_Strong_L10", "Dual_L10"),
        ("Quad_Bloodline_L10", "Dual_L10"),
        ("Tri_Strong_L10", "Quad_Bloodline_L10"),
        ("Tri_Strong_L10", "Dual_L8 (ref)"),
        ("Quad_Bloodline_L10", "Dual_L8 (ref)"),
    ]
    h2h_rows = []
    for a, b in h2h:
        ra, ca, ka, _ = runners[a]
        rb, cb, kb, _ = runners[b]
        res = _pit_runners_pure(ra, ca, ka, rb, cb, kb, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        hrow = {"a": a, "b": b, "w": int(res["w"]), "l": int(res["l"]), "d": int(res["d"]), "score_pct": round(100.0 * res["score"], 1), "elo": round(res["elo"], 1)}
        h2h_rows.append(hrow)
        print(f"  {a:18s} vs {b:18s}: W={hrow['w']} L={hrow['l']} D={hrow['d']} | Score={hrow['score_pct']:.1f}% | ELO={hrow['elo']:+.1f}", flush=True)

    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (out_dir / "head_to_head.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(h2h_rows[0].keys())); w.writeheader(); w.writerows(h2h_rows)
    print(f"\n[5T] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
