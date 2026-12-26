"""Controlled Fixed-K vs Multi-K Distillation Ablation for S4_Pro_Deep (58,685 params).

Shares ONE 800,000-position dual-grandmaster ensemble dataset (v4_pg12 + g7_pg23_auto,
seed=20260) and trains/compares three identical 58,685-param S4_Pro_Deep models:
  1. Multi_K1234  (loop_choices=[1,2,3,4], reuses S4_Pro_Deep.pt if present; evals K=3,4)
  2. Fixed_K3     (loop_choices=[3],       100% dedicated to 8L)
  3. Fixed_K4     (loop_choices=[4],       100% dedicated to 10L)

Evaluates all models with 1,000 paired games (pairs=500, mutual_draw=False, anti_rep=0.1)
against v4_pg12, g7_pg23_auto, G7(sharp), and direct head-to-head matches.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s4_pro_distill import collect_dual_teacher_dataset, train_student

from junqi_zero.eval_v4 import _pit_runner_vs_g7, _pit_runners_pure
from junqi_zero.mlx_model import load_pt_into_mlx
from junqi_zero.mlx_train import MlxInferenceRunner
from junqi_zero.model import GLOBAL_FEATURES_V4, ModelConfig


def make_s4_pro_deep_cfg() -> ModelConfig:
    return ModelConfig(
        arch="looped_transformer",
        channels=32,
        num_blocks=4,
        num_heads=2,
        num_prelude=1,
        num_loop_blocks=2,
        num_postlude=1,
        ffn_mult=2.5,
        policy_embed_dim=16,
        global_hidden=16,
        val_node_dim=2,
        val_fc_hidden=12,
        default_loops=3,
        max_loops=8,
        enable_mutual_draw=True,
        global_features=GLOBAL_FEATURES_V4,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=800_000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--peak-lr", type=float, default=2.6e-3)
    p.add_argument("--seed", type=int, default=20260)
    p.add_argument("--eval-pairs", type=int, default=500)
    p.add_argument("--out-dir", default="runs/s4_fixed_k_ablation")
    p.add_argument("--retrain-multi", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    t_all = time.perf_counter()

    print("[Fixed-K Ablation] Loading dual teachers...", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/best.pt")
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3

    print(f"[Fixed-K Ablation] Collecting {args.positions:,} shared dual-teacher positions (seed={args.seed})...", flush=True)
    ds = collect_dual_teacher_dataset(r_v4, r_v3, args.positions, seed=args.seed)

    cfg = make_s4_pro_deep_cfg()
    variants: list[tuple[str, list[int], list[int], Path | None]] = [
        ("Multi_K1234", [1, 2, 3, 4], [3, 4], Path("runs/s4_pro_dual_distill/S4_Pro_Deep.pt") if not args.retrain_multi else None),
        ("Fixed_K3", [3], [3], None),
        ("Fixed_K4", [4], [4], None),
    ]

    trained: dict[str, tuple[Any, dict[str, Any]]] = {}
    for name, train_ks, _eval_ks, reuse_path in variants:
        ckpt = out_dir / f"{name}.pt"
        if reuse_path is not None and reuse_path.exists():
            print(f"\n[{name}] Reusing existing checkpoint -> {reuse_path}", flush=True)
            m, m_cfg, _ = load_pt_into_mlx(str(reuse_path))
            trained[name] = (
                m,
                {"params": 58685, "train_sec": 0.0, "pol_loss": -1.0, "val_loss": -1.0, "top1_pct": -1.0, "cfg": m_cfg, "ckpt": str(reuse_path)},
            )
            continue
        m, info = train_student(
            name,
            cfg,
            args.peak_lr,
            ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            loop_choices=train_ks,
            seed=args.seed + 7,
            out_path=ckpt,
        )
        trained[name] = (m, {**info, "cfg": cfg, "ckpt": str(ckpt)})
        mx.clear_cache()

    del ds
    gc.collect()

    # Build lightweight FP16 runners for evaluation
    runners: dict[str, tuple[MlxInferenceRunner, ModelConfig]] = {}
    for name, (m, info) in trained.items():
        r = MlxInferenceRunner(info["cfg"], use_fp16=True)
        r.sync_from(m)
        runners[name] = (r, info["cfg"])
    del trained
    gc.collect()
    mx.clear_cache()

    rows: list[dict[str, Any]] = []
    for name, train_ks, eval_ks, _reuse in variants:
        r_s, c_s = runners[name]
        # Read metrics from saved csv info if needed
        for k in eval_ks:
            eff_l = c_s.num_prelude + c_s.num_loop_blocks * k + c_s.num_postlude
            e_v4 = _pit_runners_pure(r_s, c_s, k, r_v4, c_v4, 3, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
            e_v3 = _pit_runners_pure(r_s, c_s, k, r_v3, c_v3, None, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
            e_g7 = _pit_runner_vs_g7(r_s, c_s, k, g7_temp=0.0, pairs=args.eval_pairs)
            row = {
                "variant": name,
                "train_ks": ",".join(map(str, train_ks)),
                "eval_k": k,
                "eff_layers": eff_l,
                "vs_v4_elo": round(e_v4["elo"], 1),
                "vs_v4_wld": f"{int(e_v4['w'])}/{int(e_v4['l'])}/{int(e_v4['d'])}",
                "vs_v3_elo": round(e_v3["elo"], 1),
                "vs_v3_wld": f"{int(e_v3['w'])}/{int(e_v3['l'])}/{int(e_v3['d'])}",
                "vs_g7_elo": round(e_g7["elo"], 1),
                "vs_g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
            }
            rows.append(row)
            print(
                f"  --> [{name} K={k} ({eff_l:2d}L)] vs_v4={row['vs_v4_elo']:+.1f} ({row['vs_v4_wld']}) | "
                f"vs_v3={row['vs_v3_elo']:+.1f} ({row['vs_v3_wld']}) | "
                f"vs_G7={row['vs_g7_elo']:+.1f} ({row['vs_g7_wld']})",
                flush=True,
            )

    print("\n=== Direct Head-to-Head (1,000 paired games) ===", flush=True)
    h2h_pairs = [
        ("Fixed_K3", 3, "Multi_K1234", 3),
        ("Fixed_K4", 4, "Multi_K1234", 4),
        ("Fixed_K4", 4, "Fixed_K3", 3),
        ("Fixed_K4", 4, "Multi_K1234", 3),
    ]
    h2h_rows: list[dict[str, Any]] = []
    for a_name, a_k, b_name, b_k in h2h_pairs:
        ra, ca = runners[a_name]
        rb, cb = runners[b_name]
        res = _pit_runners_pure(ra, ca, a_k, rb, cb, b_k, pairs=args.eval_pairs, mutual_draw=False, anti_rep_penalty=0.1)
        hrow = {
            "a": f"{a_name}(K={a_k})",
            "b": f"{b_name}(K={b_k})",
            "w": int(res["w"]),
            "l": int(res["l"]),
            "d": int(res["d"]),
            "score_pct": round(100.0 * res["score"], 1),
            "elo": round(res["elo"], 1),
        }
        h2h_rows.append(hrow)
        print(
            f"  {hrow['a']} vs {hrow['b']}: W={hrow['w']} L={hrow['l']} D={hrow['d']} | "
            f"Score={hrow['score_pct']:.1f}% | ELO={hrow['elo']:+.1f}",
            flush=True,
        )

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    h2h_path = out_dir / "head_to_head.csv"
    with h2h_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(h2h_rows[0].keys()))
        w.writeheader()
        w.writerows(h2h_rows)

    print(f"\n[Fixed-K Ablation] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {csv_path} & {h2h_path}", flush=True)


if __name__ == "__main__":
    main()
