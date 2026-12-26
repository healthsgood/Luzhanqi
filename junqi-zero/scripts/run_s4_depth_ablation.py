"""Controlled Depth vs Width vs Weight-Sharing Ablation at <= 59K params.

Shares ONE 800,000-position dual-grandmaster ensemble dataset (v4_pg12 + g7_pg23_auto)
and compares 4 clean architectures (all strictly <= 59K params, all attn_supported=True):
  1. Deep_d32_K345   (58,685, d=32, 1+2xK+1, trained natively on K=[3,4,5] -> 8/10/12L)
  2. Skinny_d24_14L  (58,925, d=24, 1+4xK+1, trained on K=[1,2,3,4] -> 14L @ K=3)
  3. Tall_d16_12L    (50,501, d=16, 0+0+12,  non-looped pure 12 unique layers)
  4. Loop_d16_28L    (50,501, d=16, 2+8xK+2, exact same 50,501 params as Tall_d16, 28L @ K=3!)
"""

from __future__ import annotations

import csv
import gc
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s4_pro_distill import collect_dual_teacher_dataset, train_student

from junqi_zero.eval_v4 import _pit_runner_vs_g7, _pit_runners_pure
from junqi_zero.mlx_model import load_pt_into_mlx
from junqi_zero.mlx_train import MlxInferenceRunner
from junqi_zero.model import GLOBAL_FEATURES_V4, ModelConfig


def build_ablation() -> list[tuple[str, ModelConfig, float, list[int], list[int]]]:
    """(name, cfg, peak_lr, train_loops, eval_loops)"""
    base = dict(arch="looped_transformer", num_blocks=4, ffn_mult=2.5, default_loops=3, max_loops=8,
                enable_mutual_draw=True, global_features=GLOBAL_FEATURES_V4,
                val_node_dim=2, val_fc_hidden=12, global_hidden=16)
    return [
        (
            "Deep_d32_K345",
            ModelConfig(channels=32, num_heads=2, num_prelude=1, num_loop_blocks=2, num_postlude=1,
                        policy_embed_dim=16, **base),
            2.6e-3, [3, 4, 5], [3, 4, 5],
        ),
        (
            "Skinny_d24_14L",
            ModelConfig(channels=24, num_heads=3, num_prelude=1, num_loop_blocks=4, num_postlude=1,
                        policy_embed_dim=12, **base),
            3.0e-3, [2, 3, 4], [2, 3, 4],
        ),
        (
            "Tall_d16_12L",
            ModelConfig(channels=16, num_heads=2, num_prelude=0, num_loop_blocks=0, num_postlude=12,
                        policy_embed_dim=12, **base),
            3.4e-3, [1], [1],
        ),
        (
            "Loop_d16_28L",
            ModelConfig(channels=16, num_heads=2, num_prelude=2, num_loop_blocks=8, num_postlude=2,
                        policy_embed_dim=12, **base),
            3.2e-3, [1, 2, 3], [1, 2, 3],
        ),
    ]


def main() -> None:
    out_dir = Path("runs/s4_depth_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    seed = 20270

    print("[Ablation] Loading dual teachers...", flush=True)
    m_v4, c_v4, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    r_v4 = MlxInferenceRunner(c_v4, use_fp16=True); r_v4.sync_from(m_v4); del m_v4
    m_v3, c_v3, _ = load_pt_into_mlx("runs/m1max_g7_nomcts/best.pt")
    r_v3 = MlxInferenceRunner(c_v3, use_fp16=True); r_v3.sync_from(m_v3); del m_v3

    print("[Ablation] Collecting 800,000 shared dual-teacher positions...", flush=True)
    ds = collect_dual_teacher_dataset(r_v4, r_v3, 800_000, seed=seed)

    rows: list[dict[str, Any]] = []
    for name, cfg, lr, train_ks, eval_ks in build_ablation():
        ckpt = out_dir / f"{name}.pt"
        s_model, info = train_student(name, cfg, lr, ds, epochs=4, batch_size=512,
                                      loop_choices=train_ks, seed=seed + 11, out_path=ckpt)
        r_s = MlxInferenceRunner(cfg, use_fp16=True)
        r_s.sync_from(s_model)

        for k in eval_ks:
            eff_l = cfg.num_prelude + cfg.num_loop_blocks * k + cfg.num_postlude
            e_v4 = _pit_runners_pure(r_s, cfg, k, r_v4, c_v4, 3, pairs=500, mutual_draw=False, anti_rep_penalty=0.1)
            e_v3 = _pit_runners_pure(r_s, cfg, k, r_v3, c_v3, None, pairs=500, mutual_draw=False, anti_rep_penalty=0.1)
            e_g7 = _pit_runner_vs_g7(r_s, cfg, k, g7_temp=0.0, pairs=500)
            row = {
                "tier": name, "eval_k": k, "eff_layers": eff_l, **info,
                "vs_v4_1000g": round(e_v4["elo"], 1),
                "vs_v3_1000g": round(e_v3["elo"], 1),
                "vs_g7_1000g": round(e_g7["elo"], 1),
                "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
            }
            rows.append(row)
            print(
                f"  --> [{name} K={k} ({eff_l:2d}L)] vs_v4={row['vs_v4_1000g']:+.1f} | "
                f"vs_v3={row['vs_v3_1000g']:+.1f} | vs_G7={row['vs_g7_1000g']:+.1f} ({row['g7_wld']})",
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
    print(f"\n[Ablation] Done! Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
