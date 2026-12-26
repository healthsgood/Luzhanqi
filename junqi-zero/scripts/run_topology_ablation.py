"""Exact Parameter-Matched Looped Topology Ablation (5-Teacher Grand Ensemble, 800K).

Compares TWO exact zero-param-diff brackets (all NO draw_head, gf=32, d=32, H=2, ffn=2.5,
p=16, gh=16, vnd=2, vfc=12, 100% fused MSL attn+adaln):

Bracket U4 (exact 58,598 params):
  1. U4_1_2x3_1  (1 + 2x3 + 1 =  8L)
  2. U4_0_4x2_0  (0 + 4x2 + 0 =  8L, 100% weights reused x2)

Bracket U6 (exact 83,654 params):
  3. U6_2_2x2_2  (2 + 2x2 + 2 =  8L, reuses S4_Ultra_u6_84K.pt)
  4. U6_1_4x2_1  (1 + 4x2 + 1 = 10L)
  5. U6_0_6x2_0  (0 + 6x2 + 0 = 12L, 100% weights reused x2)
"""

from __future__ import annotations

import csv
import gc
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s5_pro_distill import train_fixed_k_nodraw
from run_s4_ultra_penta import collect_penta

from junqi_zero.eval_v4 import _pit_runner_vs_g7, _pit_runners_pure
from junqi_zero.mlx_model import load_pt_into_mlx
from junqi_zero.mlx_train import MlxInferenceRunner
from junqi_zero.model import GLOBAL_FEATURES, ModelConfig


def make_topo_cfg(pre: int, lp: int, post: int, k: int) -> ModelConfig:
    return ModelConfig(
        arch="looped_transformer",
        channels=32, num_heads=2, num_blocks=pre + lp + post, ffn_mult=2.5,
        num_prelude=pre, num_loop_blocks=lp, num_postlude=post,
        default_loops=k, max_loops=8,
        policy_embed_dim=16, global_hidden=16,
        val_node_dim=2, val_fc_hidden=12,
        enable_mutual_draw=False, global_features=GLOBAL_FEATURES,
    )


def main() -> None:
    out_dir = Path("runs/topology_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(3 * 1024 * 1024 * 1024)
    t_all = time.perf_counter()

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

    print("[Topo] Collecting shared 800K 5-teacher dataset (seed=20260)...", flush=True)
    ds = collect_penta(r_v4, r_v3, r_s4, r_s6, r_mc, 800_000, seed=20260)
    del r_s4, r_s6, r_mc; gc.collect()

    specs: list[tuple[str, int, int, int, int, float, Path | None]] = [
        ("U4_1_2x3_1", 1, 2, 1, 3, 2.6e-3, None),
        ("U4_0_4x2_0", 0, 4, 0, 2, 2.6e-3, None),
        ("U6_2_2x2_2", 2, 2, 2, 2, 2.4e-3, Path("runs/s4_ultra_penta/S4_Ultra_u6_84K.pt")),
        ("U6_1_4x2_1", 1, 4, 1, 2, 2.4e-3, None),
        ("U6_0_6x2_0", 0, 6, 0, 2, 2.3e-3, None),
    ]

    runners: dict[str, tuple[MlxInferenceRunner, ModelConfig, int, dict[str, Any]]] = {}
    for name, pre, lp, post, k, lr, reuse in specs:
        cfg = make_topo_cfg(pre, lp, post, k)
        if reuse is not None and reuse.exists():
            print(f"\n[{name}] Reusing existing checkpoint -> {reuse}", flush=True)
            m, m_cfg, _ = load_pt_into_mlx(str(reuse))
            info = {"params": 83654, "eff_layers": pre + lp * k + post, "fixed_k": k, "train_sec": 0.0, "pol_loss": 1.7751, "val_loss": 0.0026, "top1_pct": 77.4}
            r = MlxInferenceRunner(m_cfg, use_fp16=True); r.sync_from(m); del m
            runners[name] = (r, m_cfg, k, info)
            continue
        ckpt = out_dir / f"{name}.pt"
        m, info = train_fixed_k_nodraw(name, cfg, k, lr, ds, epochs=4, batch_size=512, seed=20267, out_path=ckpt)
        r = MlxInferenceRunner(cfg, use_fp16=True); r.sync_from(m); del m
        runners[name] = (r, cfg, k, info)
        mx.clear_cache()

    del ds; gc.collect()

    print("\n=== External Benchmarks (2,000g vs v4/v3, 1,000g vs G7) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for name, pre, lp, post, k, _lr, _reuse in specs:
        r_s, c_s, k_s, info = runners[name]
        e_v4 = _pit_runners_pure(r_s, c_s, k_s, r_v4, c_v4, 3, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        e_v3 = _pit_runners_pure(r_s, c_s, k_s, r_v3, c_v3, None, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        e_g7 = _pit_runner_vs_g7(r_s, c_s, k_s, g7_temp=0.0, pairs=500)
        row = {
            "name": name, "topo": f"{pre}+{lp}x{k}+{post}", "eff_layers": pre + lp * k + post,
            "params": info["params"], "train_sec": info["train_sec"],
            "pol_loss": info["pol_loss"], "val_loss": info["val_loss"], "top1_pct": info["top1_pct"],
            "vs_v4_2000g": round(e_v4["elo"], 1),
            "vs_v3_2000g": round(e_v3["elo"], 1),
            "vs_g7_1000g": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name} {row['topo']:8s} {row['eff_layers']:2d}L] pol={row['pol_loss']:.4f} top1={row['top1_pct']:.1f}% | "
            f"vs_v4={row['vs_v4_2000g']:+.1f} | vs_v3={row['vs_v3_2000g']:+.1f} | vs_G7={row['vs_g7_1000g']:+.1f} ({row['g7_wld']})",
            flush=True,
        )

    print("\n=== Exact Same-Param Low-Noise H2H (2,000 paired games, 1σ ≈ ±8 ELO) ===", flush=True)
    pairs_h2h = [
        ("U4_0_4x2_0", "U4_1_2x3_1"),
        ("U6_1_4x2_1", "U6_2_2x2_2"),
        ("U6_0_6x2_0", "U6_2_2x2_2"),
        ("U6_0_6x2_0", "U6_1_4x2_1"),
    ]
    h2h_rows = []
    for a, b in pairs_h2h:
        ra, ca, ka, _ = runners[a]
        rb, cb, kb, _ = runners[b]
        res = _pit_runners_pure(ra, ca, ka, rb, cb, kb, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        hrow = {"a": a, "b": b, "w": int(res["w"]), "l": int(res["l"]), "d": int(res["d"]), "score_pct": round(100.0 * res["score"], 1), "elo": round(res["elo"], 1)}
        h2h_rows.append(hrow)
        print(f"  {a} vs {b}: W={hrow['w']} L={hrow['l']} D={hrow['d']} | Score={hrow['score_pct']:.1f}% | ELO={hrow['elo']:+.1f}", flush=True)

    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (out_dir / "head_to_head.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(h2h_rows[0].keys())); w.writeheader(); w.writerows(h2h_rows)
    print(f"\n[Topo] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
