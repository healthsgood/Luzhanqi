"""5-Teacher Grand Ensemble Distillation for S4_Ultra (~71K & ~84K params, NO draw_head, gf=32).

Compares two natural capacity upgrades over S4_Pro_Penta_K3 (58,685 params), BOTH keeping
100% fused MSL Attention + AdaLN (d=32, H=2, head_dim=16) and exact 8 effective layers:
  1. S4_Ultra_f35_71K  (71,414 params, ~70 KB INT8, 1+2x3+1, ffn=3.5, p=24)  -- wider SwiGLU + policy
  2. S4_Ultra_u6_84K   (83,654 params, ~82 KB INT8, 2+2x2+2, ffn=2.5, p=16)  -- 6 unique blocks (2 pre + 2x2 + 2 post)

Uses exact same 800K Dual-rollout 5-teacher mix (0.38 v4 + 0.34 v3 + 0.20 rl2_ckpt0100 + 0.04 s6 + 0.04 pg4_fix).
"""

from __future__ import annotations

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
from run_s5_l10_ensembles import _softmax_rows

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


def build_ultra() -> list[tuple[str, ModelConfig, int, float]]:
    base = dict(
        arch="looped_transformer",
        channels=32, num_heads=2, num_blocks=4,
        global_hidden=16, val_node_dim=2, val_fc_hidden=12,
        max_loops=8, enable_mutual_draw=False, global_features=GLOBAL_FEATURES,
    )
    return [
        (
            "S4_Ultra_f35_71K",
            ModelConfig(num_prelude=1, num_loop_blocks=2, num_postlude=1, ffn_mult=3.5, policy_embed_dim=24, default_loops=3, **base),
            3, 2.4e-3,
        ),
        (
            "S4_Ultra_u6_84K",
            ModelConfig(num_prelude=2, num_loop_blocks=2, num_postlude=2, ffn_mult=2.5, policy_embed_dim=16, default_loops=2, **base),
            2, 2.4e-3,
        ),
    ]


def collect_penta(
    r_v4: MlxInferenceRunner,
    r_v3: MlxInferenceRunner,
    r_s4: MlxInferenceRunner,
    r_s6: MlxInferenceRunner,
    r_mc: MlxInferenceRunner,
    target_pos: int = 800_000,
    seed: int = 20260,
) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    env = _core.PgEnvBatch(256, seed=seed, max_total_steps=400, mutual_draw=True)
    sp_c, gl_c, val_c, act_c, prob_c, off_l = [], [], [], [], [], []
    off_cur = 0; tot = 0; bi = 0; ply = 0; gs = 0
    while tot < target_pos:
        active = env.active_indices()
        if not active:
            bi += 1; ply = 0
            env = _core.PgEnvBatch(256, seed=seed + bi * 997, max_total_steps=400, mutual_draw=True)
            active = env.active_indices()
        n = len(active)
        sp_b, gl_b, off_b, act_b = env.encode_batch(active)
        sp_np = np.frombuffer(sp_b, dtype=np.float32).reshape(n, SPATIAL_CHANNELS, NODE_COUNT).copy()
        gl_np = np.frombuffer(gl_b, dtype=np.float32).reshape(n, GLOBAL_FEATURES_V4).copy()
        gl_np[:, 32:35] = 0.0
        off_np = np.frombuffer(off_b, dtype=np.uint32)
        act_np = np.frombuffer(act_b, dtype=np.uint16)
        sp_mx = mx.array(sp_np); gl4 = mx.array(gl_np); gl3 = mx.array(gl_np[:, :GLOBAL_FEATURES])
        lg4, v4 = r_v4.forward_with_loops(sp_mx, gl4, 3)
        lg3, v3 = r_v3.forward_with_loops(sp_mx, gl3, None)
        lgs4, vs4 = r_s4.forward_with_loops(sp_mx, gl4, 3)
        lgs6, vs6 = r_s6.forward_with_loops(sp_mx, gl3, None)
        lgmc, vmc = r_mc.forward_with_loops(sp_mx, gl3, None)
        mx.eval(lg4, v4, lg3, v3, lgs4, vs4, lgs6, vs6, lgmc, vmc)
        l4 = np.asarray(lg4, np.float32)[:, :ACTION_SPACE]
        l3 = np.asarray(lg3, np.float32)[:, :ACTION_SPACE]
        ls4 = np.asarray(lgs4, np.float32)[:, :ACTION_SPACE]
        ls6 = np.asarray(lgs6, np.float32)[:, :ACTION_SPACE]
        lmc = np.asarray(lgmc, np.float32)[:, :ACTION_SPACE]
        l_roll = 0.50 * l4 + 0.50 * l3
        v_mix = (
            0.38 * np.asarray(v4, np.float32) + 0.34 * np.asarray(v3, np.float32)
            + 0.20 * np.asarray(vs4, np.float32) + 0.04 * np.asarray(vs6, np.float32)
            + 0.04 * np.asarray(vmc, np.float32)
        ).astype(np.float32)
        new_offs = np.empty((n,), np.int64); ak = []; pk = []
        step_lg = np.full((n, ACTION_SPACE + 3), -1e9, np.float32)
        for i in range(n):
            p0, p1 = int(off_np[i]), int(off_np[i + 1])
            sa = act_np[p0:p1]; sa = sa[sa < ACTION_SPACE]
            if sa.size == 0:
                sa = np.array([0], np.uint16)
            pm = (
                0.38 * _softmax_rows(l4[i], sa) + 0.34 * _softmax_rows(l3[i], sa)
                + 0.20 * _softmax_rows(ls4[i], sa) + 0.04 * _softmax_rows(ls6[i], sa)
                + 0.04 * _softmax_rows(lmc[i], sa)
            ).astype(np.float32)
            pm /= max(1e-12, float(pm.sum()))
            ak.append(sa.astype(np.uint16)); pk.append(pm)
            off_cur += int(sa.size); new_offs[i] = off_cur
            step_lg[i, sa] = l_roll[i, sa]
        if ply >= 2:
            sp_c.append(sp_np); gl_c.append(gl_np); val_c.append(v_mix)
            act_c.append(np.concatenate(ak)); prob_c.append(np.concatenate(pk))
            off_l.append(new_offs); tot += n
        else:
            off_cur -= sum(int(a.size) for a in ak)
        temp = 1.25 if ply < 8 else 0.85
        fo = np.empty((n + 1,), np.uint32); fo[0] = 0; fc = []
        for ii, sa in enumerate(ak):
            fc.append(sa); fo[ii + 1] = fo[ii] + sa.size
        fa = np.concatenate(fc) if fc else np.zeros((0,), np.uint16)
        env.sample_and_step(active, step_lg.tobytes(), ACTION_SPACE + 3, fo.tobytes(), fa.tobytes(), temp)
        ply += 1; gs += 1
        if gs % 80 == 0 or tot >= target_pos:
            el = time.perf_counter() - t0
            print(f"  [Ultra Collect] pos={tot:,}/{target_pos:,} | {tot/max(1e-3,el):,.0f} pos/s | {el:.1f}s", flush=True)
    return {
        "sp": np.concatenate(sp_c)[:target_pos],
        "gl": np.concatenate(gl_c)[:target_pos],
        "val": np.concatenate(val_c)[:target_pos],
        "off": np.concatenate([np.array([0], np.int64), *off_l])[:target_pos + 1],
        "act": np.concatenate(act_c),
        "prob": np.concatenate(prob_c),
    }


def main() -> None:
    out_dir = Path("runs/s4_ultra_penta")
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

    print("[Ultra] Collecting 800K 5-teacher dataset...", flush=True)
    ds = collect_penta(r_v4, r_v3, r_s4, r_s6, r_mc, 800_000, seed=20260)
    del r_s6, r_mc; gc.collect()

    m_sp, c_sp, _ = load_pt_into_mlx("runs/s4_penta_born_again/S4_Pro_Penta_K3.pt")
    r_sp = MlxInferenceRunner(c_sp, use_fp16=True); r_sp.sync_from(m_sp); del m_sp

    rows: list[dict[str, Any]] = []
    for name, cfg, fixed_k, lr in build_ultra():
        ckpt = out_dir / f"{name}.pt"
        s_model, info = train_fixed_k_nodraw(name, cfg, fixed_k, lr, ds, epochs=4, batch_size=512, seed=20267, out_path=ckpt)
        r_s = MlxInferenceRunner(cfg, use_fp16=True); r_s.sync_from(s_model); del s_model
        e_g7 = _pit_runner_vs_g7(r_s, cfg, fixed_k, g7_temp=0.0, pairs=500)
        e_v3 = _pit_runners_pure(r_s, cfg, fixed_k, r_v3, c_v3, None, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        e_v4 = _pit_runners_pure(r_s, cfg, fixed_k, r_v4, c_v4, 3, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        e_r2 = _pit_runners_pure(r_s, cfg, fixed_k, r_s4, c_s4, 3, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        e_sp = _pit_runners_pure(r_s, cfg, fixed_k, r_sp, c_sp, 3, pairs=1000, mutual_draw=False, anti_rep_penalty=0.1)
        row = {
            "tier": name, **info,
            "vs_v4_2000g": round(e_v4["elo"], 1),
            "vs_v3_2000g": round(e_v3["elo"], 1),
            "vs_rl2_0100_2000g": round(e_r2["elo"], 1),
            "vs_s4_penta_2000g": round(e_sp["elo"], 1),
            "vs_g7_1000g": round(e_g7["elo"], 1),
            "g7_wld": f"{int(e_g7['w'])}/{int(e_g7['l'])}/{int(e_g7['d'])}",
        }
        rows.append(row)
        print(
            f"  --> [{name}] vs_v4={row['vs_v4_2000g']:+.1f} | vs_v3={row['vs_v3_2000g']:+.1f} | "
            f"vs_rl2_0100={row['vs_rl2_0100_2000g']:+.1f} | vs_S4Penta={row['vs_s4_penta_2000g']:+.1f} | "
            f"vs_G7={row['vs_g7_1000g']:+.1f} ({row['g7_wld']})",
            flush=True,
        )
        del r_s; gc.collect(); mx.clear_cache()

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n[Ultra] Done in {time.perf_counter()-t_all:.1f}s! Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
