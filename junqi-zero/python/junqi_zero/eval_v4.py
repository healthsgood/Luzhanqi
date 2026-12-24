"""Loop-Depth Ladder & v4-vs-v3 Arena Evaluator (Native MLX FP16, Pure 0-Search).

Evaluates:
1. Loop-depth scaling across K ∈ {1, 2, 3, 4, 6} on a single `looped_transformer` checkpoint
   (testing whether loop count K makes a smooth, reliable native difficulty slider!).
2. Head-to-head comparison between `v4 looped_transformer` (at chosen K) and any `v3` teacher.
3. Full win/draw breakdown including native `mutual` agreement draws.
"""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
import numpy as np

from . import _core
from .eval_arena import _classify_draw, _logits_to_legal_policies
from .mlx_model import load_pt_into_mlx
from .mlx_train import MlxInferenceRunner
from .model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def _pit_runners_pure(
    runner_a: MlxInferenceRunner,
    cfg_a: ModelConfig,
    loops_a: int | None,
    runner_b: MlxInferenceRunner,
    cfg_b: ModelConfig,
    loops_b: int | None,
    pairs: int,
    seed: int = 9000,
    max_total_steps: int = 400,
    mutual_draw: bool = False,
) -> dict[str, float]:
    engines: list[_core.GameEngine] = []
    a_is_p0: list[bool] = []
    for i in range(pairs):
        e1 = _core.GameEngine.new_sampled_rules(
            seed=seed + i,
            max_total_steps=max_total_steps,
            mutual_draw=mutual_draw,
        )
        e2 = e1.clone_engine()
        engines.extend([e1, e2])
        a_is_p0.extend([True, False])

    active = list(range(len(engines)))
    rng = np.random.default_rng(seed + 77)
    ply = 0

    def step_group(grp: list[int], runner: MlxInferenceRunner, cfg: ModelConfig, loops: int | None) -> None:
        if not grp:
            return
        use_v4 = int(getattr(cfg, "global_features", GLOBAL_FEATURES)) == GLOBAL_FEATURES_V4
        allow_draw = bool(getattr(cfg, "enable_mutual_draw", False)) and mutual_draw
        gf_dim = GLOBAL_FEATURES_V4 if use_v4 else GLOBAL_FEATURES

        b = len(grp)
        sp_np = np.empty((b, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
        gl_np = np.empty((b, gf_dim), dtype=np.float32)
        legal_list: list[list[int]] = []
        for i, gi in enumerate(grp):
            eng = engines[gi]
            s_flat, g_flat = eng.encode_observation_v4(sym=0) if use_v4 else eng.encode_observation(sym=0)
            sp_np[i] = np.asarray(s_flat, dtype=np.float32).reshape(SPATIAL_CHANNELS, NODE_COUNT)
            gl_np[i] = np.asarray(g_flat, dtype=np.float32)
            acts = eng.legal_actions()
            if not allow_draw:
                acts = [a for a in acts if a < ACTION_SPACE]
            legal_list.append(acts)

        use_loops = loops if cfg.arch == "looped_transformer" else None
        logits_mx, vals_mx = runner.forward_with_loops(mx.array(sp_np), mx.array(gl_np), use_loops)
        mx.eval(logits_mx, vals_mx)
        pols = _logits_to_legal_policies(
            np.asarray(logits_mx, dtype=np.float32),
            np.asarray(vals_mx, dtype=np.float32),
            legal_list,
        )
        for gi, (acts, probs, _) in zip(grp, pols):
            if not acts:
                continue
            if ply < 12 and not engines[gi].has_pending_draw:
                p = np.power(np.maximum(np.asarray(probs, dtype=np.float32), 1e-8), 1.0 / 0.35)
                p /= p.sum()
                act = acts[int(rng.choice(len(acts), p=p))]
            else:
                act = acts[int(np.argmax(probs))]
            engines[gi].apply_action(act)

    while active:
        grp_a = [i for i in active if (engines[i].current_turn == 0) == a_is_p0[i]]
        grp_b = [i for i in active if (engines[i].current_turn == 0) != a_is_p0[i]]
        step_group(grp_a, runner_a, cfg_a, loops_a)
        step_group(grp_b, runner_b, cfg_b, loops_b)
        active = [i for i in active if not engines[i].is_over]
        ply += 1

    a_w = b_w = dr = d_rep = d_nc = d_sc = d_mut = 0
    for i, eng in enumerate(engines):
        if eng.phase in (1, 2):
            if (eng.phase == 1) == a_is_p0[i]:
                a_w += 1
            else:
                b_w += 1
        else:
            dr += 1
            dc = int(eng.draw_cause)
            if dc == 5:
                d_mut += 1
            else:
                kind = _classify_draw(eng, max_total_steps)
                if kind == "rep":
                    d_rep += 1
                elif kind == "no_cap":
                    d_nc += 1
                else:
                    d_sc += 1
    tot = max(1, len(engines))
    score = (a_w + 0.5 * dr) / tot
    clamped = min(0.995, max(0.005, score))
    elo = -400.0 * math.log10(1.0 / clamped - 1.0)
    return {
        "w": a_w,
        "l": b_w,
        "d": dr,
        "rep": d_rep,
        "no_cap": d_nc,
        "step_cap": d_sc,
        "mutual": d_mut,
        "score": score,
        "elo": elo,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark v4 Looped-Transformer depth ladder & v3 comparison")
    p.add_argument("--v4", required=True, help="Path to v4 looped_transformer .pt checkpoint")
    p.add_argument("--vs-v3", default="", help="Optional v3 .pt checkpoint to benchmark against")
    p.add_argument("--loops", default="1,2,3,4,6", help="Loop counts K to evaluate")
    p.add_argument("--ref-loop", type=int, default=3, help="Anchor loop count for ladder comparison")
    p.add_argument("--pairs", type=int, default=150, help="Paired deals per matchup (2x games)")
    p.add_argument("--mutual-draw", action="store_true", help="Enable native mutual-draw actions during eval")
    p.add_argument("--seed", type=int, default=9000)
    args = p.parse_args()

    v4_model, v4_cfg, v4_it = load_pt_into_mlx(args.v4)
    v4_runner = MlxInferenceRunner(v4_cfg, use_fp16=True)
    v4_runner.sync_from(v4_model)
    loops = [int(x.strip()) for x in args.loops.split(",") if x.strip()]

    print(
        f"[v4 Eval] Loaded {args.v4} (iter={v4_it}, arch={v4_cfg.arch}, "
        f"{v4_cfg.num_prelude}+{v4_cfg.num_loop_blocks}xK+{v4_cfg.num_postlude}, mutual_draw={args.mutual_draw}) "
        f"| {args.pairs * 2} paired games/match"
    )

    print(f"\n--- Loop-Depth Difficulty Ladder (vs K={args.ref_loop}) ---")
    for k in loops:
        if k == args.ref_loop:
            continue
        t0 = time.perf_counter()
        res = _pit_runners_pure(
            v4_runner, v4_cfg, k, v4_runner, v4_cfg, args.ref_loop,
            pairs=args.pairs, seed=args.seed + k * 100, mutual_draw=args.mutual_draw,
        )
        dt = time.perf_counter() - t0
        print(
            f"  K={k} vs K={args.ref_loop}: W={res['w']} L={res['l']} D={res['d']} "
            f"[rep={res['rep']}, nc={res['no_cap']}, mut={res['mutual']}] | "
            f"Score={res['score']*100:.1f}% | ELO={res['elo']:+.1f} ({dt:.1f}s)"
        )

    if args.vs_v3:
        v3_model, v3_cfg, v3_it = load_pt_into_mlx(args.vs_v3)
        v3_runner = MlxInferenceRunner(v3_cfg, use_fp16=True)
        v3_runner.sync_from(v3_model)
        print(f"\n--- v4 vs v3 ({args.vs_v3}, iter={v3_it}) ---")
        for k in loops:
            t0 = time.perf_counter()
            res = _pit_runners_pure(
                v4_runner, v4_cfg, k, v3_runner, v3_cfg, None,
                pairs=args.pairs, seed=args.seed + 5000 + k * 100, mutual_draw=False,
            )
            dt = time.perf_counter() - t0
            print(
                f"  v4(K={k}) vs v3: W={res['w']} L={res['l']} D={res['d']} "
                f"[rep={res['rep']}, nc={res['no_cap']}] | "
                f"Score={res['score']*100:.1f}% | ELO={res['elo']:+.1f} ({dt:.1f}s)"
            )


if __name__ == "__main__":
    main()
