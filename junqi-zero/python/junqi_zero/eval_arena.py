"""Symmetric Paired Arena Evaluator for Junqi-Zero checkpoints.

Plays each seeded initial deal TWICE (swapping who moves first) so flip/deal RNG cancels out cleanly,
giving an unbiased win-rate, draw-cause breakdown, AdjVal, & ELO delta across all rule combinations!

Supports both Apple Silicon native MLX (`--device mlx` / auto-selected for Transformer on Apple Silicon)
and PyTorch (`--device mps` / `cuda` / `cpu`).
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from typing import Callable

import numpy as np
import torch

from . import _core
from .model import (
    GLOBAL_FEATURES,
    NODE_COUNT,
    ROWS,
    COLS,
    SPATIAL_CHANNELS,
    JunqiZeroNet,
    ModelConfig,
    pick_device,
)
from .train import run_batched_ismcts

MctsRunner = Callable[
    [list[_core.GameEngine], int, int, float, int],
    list[tuple[list[int], list[float], float]],
]


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def _peek_checkpoint_arch(ckpt_path: str) -> str:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return str(ckpt.get("model_config", {}).get("arch", "transformer"))


def resolve_arena_device(preferred: str, ckpt_a: str, ckpt_b: str) -> str:
    if preferred != "auto":
        return preferred
    if _mlx_available() and _peek_checkpoint_arch(ckpt_a) == "transformer" and _peek_checkpoint_arch(ckpt_b) == "transformer":
        return "mlx"
    return pick_device("auto").type


def load_model(ckpt_path: str, device: torch.device) -> JunqiZeroNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = JunqiZeroNet(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    if device.type in ("mps", "cuda"):
        model = model.half()
    model.eval()
    return model


def _encode_batch_for_pure_policy(
    engines: list[_core.GameEngine],
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    b = len(engines)
    sp = np.empty((b, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl = np.empty((b, GLOBAL_FEATURES), dtype=np.float32)
    legal_list: list[list[int]] = []
    for i, eng in enumerate(engines):
        s_flat, g_flat = eng.encode_observation(sym=0)
        sp[i] = np.asarray(s_flat, dtype=np.float32).reshape(SPATIAL_CHANNELS, NODE_COUNT)
        gl[i] = np.asarray(g_flat, dtype=np.float32)
        legal_list.append(eng.legal_actions())
    return sp, gl, legal_list


def _logits_to_legal_policies(
    logits_np: np.ndarray,
    vals_np: np.ndarray,
    legal_list: list[list[int]],
) -> list[tuple[list[int], list[float], float]]:
    out: list[tuple[list[int], list[float], float]] = []
    for i, acts in enumerate(legal_list):
        if not acts:
            out.append(([], [], 0.0))
            continue
        row = logits_np[i]
        act_logits = np.asarray([row[a] for a in acts], dtype=np.float32)
        act_logits -= float(np.max(act_logits))
        probs = np.exp(np.clip(act_logits, -40.0, 0.0))
        s = float(probs.sum())
        if s > 0.0 and math.isfinite(s):
            probs /= s
        else:
            probs = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)
        out.append((acts, probs.tolist(), float(vals_np[i])))
    return out


def build_mcts_runner(ckpt_path: str, backend_device: str) -> tuple[MctsRunner, str]:
    """Loads a checkpoint into either MLX (compiled FP16) or PyTorch (FP16 MPS/CUDA / FP32 CPU).

    Supports `sims_per_det == 0` (pure 1-pass Transformer intuition) as well as `sims_per_det >= 1` (ISMCTS).
    """
    if backend_device == "mlx":
        import mlx.core as mx

        from .mlx_model import load_pt_into_mlx
        from .mlx_train import MlxInferenceRunner

        model, cfg, _ = load_pt_into_mlx(ckpt_path)
        runner = MlxInferenceRunner(cfg, use_fp16=True)
        runner.sync_from(model)

        def _run_mlx(
            engines: list[_core.GameEngine],
            determinizations: int,
            sims_per_det: int,
            c_puct: float,
            seed: int,
        ) -> list[tuple[list[int], list[float], float]]:
            if sims_per_det == 0:
                sp, gl, legal_list = _encode_batch_for_pure_policy(engines)
                logits_mx, vals_mx = runner._forward(mx.array(sp), mx.array(gl))
                mx.eval(logits_mx, vals_mx)
                return _logits_to_legal_policies(
                    np.asarray(logits_mx, dtype=np.float32),
                    np.asarray(vals_mx, dtype=np.float32),
                    legal_list,
                )
            return runner.run_batched_ismcts(
                engines=engines,
                determinizations=determinizations,
                sims_per_det=sims_per_det,
                c_puct=c_puct,
                add_dirichlet=False,
                seed=seed,
            )

        return _run_mlx, "mlx (FP16)"

    device = pick_device(backend_device)
    model = load_model(ckpt_path, device)
    infer_dtype = next(model.parameters()).dtype
    tag = f"{device.type} ({'FP16' if device.type in ('mps', 'cuda') else 'FP32'})"

    def _run_pt(
        engines: list[_core.GameEngine],
        determinizations: int,
        sims_per_det: int,
        c_puct: float,
        seed: int,
    ) -> list[tuple[list[int], list[float], float]]:
        if sims_per_det == 0:
            sp, gl, legal_list = _encode_batch_for_pure_policy(engines)
            with torch.no_grad():
                sp_t = torch.from_numpy(sp.reshape(len(engines), SPATIAL_CHANNELS, ROWS, COLS)).to(
                    device=device, dtype=infer_dtype
                )
                gl_t = torch.from_numpy(gl).to(device=device, dtype=infer_dtype)
                logits, vals = model(sp_t, gl_t)
            return _logits_to_legal_policies(
                logits.detach().to(device="cpu", dtype=torch.float32).numpy(),
                vals.detach().to(device="cpu", dtype=torch.float32).numpy(),
                legal_list,
            )
        return run_batched_ismcts(
            model=model,
            engines=engines,
            device=device,
            determinizations=determinizations,
            sims_per_det=sims_per_det,
            c_puct=c_puct,
            add_dirichlet=False,
            seed=seed,
        )

    return _run_pt, tag


def _classify_draw(eng: _core.GameEngine, max_total_steps: int) -> str:
    dc = getattr(eng, "draw_cause", 0)
    if dc == 1:
        return "rep"
    if dc == 2:
        return "no_cap"
    if dc == 3:
        return "step_cap"
    if eng.total_steps >= max_total_steps:
        return "step_cap"
    if eng.steps_since_capture >= 70:
        return "no_cap"
    return "rep"


def _tally_results(
    engines: list[_core.GameEngine],
    a_is_p0: list[bool],
    max_total_steps: int,
) -> dict[str, float]:
    a_wins = 0
    b_wins = 0
    draws = 0
    draw_rep = 0
    draw_no_cap = 0
    draw_step_cap = 0
    a_adj_sum = 0.0
    finished = 0

    for i, eng in enumerate(engines):
        if not eng.is_over:
            continue
        finished += 1
        a_slot = 0 if a_is_p0[i] else 1
        a_adj_sum += float(eng.adjudicated_value(a_slot))
        if eng.phase == 1:
            if a_is_p0[i]:
                a_wins += 1
            else:
                b_wins += 1
        elif eng.phase == 2:
            if a_is_p0[i]:
                b_wins += 1
            else:
                a_wins += 1
        else:
            draws += 1
            reason = _classify_draw(eng, max_total_steps)
            if reason == "step_cap":
                draw_step_cap += 1
            elif reason == "no_cap":
                draw_no_cap += 1
            else:
                draw_rep += 1

    total = max(1, finished)
    score = (a_wins + 0.5 * draws) / total
    clamped = min(0.995, max(0.005, score))
    elo_diff = -400.0 * math.log10(1.0 / clamped - 1.0)
    return {
        "finished": float(finished),
        "a_wins": float(a_wins),
        "b_wins": float(b_wins),
        "draws": float(draws),
        "draw_rep": float(draw_rep),
        "draw_no_cap": float(draw_no_cap),
        "draw_step_cap": float(draw_step_cap),
        "a_score": score,
        "a_adj_val": a_adj_sum / total,
        "elo_diff": elo_diff,
    }


def pit_runners(
    runner_a: MctsRunner,
    runner_b: MctsRunner,
    pairs: int = 20,
    determinizations: int = 4,
    sims_per_det: int = 32,
    seed: int = 9999,
    max_total_steps: int = 400,
    verbose: bool = True,
) -> dict[str, float]:
    """Plays `pairs * 2` paired games (each deal played twice with swapped seats)."""
    engines: list[_core.GameEngine] = []
    a_is_p0: list[bool] = []
    for i in range(pairs):
        e1 = _core.GameEngine.new_sampled_rules(seed=seed + i, max_total_steps=max_total_steps)
        e2 = e1.clone_engine()
        engines.extend([e1, e2])
        a_is_p0.extend([True, False])

    active = list(range(len(engines)))
    recent_moves: list[list[deque[int]]] = [[deque(maxlen=2), deque(maxlen=2)] for _ in range(len(engines))]
    rng = np.random.default_rng(seed + 77)
    ply = 0
    t0 = time.perf_counter()

    while active:
        group_a = [i for i in active if (engines[i].current_turn == 0) == a_is_p0[i]]
        group_b = [i for i in active if (engines[i].current_turn == 0) != a_is_p0[i]]

        for grp, runner in ((group_a, runner_a), (group_b, runner_b)):
            if not grp:
                continue
            pols = runner(
                [engines[i] for i in grp],
                determinizations,
                sims_per_det,
                1.5,
                seed * 1000 + ply,
            )
            for idx, (acts, probs, _) in zip(grp, pols):
                if not acts:
                    continue
                turn_slot = engines[idx].current_turn
                p_arr = np.asarray(probs, dtype=np.float32)

                # Break sterile 2-ply A<->B oscillations and immediate repeated moves in Arena evaluation
                hist = recent_moves[idx][turn_slot]
                if hist and len(acts) > 1:
                    penalized: set[int] = set()
                    for prev_act in hist:
                        pf, pt = divmod(prev_act, _core.NODE_COUNT)
                        if pf != pt:
                            penalized.add(pt * _core.NODE_COUNT + pf)
                    if penalized:
                        for ai, a_id in enumerate(acts):
                            if a_id in penalized:
                                p_arr[ai] *= 0.1

                if ply < 12:
                    scaled = np.power(np.maximum(p_arr, 1e-8), 1.0 / 0.35)
                    scaled /= max(1e-8, float(scaled.sum()))
                    chosen = acts[int(rng.choice(len(acts), p=scaled))]
                else:
                    chosen = acts[int(np.argmax(p_arr))]

                recent_moves[idx][turn_slot].append(chosen)
                engines[idx].apply_action(chosen)

        active = [i for i in active if not engines[i].is_over]
        ply += 1
        if verbose and (ply % 20 == 0 or not active):
            cur = _tally_results(engines, a_is_p0, max_total_steps)
            print(
                f"[Arena] ply={ply:03d} | finished={int(cur['finished'])}/{len(engines)} "
                f"(W={int(cur['a_wins'])} L={int(cur['b_wins'])} D={int(cur['draws'])}) | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    return _tally_results(engines, a_is_p0, max_total_steps)


def pit_models(
    model_a: JunqiZeroNet,
    model_b: JunqiZeroNet,
    device: torch.device,
    pairs: int = 20,
    determinizations: int = 4,
    sims_per_det: int = 32,
    seed: int = 9999,
) -> dict[str, float]:
    """Backward-compatible wrapper for PyTorch `JunqiZeroNet` evaluation."""
    def _wrap(model: JunqiZeroNet) -> MctsRunner:
        return lambda engines, dets, sims, cpuct, sd: run_batched_ismcts(
            model=model,
            engines=engines,
            device=device,
            determinizations=dets,
            sims_per_det=sims,
            c_puct=cpuct,
            add_dirichlet=False,
            seed=sd,
        )

    return pit_runners(
        _wrap(model_a),
        _wrap(model_b),
        pairs=pairs,
        determinizations=determinizations,
        sims_per_det=sims_per_det,
        seed=seed,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Paired-board arena evaluation for Junqi-Zero checkpoints")
    p.add_argument("--candidate", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--pairs", type=int, default=50, help="Paired deals (total games = pairs * 2)")
    p.add_argument("--determinizations", type=int, default=1)
    p.add_argument("--sims-per-det", type=int, default=0, help="0 = pure 0-search Transformer intuition; >0 = ISMCTS")
    p.add_argument("--device", default="auto", choices=["auto", "mlx", "mps", "cuda", "cpu"])
    args = p.parse_args()

    backend = resolve_arena_device(args.device, args.candidate, args.baseline)
    runner_a, tag_a = build_mcts_runner(args.candidate, backend)
    runner_b, _ = build_mcts_runner(args.baseline, backend)
    mode_tag = (
        "PURE 0-SEARCH INTUITION"
        if args.sims_per_det == 0
        else f"{args.determinizations} det x {args.sims_per_det} sims ISMCTS"
    )
    print(
        f"[Arena] Backend={tag_a} | {args.pairs * 2} paired games | {mode_tag}",
        flush=True,
    )
    res = pit_runners(
        runner_a,
        runner_b,
        pairs=args.pairs,
        determinizations=args.determinizations,
        sims_per_det=args.sims_per_det,
    )
    print(
        f"[Arena] Candidate vs Baseline ({args.pairs * 2} paired games): "
        f"W={int(res['a_wins'])} L={int(res['b_wins'])} D={int(res['draws'])} "
        f"[rep={int(res['draw_rep'])}, no_cap={int(res['draw_no_cap'])}, step_cap={int(res['draw_step_cap'])}] | "
        f"Score={res['a_score'] * 100:.1f}% | AdjVal={res['a_adj_val']:+.3f} | ELO={res['elo_diff']:+.1f}"
    )


if __name__ == "__main__":
    main()
