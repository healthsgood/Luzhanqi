"""Symmetric Paired Arena Evaluator for Junqi-Zero checkpoints.

Plays each seeded initial deal TWICE (swapping who moves first) so flip/deal RNG cancels out cleanly,
giving an unbiased win-rate & ELO delta between two checkpoints across all rule combinations!
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from . import _core
from .model import JunqiZeroNet, ModelConfig, pick_device
from .train import run_batched_ismcts


def load_model(ckpt_path: str, device: torch.device) -> JunqiZeroNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = JunqiZeroNet(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def pit_models(
    model_a: JunqiZeroNet,
    model_b: JunqiZeroNet,
    device: torch.device,
    pairs: int = 20,
    determinizations: int = 4,
    sims_per_det: int = 32,
    seed: int = 9999,
) -> dict[str, float]:
    """Plays `pairs * 2` games (each board seed played twice with swapped seats)."""
    engines: list[_core.GameEngine] = []
    a_is_p0: list[bool] = []
    for i in range(pairs):
        e1 = _core.GameEngine.new_sampled_rules(seed=seed + i, max_total_steps=400)
        e2 = e1.clone_engine()
        engines.extend([e1, e2])
        a_is_p0.extend([True, False])

    active = list(range(len(engines)))
    ply = 0
    t0 = time.perf_counter()
    while active:
        group_a = [i for i in active if (engines[i].current_turn == 0) == a_is_p0[i]]
        group_b = [i for i in active if (engines[i].current_turn == 0) != a_is_p0[i]]

        for grp, model in ((group_a, model_a), (group_b, model_b)):
            if not grp:
                continue
            pols = run_batched_ismcts(
                model=model,
                engines=[engines[i] for i in grp],
                device=device,
                determinizations=determinizations,
                sims_per_det=sims_per_det,
                c_puct=1.5,
                add_dirichlet=False,
                seed=seed * 1000 + ply,
            )
            for idx, (acts, probs, _) in zip(grp, pols):
                if not acts:
                    continue
                best = acts[int(np.argmax(probs))]
                engines[idx].apply_action(best)

        active = [i for i in active if not engines[i].is_over]
        ply += 1
        if ply % 20 == 0 or not active:
            done_cnt = len(engines) - len(active)
            print(
                f"[Arena] ply={ply:03d} | finished={done_cnt}/{len(engines)} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    a_wins = 0
    b_wins = 0
    draws = 0
    for i, eng in enumerate(engines):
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

    total = max(1, len(engines))
    score = (a_wins + 0.5 * draws) / total
    clamped = min(0.995, max(0.005, score))
    elo_diff = -400.0 * math.log10(1.0 / clamped - 1.0)
    return {
        "a_wins": float(a_wins),
        "b_wins": float(b_wins),
        "draws": float(draws),
        "a_score": score,
        "elo_diff": elo_diff,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Paired-board arena evaluation for Junqi-Zero checkpoints")
    p.add_argument("--candidate", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--determinizations", type=int, default=4)
    p.add_argument("--sims-per-det", type=int, default=32)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    ma = load_model(args.candidate, device)
    mb = load_model(args.baseline, device)
    res = pit_models(ma, mb, device, pairs=args.pairs, determinizations=args.determinizations, sims_per_det=args.sims_per_det)
    print(
        f"[Arena] Candidate vs Baseline ({args.pairs * 2} paired games): "
        f"W={int(res['a_wins'])} L={int(res['b_wins'])} D={int(res['draws'])} | "
        f"Score={res['a_score'] * 100:.1f}% | ELO={res['elo_diff']:+.1f}"
    )


if __name__ == "__main__":
    main()
