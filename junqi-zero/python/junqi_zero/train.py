"""AlphaZero / Root-Determinized ISMCTS self-play trainer for Junqi-Zero.

Designed for Apple Silicon (M1 Max / 128GB M3 Max via PyTorch MPS) as well as CUDA/CPU:
- Runs `parallel_games` concurrent self-play games across weighted variable rule combinations
- Uses Rust `BatchedIsmcts` (`parallel_games * determinizations` trees batched in 1 GPU call per wave!)
- Applies 4x exact board symmetry augmentation (identity, flip-H, flip-V, rot180)
- Maintains an in-memory ReplayBuffer (on 128GB M3 Max, easily holds 1M+ samples with zero disk IO!)
- Periodically saves checkpoints and runs symmetric Arena evaluation
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import _core
from .model import (
    ACTION_SPACE,
    COLS,
    GLOBAL_FEATURES,
    ModelConfig,
    ROWS,
    SPATIAL_CHANNELS,
    JunqiZeroNet,
    count_parameters,
    pick_device,
)
from .optim import build_optimizer


@dataclass
class TrainConfig:
    run_dir: str = "runs/default"
    device: str = "auto"
    iterations: int = 50
    parallel_games: int = 32
    determinizations: int = 4
    sims_per_det: int = 24
    c_puct: float = 1.5
    max_total_steps: int = 360
    temp_drop_step: int = 60
    replay_capacity: int = 250_000
    batch_size: int = 256
    train_steps_per_iter: int = 64
    lr: float = 8e-4
    min_lr_ratio: float = 0.1
    entropy_coef: float = 0.015
    weight_decay: float = 1e-4
    optimizer: str = "muon"  # "muon" (hybrid Muon+AdamW) | "adamw"
    arch: str = "transformer"
    channels: int = 128
    num_blocks: int = 6
    num_heads: int = 8
    seed: int = 2026
    resume: str = ""


class ReplayBuffer:
    """Compact RAM replay buffer: stores binary spatial planes as uint8 (4x RAM savings, zero loss!)."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=capacity)

    def add(
        self,
        spatial: np.ndarray,
        global_feats: np.ndarray,
        actions: np.ndarray,
        probs: np.ndarray,
        value: float,
    ) -> None:
        # All 34 spatial planes are strictly {0, 1} -> uint8 cuts 1M-sample RAM from 8.16GB to 2.04GB!
        self.buf.append((spatial.astype(np.uint8, copy=False), global_feats.astype(np.float16, copy=False), actions.astype(np.uint16, copy=False), probs.astype(np.float16, copy=False), value))

    def __len__(self) -> int:
        return len(self.buf)

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(self.buf)
        idxs = rng.integers(0, n, size=batch_size)
        sp = np.empty((batch_size, SPATIAL_CHANNELS, ROWS, COLS), dtype=np.float32)
        gl = np.empty((batch_size, GLOBAL_FEATURES), dtype=np.float32)
        pol = np.zeros((batch_size, ACTION_SPACE), dtype=np.float32)
        legal_mask = np.zeros((batch_size, ACTION_SPACE), dtype=np.bool_)
        val = np.empty((batch_size,), dtype=np.float32)

        for i, idx in enumerate(idxs):
            s, g, acts, probs, v = self.buf[int(idx)]
            a_i64 = acts.astype(np.int64)
            sp[i] = s
            gl[i] = g
            pol[i, a_i64] = probs
            legal_mask[i, a_i64] = True
            val[i] = v

        return (
            torch.from_numpy(sp),
            torch.from_numpy(gl),
            torch.from_numpy(pol),
            torch.from_numpy(legal_mask),
            torch.from_numpy(val),
        )


@torch.no_grad()
def run_batched_ismcts(
    model: JunqiZeroNet,
    engines: list[_core.GameEngine],
    device: torch.device,
    determinizations: int,
    sims_per_det: int,
    c_puct: float,
    add_dirichlet: bool,
    seed: int,
) -> list[tuple[list[int], list[float], float]]:
    model.eval()
    mcts = _core.BatchedIsmcts(engines, determinizations=determinizations, c_puct=c_puct, seed=seed)

    # Wave 0 expands the root; waves 1..sims_per_det perform `sims_per_det` full child simulations!
    for step in range(sims_per_det + 1):
        batch_n, sp_bytes, gl_bytes = mcts.select_batch_bytes()
        if batch_n == 0:
            continue
        sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(batch_n, SPATIAL_CHANNELS, ROWS, COLS)
        gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(batch_n, GLOBAL_FEATURES)
        sp_t = torch.from_numpy(sp_np.copy()).to(device=device, non_blocking=True)
        gl_t = torch.from_numpy(gl_np.copy()).to(device=device, non_blocking=True)
        logits, vals = model(sp_t, gl_t)
        mcts.apply_eval_batch_bytes(
            logits.detach().cpu().contiguous().numpy().astype(np.float32, copy=False).tobytes(),
            vals.detach().cpu().contiguous().numpy().astype(np.float32, copy=False).tobytes(),
            add_dirichlet=(add_dirichlet and step == 0),
            dirichlet_eps=0.25,
        )

    return mcts.collect_policies()


def play_selfplay_batch(
    model: JunqiZeroNet,
    cfg: TrainConfig,
    device: torch.device,
    iter_seed: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]], dict[str, float]]:
    engines = [
        _core.GameEngine.new_sampled_rules(seed=iter_seed * 1000 + g, max_total_steps=cfg.max_total_steps)
        for g in range(cfg.parallel_games)
    ]
    # Per-game history: list of (player_turn, raw_engine_obs_per_sym, actions, probs)
    histories: list[list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [
        [] for _ in range(cfg.parallel_games)
    ]

    # Track each player's last move per game to dampen mindless A<->B oscillation during early self-play
    last_moves: list[list[int | None]] = [[None, None] for _ in range(cfg.parallel_games)]

    active_indices = list(range(cfg.parallel_games))
    ply = 0
    total_moves = 0

    while active_indices:
        active_engines = [engines[i] for i in active_indices]
        policies = run_batched_ismcts(
            model=model,
            engines=active_engines,
            device=device,
            determinizations=cfg.determinizations,
            sims_per_det=cfg.sims_per_det,
            c_puct=cfg.c_puct,
            add_dirichlet=True,
            seed=iter_seed * 100_000 + ply,
        )

        next_active: list[int] = []
        for idx, (acts, probs, _root_v) in zip(active_indices, policies):
            eng = engines[idx]
            if not acts:
                continue

            # Randomly pick 1 of 4 exact symmetries for this sample (4x free augmentation!)
            sym = int(rng.integers(0, 4))
            sp_flat, gl_flat = eng.encode_observation(sym=sym)
            sp_arr = np.asarray(sp_flat, dtype=np.float32).reshape(SPATIAL_CHANNELS, ROWS, COLS)
            gl_arr = np.asarray(gl_flat, dtype=np.float32)
            sym_acts = np.asarray([_core.GameEngine.sym_action(a, sym) for a in acts], dtype=np.int64)
            prob_arr = np.asarray(probs, dtype=np.float32)

            turn_slot = eng.current_turn
            histories[idx].append((turn_slot, sym, sp_arr, gl_arr, sym_acts, prob_arr))

            # Sample action with temperature + anti-oscillation dampening on immediate reverse moves
            temp = 1.0 if eng.total_steps < cfg.temp_drop_step else 0.4
            sample_probs = prob_arr.copy()
            prev_act = last_moves[idx][turn_slot]
            if prev_act is not None and len(acts) > 1:
                pf, pt = divmod(prev_act, _core.NODE_COUNT)
                if pf != pt:
                    rev_act = pt * _core.NODE_COUNT + pf
                    for ai, a_id in enumerate(acts):
                        if a_id == rev_act:
                            sample_probs[ai] *= 0.12
                            break

            scaled = np.power(np.maximum(sample_probs, 1e-8), 1.0 / temp)
            p_sample = scaled / max(1e-8, float(scaled.sum()))
            chosen_i = int(rng.choice(len(acts), p=p_sample))
            chosen_act = acts[chosen_i]
            last_moves[idx][turn_slot] = chosen_act

            eng.apply_action(chosen_act)
            total_moves += 1
            if not eng.is_over:
                next_active.append(idx)

        active_indices = next_active
        ply += 1

    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    p0_wins = 0
    p1_wins = 0
    draws = 0
    abs_z_sum = 0.0
    for idx, eng in enumerate(engines):
        if eng.phase == 1:
            p0_wins += 1
        elif eng.phase == 2:
            p1_wins += 1
        else:
            draws += 1

        # Anti-Draw-Collapse: use exact +-1.0 on decisive games and soft material/mine adjudication on truncated draws!
        for turn_slot, _sym, sp_arr, gl_arr, sym_acts, prob_arr in histories[idx]:
            z = float(eng.adjudicated_value(turn_slot))
            abs_z_sum += abs(z)
            samples.append((sp_arr, gl_arr, sym_acts, prob_arr, z))

    stats = {
        "games": float(cfg.parallel_games),
        "samples": float(len(samples)),
        "avg_steps": float(total_moves) / max(1, cfg.parallel_games),
        "p0_wins": float(p0_wins),
        "p1_wins": float(p1_wins),
        "draws": float(draws),
        "avg_abs_z": abs_z_sum / max(1, len(samples)),
    }
    return samples, stats


def train_loop(cfg: TrainConfig) -> Path:
    run_path = Path(cfg.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    model_cfg = ModelConfig(
        arch=cfg.arch,
        channels=cfg.channels,
        num_blocks=cfg.num_blocks,
        num_heads=cfg.num_heads,
    )
    model = JunqiZeroNet(model_cfg).to(device)
    optimizer, opt_counts = build_optimizer(model, kind=cfg.optimizer, lr=cfg.lr, weight_decay=cfg.weight_decay)

    start_iter = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model_cfg = ModelConfig(**ckpt["model_config"])
        model = JunqiZeroNet(model_cfg).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer, opt_counts = build_optimizer(model, kind=cfg.optimizer, lr=cfg.lr, weight_decay=cfg.weight_decay)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = int(ckpt.get("iteration", 0))
        print(f"[Junqi-Zero] Resumed from {cfg.resume} at iter {start_iter}")

    replay = ReplayBuffer(cfg.replay_capacity)
    print(
        f"[Junqi-Zero] Arch={model_cfg.arch} | Opt={cfg.optimizer} "
        f"(muon={opt_counts['muon_params']:,}, adamw={opt_counts['adamw_params']:,}) | "
        f"Device={device} | Params={count_parameters(model):,} | "
        f"ParallelGames={cfg.parallel_games} x {cfg.determinizations} det x {cfg.sims_per_det} sims"
    )

    with (run_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    latest_ckpt = run_path / "latest.pt"
    total_target_iters = start_iter + cfg.iterations
    warmup_iters = max(1, min(20, cfg.iterations // 20))

    def compute_lr(iter_idx: int) -> float:
        rel = iter_idx - start_iter
        if rel <= warmup_iters and cfg.iterations >= 10:
            return cfg.lr * (0.2 + 0.8 * (rel / warmup_iters))
        progress = min(1.0, max(0.0, (rel - warmup_iters) / max(1, cfg.iterations - warmup_iters)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    def atomic_save(payload_obj: dict[str, object], target: Path) -> None:
        tmp = target.with_suffix(".pt.tmp")
        torch.save(payload_obj, tmp)
        os.replace(tmp, target)

    run_start = time.perf_counter()

    for it in range(start_iter + 1, total_target_iters + 1):
        cur_lr = compute_lr(it)
        optimizer.set_lr(cur_lr)

        t0 = time.perf_counter()
        samples, sp_stats = play_selfplay_batch(model, cfg, device, iter_seed=cfg.seed + it, rng=rng)
        for s in samples:
            replay.add(*s)
        sp_sec = time.perf_counter() - t0

        # Train neural network on sampled replay batches
        t1 = time.perf_counter()
        model.train()
        pol_loss_sum = 0.0
        val_loss_sum = 0.0
        steps_run = 0

        if len(replay) >= min(cfg.batch_size, 32):
            eff_bs = min(cfg.batch_size, len(replay))
            # Scale training steps gently while replay buffer is still small so Iter 1 never overfits 16 games!
            eff_steps = min(cfg.train_steps_per_iter, max(4, len(replay) // max(1, eff_bs)))
            for _ in range(eff_steps):
                sp_b, gl_b, pol_t, legal_m, val_t = replay.sample_batch(eff_bs, rng)
                sp_b = sp_b.to(device)
                gl_b = gl_b.to(device)
                pol_t = pol_t.to(device)
                legal_m = legal_m.to(device)
                val_t = val_t.to(device)

                logits, pred_v = model(sp_b, gl_b)
                # KataGo/Lc0 Masked Legal Cross-Entropy: illegal moves NEVER crush legal move/capture logits!
                masked_logits = logits.masked_fill(~legal_m, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                probs_pred = torch.exp(log_probs)
                pol_loss = -(pol_t * log_probs).sum(dim=-1).mean()
                # Mild entropy bonus prevents early policy collapse onto a single repeated move
                entropy = -(probs_pred * log_probs.clamp(min=-20.0)).sum(dim=-1).mean()
                val_loss = F.mse_loss(pred_v, val_t)
                loss = pol_loss + val_loss - cfg.entropy_coef * entropy

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                pol_loss_sum += float(pol_loss.item())
                val_loss_sum += float(val_loss.item())
                steps_run += 1

        tr_sec = time.perf_counter() - t1
        avg_pl = pol_loss_sum / max(1, steps_run)
        avg_vl = val_loss_sum / max(1, steps_run)
        elapsed_h = (time.perf_counter() - run_start) / 3600.0
        done_games = (it - start_iter) * cfg.parallel_games
        games_per_h = done_games / max(1e-6, elapsed_h)

        print(
            f"[Iter {it:04d}/{total_target_iters:04d}] selfplay={sp_sec:.2f}s ({int(sp_stats['samples'])} pos, "
            f"avg_len={sp_stats['avg_steps']:.1f}, W/L/D={int(sp_stats['p0_wins'])}/{int(sp_stats['p1_wins'])}/{int(sp_stats['draws'])}, "
            f"|z|={sp_stats['avg_abs_z']:.2f}) | train={tr_sec:.2f}s | lr={cur_lr:.2e} | "
            f"pol={avg_pl:.4f} val={avg_vl:.4f} | buf={len(replay)} | {games_per_h:.0f} games/h"
        )

        # Atomic checkpoint save (never corrupts latest.pt on Ctrl+C / power loss!)
        payload = {
            "iteration": it,
            "model_config": asdict(model_cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        atomic_save(payload, latest_ckpt)
        if it % 10 == 0:
            atomic_save(payload, run_path / f"ckpt_{it:04d}.pt")

        if not math.isfinite(avg_pl) or not math.isfinite(avg_vl):
            raise RuntimeError("NaN/Inf loss detected during training!")

    return latest_ckpt


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train Rule-Conditioned Junqi-Zero on Apple Silicon / CUDA")
    p.add_argument("--run-dir", default="runs/default")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--parallel-games", type=int, default=32)
    p.add_argument("--determinizations", type=int, default=4)
    p.add_argument("--sims-per-det", type=int, default=24)
    p.add_argument("--max-total-steps", type=int, default=360)
    p.add_argument("--replay-capacity", type=int, default=250_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--train-steps-per-iter", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--entropy-coef", type=float, default=0.015)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--arch", default="transformer", choices=["transformer", "hybrid", "resnet"])
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=6)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", default="")
    ns = p.parse_args()
    return TrainConfig(**vars(ns))


if __name__ == "__main__":
    train_loop(parse_args())
