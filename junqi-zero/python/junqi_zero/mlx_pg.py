"""Pure 0-Search Transformer PPO Self-Evolution Trainer (Apple Silicon Native MLX).

Eliminates MCTS search during training so the deployed 0-search Transformer intuition directly
optimizes terminal win/loss/draw rewards at ~10-20x higher throughput than MCTS self-play!

Key anti-collapse safeguards:
1. Reference KL anchoring (`kl_coef * KL(pi_theta || pi_ref)`) to the starting checkpoint.
2. Historical opponent pool (35% games vs frozen snapshots incl. starting anchor) to prevent cyclic drift.
3. Exact terminal rewards from Rust `adjudicated_value` (penalizes repetition draws & passive stalling).
4. Optional periodic pure 0-search Arena check against the frozen starting anchor checkpoint.
5. Full `.pt` checkpoint interoperability with `eval_arena.py`, `export_onnx.py`, and pure-TS browser runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import _core
from .eval_arena import _classify_draw, _classify_win, _logits_to_legal_policies
from .mlx_model import (
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from .mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from .model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


@dataclass
class PGConfig:
    resume: str = ""
    init_random: bool = False
    channels: int = 128
    num_blocks: int = 8
    num_heads: int = 8
    run_dir: str = "runs/m3max_tf_v3_pg"
    iterations: int = 120
    parallel_games: int = 256
    max_total_steps: int = 400
    batch_size: int = 512
    ppo_epochs: int = 1
    max_steps_per_iter: int = 96
    lr: float = 5e-5
    min_lr_ratio: float = 0.2
    optimizer: str = "muon"
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    gamma: float = 0.999
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    kl_coef: float = 0.04
    entropy_coef: float = 0.01
    sample_temp: float = 1.0
    opening_temp: float = 1.0
    opening_plies: int = 8
    opp_pool_prob: float = 0.35
    opp_pool_size: int = 6
    snapshot_every: int = 10
    save_every: int = 10
    eval_every: int = 10
    eval_pairs: int = 100
    seed: int = 2026
    fp16_rollout: bool = True
    bf16_train: bool = True
    continuous: bool = True


def _sample_actions_from_logits(
    logits_np: np.ndarray,
    legal_list: list[list[int]],
    temperature: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[float]]:
    chosen: list[int] = []
    old_lps: list[float] = []
    inv_t = 1.0 / max(1e-3, temperature)

    for i, acts in enumerate(legal_list):
        if not acts:
            chosen.append(-1)
            old_lps.append(0.0)
            continue
        row = logits_np[i]
        raw = np.asarray([row[a] for a in acts], dtype=np.float32) * inv_t
        raw -= float(np.max(raw))
        log_z = float(np.log(np.sum(np.exp(np.clip(raw, -40.0, 0.0)))))
        log_probs = raw - log_z
        probs = np.exp(np.clip(log_probs, -40.0, 0.0))
        probs_sum = float(np.sum(probs))
        if probs_sum > 0.0 and math.isfinite(probs_sum):
            probs /= probs_sum
            idx = int(rng.choice(len(acts), p=probs))
        else:
            idx = int(rng.integers(0, len(acts)))
            log_probs = np.full(len(acts), -math.log(len(acts)), dtype=np.float32)
        chosen.append(acts[idx])
        old_lps.append(float(log_probs[idx]))
    return chosen, old_lps


def _encode_engines(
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


def _compute_gae(
    values: list[float],
    terminal_z: float,
    gamma: float,
    lam: float,
) -> tuple[list[float], list[float]]:
    n = len(values)
    adv = [0.0] * n
    ret = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        is_last = t == n - 1
        r = terminal_z if is_last else 0.0
        next_v = 0.0 if is_last else values[t + 1]
        delta = r + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        ret[t] = gae + values[t]
    return adv, ret


class ContinuousRolloutPool:
    """Always-full rolling Rust `PgEnvBatch` pool that eliminates tail small-batch GPU waste.

    Whenever a game finishes, its slot is immediately reset in-place with a fresh sampled-rule game,
    keeping the forward batch ~100% saturated every single ply (`~215` plies per 256 completed games
    instead of waiting `400` plies for the slowest 1-2 games!).
    """

    def __init__(self, cfg: PGConfig, seed: int, opp_runners: list[MlxInferenceRunner], rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.n_slots = cfg.parallel_games
        self.env = _core.PgEnvBatch(self.n_slots, seed=seed, max_total_steps=cfg.max_total_steps, mutual_draw=False)
        self.reset_counter = seed * 10000 + self.n_slots
        self.opp_idx: list[int] = [-1] * self.n_slots
        self.learner_is_p0: list[bool] = [True] * self.n_slots
        self.slot_ply: list[int] = [0] * self.n_slots
        self.trajs: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]]]] = [
            [[], []] for _ in range(self.n_slots)
        ]
        for i in range(self.n_slots):
            self._assign_slot(i, opp_runners, rng)

    def _assign_slot(self, slot: int, opp_runners: list[MlxInferenceRunner], rng: np.random.Generator) -> None:
        self.reset_counter += 1
        if opp_runners and rng.random() < self.cfg.opp_pool_prob:
            self.opp_idx[slot] = int(rng.integers(0, len(opp_runners)))
            self.learner_is_p0[slot] = bool(self.reset_counter % 2 == 0)
        else:
            self.opp_idx[slot] = -1
            self.learner_is_p0[slot] = True
        self.slot_ply[slot] = 0
        self.trajs[slot] = [[], []]

    def collect(
        self,
        learner_runner: MlxInferenceRunner,
        opp_runners: list[MlxInferenceRunner],
        target_games: int,
        rng: np.random.Generator,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        cfg = self.cfg
        env = self.env
        sp_list: list[np.ndarray] = []
        gl_list: list[np.ndarray] = []
        act_list: list[int] = []
        legal_rows: list[np.ndarray] = []
        old_lp_list: list[float] = []
        adv_list: list[float] = []
        ret_list: list[float] = []

        games_done = 0
        wins = losses = draws = 0
        win_flag = win_no_mov = win_stale = 0
        draw_rep = draw_no_cap = draw_step_cap = draw_mutual = 0
        total_steps_sum = 0
        abs_z_sum = 0.0
        pool_wins = pool_losses = pool_draws = 0
        z_denom = 0
        open_p = cfg.opening_plies

        while games_done < target_games:
            active, turns = env.active_indices_and_turns()
            if not active:
                break

            l_open: list[int] = []
            l_open_t: list[int] = []
            l_main: list[int] = []
            l_main_t: list[int] = []
            opp_grps: dict[int, list[int]] = {}
            opp_open: dict[int, list[int]] = {}

            for gi, turn in zip(active, turns):
                oi = self.opp_idx[gi]
                is_open = self.slot_ply[gi] < open_p
                if oi < 0 or (turn == 0) == self.learner_is_p0[gi]:
                    if is_open:
                        l_open.append(gi)
                        l_open_t.append(turn)
                    else:
                        l_main.append(gi)
                        l_main_t.append(turn)
                else:
                    if is_open:
                        opp_open.setdefault(oi, []).append(gi)
                    else:
                        opp_grps.setdefault(oi, []).append(gi)

            # Merge learner opening & main turns into ONE single full GPU batch when temperatures match!
            if cfg.opening_temp == cfg.sample_temp:
                merged = l_open + l_main
                merged_t = l_open_t + l_main_t
                l_groups = ((merged, merged_t, cfg.sample_temp),) if merged else ()
            else:
                l_groups = tuple(
                    g for g in ((l_open, l_open_t, cfg.opening_temp), (l_main, l_main_t, cfg.sample_temp)) if g[0]
                )

            for grp, gturns, temp in l_groups:
                b = len(grp)
                sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(grp)
                sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
                gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES)
                offsets = np.frombuffer(off_bytes, dtype=np.uint32)
                acts_flat = np.frombuffer(act_bytes, dtype=np.uint16)

                logits_mx, vals_mx = learner_runner._forward(mx.array(sp_np), mx.array(gl_np))
                mx.eval(logits_mx, vals_mx)
                logits_np = np.asarray(logits_mx, dtype=np.float32)
                vals_np = np.asarray(vals_mx, dtype=np.float32)

                ch_bytes, lp_bytes = env.sample_and_step(
                    grp, logits_np.tobytes(), ACTION_SPACE, off_bytes, act_bytes, temp
                )
                chosen = np.frombuffer(ch_bytes, dtype=np.int32)
                old_lps = np.frombuffer(lp_bytes, dtype=np.float32)

                for k in range(b):
                    act = int(chosen[k])
                    if act < 0:
                        continue
                    gi = grp[k]
                    turn = gturns[k]
                    p0 = int(offsets[k])
                    p1 = int(offsets[k + 1])
                    # Copy per-row compact array so completed game frees entire ply buffer promptly
                    self.trajs[gi][turn].append(
                        (sp_np[k].copy(), gl_np[k].copy(), acts_flat[p0:p1].copy(), act, float(old_lps[k]), float(vals_np[k]))
                    )
                    self.slot_ply[gi] += 1

            for o_dict, o_temp in ((opp_open, 0.5), (opp_grps, 0.35)):
                for oi, grp in o_dict.items():
                    b = len(grp)
                    sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(grp)
                    sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
                    gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES)
                    logits_mx, _ = opp_runners[oi]._forward(mx.array(sp_np), mx.array(gl_np))
                    mx.eval(logits_mx)
                    logits_np = np.asarray(logits_mx, dtype=np.float32)
                    env.sample_and_step(grp, logits_np.tobytes(), ACTION_SPACE, off_bytes, act_bytes, o_temp)
                    for gi in grp:
                        self.slot_ply[gi] += 1

            # Harvest finished slots & IMMEDIATELY refill them with fresh games (batch stays 100% full!)
            finished = env.harvest_and_reset(self.reset_counter, cfg.max_total_steps)
            for slot, phase, win_cause, draw_cause, total_steps, z0, z1 in finished:
                games_done += 1
                total_steps_sum += int(total_steps)
                if phase in (1, 2):
                    if phase == 1:
                        wins += 1
                    else:
                        losses += 1
                    if win_cause == 1:
                        win_flag += 1
                    elif win_cause == 2:
                        win_no_mov += 1
                    elif win_cause == 3:
                        win_stale += 1
                else:
                    draws += 1
                    if draw_cause == 1:
                        draw_rep += 1
                    elif draw_cause == 2:
                        draw_no_cap += 1
                    elif draw_cause == 5:
                        draw_mutual += 1
                    else:
                        draw_step_cap += 1

                if self.opp_idx[slot] >= 0:
                    l_slot = 0 if self.learner_is_p0[slot] else 1
                    if phase in (1, 2):
                        if (phase == 1) == (l_slot == 0):
                            pool_wins += 1
                        else:
                            pool_losses += 1
                    else:
                        pool_draws += 1

                for pslot, z in ((0, float(z0)), (1, float(z1))):
                    t_list = self.trajs[slot][pslot]
                    if not t_list:
                        continue
                    z_denom += 1
                    abs_z_sum += abs(z)
                    vals = [step[5] for step in t_list]
                    advs, rets = _compute_gae(vals, z, cfg.gamma, cfg.gae_lambda)
                    for k, (s_arr, g_arr, acts, act_id, old_lp, _v) in enumerate(t_list):
                        sp_list.append(s_arr)
                        gl_list.append(g_arr)
                        legal_rows.append(acts)
                        act_list.append(act_id)
                        old_lp_list.append(old_lp)
                        adv_list.append(advs[k])
                        ret_list.append(rets[k])

                self._assign_slot(slot, opp_runners, rng)

        n_samples = len(act_list)
        adv_arr = np.asarray(adv_list, dtype=np.float32)
        if n_samples > 1:
            adv_arr = (adv_arr - float(adv_arr.mean())) / (float(adv_arr.std()) + 1e-6)

        leg_offsets = np.empty((n_samples + 1,), dtype=np.int64)
        leg_offsets[0] = 0
        for i, a_row in enumerate(legal_rows):
            leg_offsets[i + 1] = leg_offsets[i] + a_row.shape[0]
        leg_acts = np.concatenate(legal_rows, axis=0) if n_samples > 0 else np.zeros((0,), dtype=np.uint16)

        batch = {
            "sp": np.stack(sp_list, axis=0).astype(np.float32, copy=False) if n_samples > 0 else np.zeros((0, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32),
            "gl": np.stack(gl_list, axis=0).astype(np.float32, copy=False) if n_samples > 0 else np.zeros((0, GLOBAL_FEATURES), dtype=np.float32),
            "leg_off": leg_offsets,
            "leg_act": leg_acts,
            "act": np.asarray(act_list, dtype=np.int32),
            "old_lp": np.asarray(old_lp_list, dtype=np.float32),
            "adv": adv_arr,
            "ret": np.asarray(ret_list, dtype=np.float32),
        }
        z_denom = max(1, z_denom)
        stats = {
            "games": float(games_done),
            "samples": float(n_samples),
            "avg_len": total_steps_sum / max(1, games_done),
            "wins": float(wins),
            "losses": float(losses),
            "draws": float(draws),
            "win_flag": float(win_flag),
            "win_no_mov": float(win_no_mov),
            "win_stale": float(win_stale),
            "draw_rep": float(draw_rep),
            "draw_no_cap": float(draw_no_cap),
            "draw_step_cap": float(draw_step_cap),
            "draw_mutual": float(draw_mutual),
            "abs_z": abs_z_sum / z_denom,
            "pool_games": float(pool_wins + pool_losses + pool_draws),
            "pool_wins": float(pool_wins),
            "pool_losses": float(pool_losses),
            "pool_draws": float(pool_draws),
        }
        return batch, stats


def collect_pg_rollout(
    learner_runner: MlxInferenceRunner,
    opp_runners: list[MlxInferenceRunner],
    cfg: PGConfig,
    iter_seed: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Plays `cfg.parallel_games` pure 0-search games using zero-copy Rust `PgEnvBatch`."""
    n_games = cfg.parallel_games
    env = _core.PgEnvBatch(n_games, seed=iter_seed, max_total_steps=cfg.max_total_steps, mutual_draw=False)

    # Assign opponent pool index (-1 = self-play, >=0 = index into opp_runners)
    opp_idx: list[int] = []
    learner_is_p0: list[bool] = []
    for i in range(n_games):
        if opp_runners and rng.random() < cfg.opp_pool_prob:
            opp_idx.append(int(rng.integers(0, len(opp_runners))))
            learner_is_p0.append(bool((i + iter_seed) % 2 == 0))
        else:
            opp_idx.append(-1)
            learner_is_p0.append(True)

    # Per-game, per-slot compact trajectory records (zero Python float-list boxing!)
    trajs: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]]]] = [
        [[], []] for _ in range(n_games)
    ]

    sp_stride = SPATIAL_CHANNELS * NODE_COUNT
    active = env.active_indices()
    ply = 0

    while active:
        turns = env.current_turns(active)
        learner_grp: list[int] = []
        learner_turns: list[int] = []
        opp_grps: dict[int, list[int]] = {}
        for gi, turn in zip(active, turns):
            oi = opp_idx[gi]
            if oi < 0 or (turn == 0) == learner_is_p0[gi]:
                learner_grp.append(gi)
                learner_turns.append(turn)
            else:
                opp_grps.setdefault(oi, []).append(gi)

        # Learner turns (zero-copy Rust encode -> GPU FP16 forward -> Rust sample+step)
        if learner_grp:
            b = len(learner_grp)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(learner_grp)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES)
            offsets = np.frombuffer(off_bytes, dtype=np.uint32)
            acts_flat = np.frombuffer(act_bytes, dtype=np.uint16)

            logits_mx, vals_mx = learner_runner._forward(mx.array(sp_np), mx.array(gl_np))
            mx.eval(logits_mx, vals_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            vals_np = np.asarray(vals_mx, dtype=np.float32)

            temp = cfg.opening_temp if ply < cfg.opening_plies else cfg.sample_temp
            ch_bytes, lp_bytes = env.sample_and_step(
                learner_grp, logits_np.tobytes(), ACTION_SPACE, off_bytes, act_bytes, temp
            )
            chosen = np.frombuffer(ch_bytes, dtype=np.int32)
            old_lps = np.frombuffer(lp_bytes, dtype=np.float32)

            # Copy per-row views cleanly so each stored trajectory slice stays compact
            for k in range(b):
                act = int(chosen[k])
                if act < 0:
                    continue
                gi = learner_grp[k]
                turn = learner_turns[k]
                p0 = int(offsets[k])
                p1 = int(offsets[k + 1])
                trajs[gi][turn].append(
                    (sp_np[k], gl_np[k], acts_flat[p0:p1], act, float(old_lps[k]), float(vals_np[k]))
                )

        # Frozen opponent pool turns (zero trajectory allocation)
        o_temp = 0.5 if ply < cfg.opening_plies else 0.35
        for oi, grp in opp_grps.items():
            b = len(grp)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(grp)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES)
            logits_mx, _ = opp_runners[oi]._forward(mx.array(sp_np), mx.array(gl_np))
            mx.eval(logits_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            env.sample_and_step(grp, logits_np.tobytes(), ACTION_SPACE, off_bytes, act_bytes, o_temp)

        active = env.active_indices()
        ply += 1

    # Tally game statistics & pack compact CSR PPO batch (skips giant 600MB dense legal matrix!)
    summaries = env.game_summaries()
    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    act_list: list[int] = []
    legal_rows: list[np.ndarray] = []
    old_lp_list: list[float] = []
    adv_list: list[float] = []
    ret_list: list[float] = []

    wins = losses = draws = 0
    win_flag = win_no_mov = win_stale = 0
    draw_rep = draw_no_cap = draw_step_cap = draw_mutual = 0
    total_steps_sum = 0
    abs_z_sum = 0.0
    pool_wins = pool_losses = pool_draws = 0
    z_denom = 0

    for gi, (phase, win_cause, draw_cause, total_steps, z0, z1) in enumerate(summaries):
        total_steps_sum += int(total_steps)
        if phase in (1, 2):
            if phase == 1:
                wins += 1
            else:
                losses += 1
            if win_cause == 1:
                win_flag += 1
            elif win_cause == 2:
                win_no_mov += 1
            elif win_cause == 3:
                win_stale += 1
        else:
            draws += 1
            if draw_cause == 1:
                draw_rep += 1
            elif draw_cause == 2:
                draw_no_cap += 1
            elif draw_cause == 5:
                draw_mutual += 1
            else:
                draw_step_cap += 1

        if opp_idx[gi] >= 0:
            l_slot = 0 if learner_is_p0[gi] else 1
            if phase in (1, 2):
                if (phase == 1) == (l_slot == 0):
                    pool_wins += 1
                else:
                    pool_losses += 1
            else:
                pool_draws += 1

        for slot, z in ((0, float(z0)), (1, float(z1))):
            t_list = trajs[gi][slot]
            if not t_list:
                continue
            z_denom += 1
            abs_z_sum += abs(z)
            vals = [step[5] for step in t_list]
            advs, rets = _compute_gae(vals, z, cfg.gamma, cfg.gae_lambda)
            for k, (s_arr, g_arr, acts, act_id, old_lp, _v) in enumerate(t_list):
                sp_list.append(s_arr)
                gl_list.append(g_arr)
                legal_rows.append(acts)
                act_list.append(act_id)
                old_lp_list.append(old_lp)
                adv_list.append(advs[k])
                ret_list.append(rets[k])

    n_samples = len(act_list)
    adv_arr = np.asarray(adv_list, dtype=np.float32)
    if n_samples > 1:
        adv_arr = (adv_arr - float(adv_arr.mean())) / (float(adv_arr.std()) + 1e-6)

    # Compact CSR legal storage (uses ~15MB instead of ~175MB dense bool matrix!)
    leg_offsets = np.empty((n_samples + 1,), dtype=np.int64)
    leg_offsets[0] = 0
    for i, a_row in enumerate(legal_rows):
        leg_offsets[i + 1] = leg_offsets[i] + a_row.shape[0]
    leg_acts = np.concatenate(legal_rows, axis=0) if n_samples > 0 else np.zeros((0,), dtype=np.uint16)

    batch = {
        "sp": np.stack(sp_list, axis=0).astype(np.float32, copy=False) if n_samples > 0 else np.zeros((0, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32),
        "gl": np.stack(gl_list, axis=0).astype(np.float32, copy=False) if n_samples > 0 else np.zeros((0, GLOBAL_FEATURES), dtype=np.float32),
        "leg_off": leg_offsets,
        "leg_act": leg_acts,
        "act": np.asarray(act_list, dtype=np.int32),
        "old_lp": np.asarray(old_lp_list, dtype=np.float32),
        "adv": adv_arr,
        "ret": np.asarray(ret_list, dtype=np.float32),
    }

    z_denom = max(1, z_denom)
    _ = sp_stride
    stats = {
        "games": float(n_games),
        "samples": float(n_samples),
        "avg_len": total_steps_sum / max(1, n_games),
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_flag": float(win_flag),
        "win_no_mov": float(win_no_mov),
        "win_stale": float(win_stale),
        "draw_rep": float(draw_rep),
        "draw_no_cap": float(draw_no_cap),
        "draw_step_cap": float(draw_step_cap),
        "draw_mutual": float(draw_mutual),
        "abs_z": abs_z_sum / z_denom,
        "pool_games": float(pool_wins + pool_losses + pool_draws),
        "pool_wins": float(pool_wins),
        "pool_losses": float(pool_losses),
        "pool_draws": float(pool_draws),
    }
    return batch, stats


def _fast_pure_arena(
    runner_a: MlxInferenceRunner,
    runner_b: MlxInferenceRunner,
    pairs: int,
    seed: int,
    max_total_steps: int,
) -> dict[str, float]:
    """Ultra-fast pure 0-search paired arena directly reusing already-compiled MLX runners."""
    engines: list[_core.GameEngine] = []
    a_is_p0: list[bool] = []
    for i in range(pairs):
        e1 = _core.GameEngine.new_sampled_rules(seed=seed + i, max_total_steps=max_total_steps)
        e2 = e1.clone_engine()
        engines.extend([e1, e2])
        a_is_p0.extend([True, False])

    active = list(range(len(engines)))
    rng = np.random.default_rng(seed + 77)
    ply = 0
    while active:
        grp_a = [i for i in active if (engines[i].current_turn == 0) == a_is_p0[i]]
        grp_b = [i for i in active if (engines[i].current_turn == 0) != a_is_p0[i]]
        for grp, runner in ((grp_a, runner_a), (grp_b, runner_b)):
            if not grp:
                continue
            sp_np, gl_np, legal_list = _encode_engines([engines[i] for i in grp])
            logits_mx, vals_mx = runner._forward(mx.array(sp_np), mx.array(gl_np))
            mx.eval(logits_mx, vals_mx)
            pols = _logits_to_legal_policies(
                np.asarray(logits_mx, dtype=np.float32),
                np.asarray(vals_mx, dtype=np.float32),
                legal_list,
            )
            for gi, (acts, probs, _) in zip(grp, pols):
                if not acts:
                    continue
                if ply < 12:
                    p = np.power(np.maximum(np.asarray(probs, dtype=np.float32), 1e-8), 1.0 / 0.35)
                    p /= p.sum()
                    act = acts[int(rng.choice(len(acts), p=p))]
                else:
                    act = acts[int(np.argmax(probs))]
                engines[gi].apply_action(act)
        active = [i for i in active if not engines[i].is_over]
        ply += 1

    a_w = b_w = dr = rep = 0
    for i, eng in enumerate(engines):
        if eng.phase in (1, 2):
            if (eng.phase == 1) == a_is_p0[i]:
                a_w += 1
            else:
                b_w += 1
        else:
            dr += 1
            if _classify_draw(eng, max_total_steps) == "rep":
                rep += 1
    tot = max(1, len(engines))
    score = (a_w + 0.5 * dr) / tot
    clamped = min(0.995, max(0.005, score))
    elo = -400.0 * math.log10(1.0 / clamped - 1.0)
    return {"w": float(a_w), "l": float(b_w), "d": float(dr), "rep": float(rep), "score": score, "elo": elo}


def pg_train_loop(cfg: PGConfig) -> Path:
    run_path = Path(cfg.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    mx.random.seed(cfg.seed)
    # Cap MLX Metal allocator cache to prevent unbounded growth & macOS swap thrashing on long runs.
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)

    if cfg.init_random:
        model_cfg = ModelConfig(
            arch="transformer",
            channels=cfg.channels,
            num_blocks=cfg.num_blocks,
            num_heads=cfg.num_heads,
        )
        model = MlxJunqiZeroNet(model_cfg)
        mx.eval(model.parameters())
        start_iter = 0
        print(
            f"[Junqi-Zero PG] Initialized RANDOM RL-Zero model | "
            f"Arch={model_cfg.arch} ({model_cfg.num_blocks}L d={model_cfg.channels} H={model_cfg.num_heads}) | "
            f"Params={count_mlx_parameters(model):,} | Slots={cfg.parallel_games} | PURE RL-ZERO PPO"
        )
    else:
        if not cfg.resume:
            raise ValueError("Provide --resume <ckpt.pt> or pass --init-random for pure RL-Zero.")
        model, model_cfg, start_iter = load_pt_into_mlx(cfg.resume)
        print(
            f"[Junqi-Zero PG] Loaded anchor from {cfg.resume} (source iter={start_iter}) | "
            f"Arch={model_cfg.arch} ({model_cfg.num_blocks}L d={model_cfg.channels} H={model_cfg.num_heads}) | "
            f"Params={count_mlx_parameters(model):,} | Slots={cfg.parallel_games} | PURE 0-SEARCH PPO"
        )

    optimizer = MlxHybridMuonAdamW(model, kind=cfg.optimizer, weight_decay=cfg.weight_decay)
    learner_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner.sync_from(model)

    # Opponent pool always retains the original anchor at index 0; later slots are reused in-place (zero compile leak!)
    opp_runners: list[MlxInferenceRunner] = [anchor_runner]
    pool_write_cursor = 0

    # Reference model for exact KL(pi_theta || pi_ref) anchoring
    ref_runner = anchor_runner

    clip_eps = float(cfg.clip_eps)
    val_coef = float(cfg.value_coef)
    kl_coef = float(cfg.kl_coef)
    ent_coef = float(cfg.entropy_coef)
    use_bf16 = bool(cfg.bf16_train)

    def compute_ppo_loss(
        logits: mx.array,
        pred_v: mx.array,
        ref_logits: mx.array,
        legal_m: mx.array,
        act_idx: mx.array,
        old_lp: mx.array,
        adv: mx.array,
        ret: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
        logits32 = logits.astype(mx.float32)
        pred_v32 = pred_v.astype(mx.float32)
        ref_l32 = mx.stop_gradient(ref_logits.astype(mx.float32))

        neg_inf = mx.array(-1e9, dtype=mx.float32)
        masked_l = mx.where(legal_m, logits32, neg_inf)
        log_probs = masked_l - mx.logsumexp(masked_l, axis=-1, keepdims=True)
        probs = mx.exp(log_probs)

        masked_ref = mx.where(legal_m, ref_l32, neg_inf)
        ref_log_probs = masked_ref - mx.logsumexp(masked_ref, axis=-1, keepdims=True)

        new_lp = mx.take_along_axis(log_probs, act_idx[:, None], axis=-1).squeeze(-1)
        log_ratio = mx.clip(new_lp - old_lp, -10.0, 10.0)
        ratio = mx.exp(log_ratio)
        clipped = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        surr1 = ratio * adv
        surr2 = clipped * adv
        pol_loss = -mx.mean(mx.minimum(surr1, surr2))
        clip_frac = mx.mean((mx.abs(ratio - 1.0) > clip_eps).astype(mx.float32))

        zero = mx.array(0.0, dtype=mx.float32)
        safe_lp = mx.maximum(log_probs, -40.0)
        safe_ref_lp = mx.maximum(ref_log_probs, -40.0)
        kl_ref = mx.mean(mx.sum(mx.where(legal_m, probs * (safe_lp - safe_ref_lp), zero), axis=-1))
        entropy = -mx.mean(mx.sum(mx.where(legal_m, probs * safe_lp, zero), axis=-1))
        val_loss = mx.mean((pred_v32 - ret) ** 2)

        total = pol_loss + val_coef * val_loss + kl_coef * kl_ref - ent_coef * entropy
        return total, (pol_loss, val_loss, kl_ref, entropy, clip_frac)

    compile_state = [model.state, optimizer.state]

    if use_bf16:
        def loss_fn_bf16(
            fp32_params: Any,
            sp_b: mx.array,
            gl_b: mx.array,
            ref_logits: mx.array,
            legal_m: mx.array,
            act_idx: mx.array,
            old_lp: mx.array,
            adv: mx.array,
            ret: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16))
            return compute_ppo_loss(logits, pred_v, ref_logits, legal_m, act_idx, old_lp, adv, ret)

        vg_bf16 = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def compiled_pg_step(
            sp_b: mx.array,
            gl_b: mx.array,
            ref_logits: mx.array,
            legal_m: mx.array,
            act_idx: mx.array,
            old_lp: mx.array,
            adv: mx.array,
            ret: mx.array,
            lr_arr: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
            fp32_params = model.trainable_parameters()
            (_tot, metrics), grads = vg_bf16(fp32_params, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret)
            model.update(fp32_params)
            optimizer.apply_gradients(grads, model, lr_arr)
            return metrics
    else:
        def loss_fn_fp32(
            model_ref: MlxJunqiZeroNet,
            sp_b: mx.array,
            gl_b: mx.array,
            ref_logits: mx.array,
            legal_m: mx.array,
            act_idx: mx.array,
            old_lp: mx.array,
            adv: mx.array,
            ret: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
            logits, pred_v = model_ref(sp_b, gl_b)
            return compute_ppo_loss(logits, pred_v, ref_logits, legal_m, act_idx, old_lp, adv, ret)

        vg_fp32 = nn.value_and_grad(model, loss_fn_fp32)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def compiled_pg_step(
            sp_b: mx.array,
            gl_b: mx.array,
            ref_logits: mx.array,
            legal_m: mx.array,
            act_idx: mx.array,
            old_lp: mx.array,
            adv: mx.array,
            ret: mx.array,
            lr_arr: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
            (_tot, metrics), grads = vg_fp32(model, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret)
            optimizer.apply_gradients(grads, model, lr_arr)
            return metrics

    with (run_path / "pg_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    latest_ckpt = run_path / "latest.pt"
    run_start = time.perf_counter()
    total_games = 0
    warmup_iters = max(1, min(8, cfg.iterations // 15))

    def compute_lr(it: int) -> float:
        if it <= warmup_iters and cfg.iterations >= 10:
            return cfg.lr * (0.25 + 0.75 * (it / warmup_iters))
        prog = min(1.0, max(0.0, (it - warmup_iters) / max(1, cfg.iterations - warmup_iters)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    rollout_pool = ContinuousRolloutPool(cfg, cfg.seed, opp_runners, rng) if cfg.continuous else None

    for it in range(1, cfg.iterations + 1):
        cur_lr = compute_lr(it)
        lr_arr = mx.array(cur_lr, dtype=mx.float32)
        learner_runner.sync_from(model)

        t0 = time.perf_counter()
        if rollout_pool is not None:
            batch, stats = rollout_pool.collect(learner_runner, opp_runners, cfg.parallel_games, rng)
        else:
            batch, stats = collect_pg_rollout(learner_runner, opp_runners, cfg, iter_seed=cfg.seed + it, rng=rng)
        roll_sec = time.perf_counter() - t0
        total_games += int(stats["games"])

        t1 = time.perf_counter()
        n = batch["act"].shape[0]
        eff_bs = min(cfg.batch_size, n)
        pl_sum = vl_sum = kl_sum = ent_sum = cf_sum = 0.0
        steps_done = 0

        if n > 0:
            leg_off = batch["leg_off"]
            leg_act = batch["leg_act"]
            # Ping-pong double-buffered legal masks enable true CPU/GPU overlap via mx.async_eval!
            legal_bufs = [
                np.empty((eff_bs, ACTION_SPACE), dtype=np.bool_),
                np.empty((eff_bs, ACTION_SPACE), dtype=np.bool_),
            ]
            zero_ref = mx.zeros((eff_bs, ACTION_SPACE), dtype=mx.float32) if kl_coef == 0.0 else None
            pl_acc = mx.array(0.0, dtype=mx.float32)
            vl_acc = mx.array(0.0, dtype=mx.float32)
            kl_acc = mx.array(0.0, dtype=mx.float32)
            ent_acc = mx.array(0.0, dtype=mx.float32)
            cf_acc = mx.array(0.0, dtype=mx.float32)

            max_steps = cfg.max_steps_per_iter * cfg.ppo_epochs
            step_indices: list[np.ndarray] = []
            for _ep in range(cfg.ppo_epochs):
                perm = rng.permutation(n)
                for start in range(0, n, eff_bs):
                    if len(step_indices) >= max_steps:
                        break
                    idx = perm[start : start + eff_bs]
                    if idx.shape[0] >= min(16, eff_bs):
                        step_indices.append(idx)

            sp_all = batch["sp"]
            gl_all = batch["gl"]
            act_all = batch["act"]
            olp_all = batch["old_lp"]
            adv_all = batch["adv"]
            ret_all = batch["ret"]

            def _prep_step(slot_i: int, idx: np.ndarray) -> tuple[mx.array, ...]:
                cur_b = idx.shape[0]
                cur_leg = legal_bufs[slot_i & 1][:cur_b]
                cur_leg.fill(False)
                for row_i, pos_i in enumerate(idx):
                    p0 = int(leg_off[pos_i])
                    p1 = int(leg_off[pos_i + 1])
                    cur_leg[row_i, leg_act[p0:p1]] = True
                return (
                    mx.array(sp_all[idx]),
                    mx.array(gl_all[idx]),
                    mx.array(cur_leg),
                    mx.array(act_all[idx]),
                    mx.array(olp_all[idx]),
                    mx.array(adv_all[idx]),
                    mx.array(ret_all[idx]),
                )

            if step_indices:
                # Prefetch step 0, then overlap CPU prep of step i+1 with async GPU exec of step i!
                cur_pkg = _prep_step(0, step_indices[0])
                for si in range(len(step_indices)):
                    sp_mx, gl_mx, leg_mx, act_mx, olp_mx, adv_mx, ret_mx = cur_pkg
                    if kl_coef == 0.0:
                        cur_b = int(sp_mx.shape[0])
                        ref_logits = zero_ref[:cur_b] if cur_b < eff_bs else zero_ref
                    else:
                        ref_logits, _ = ref_runner._forward(sp_mx, gl_mx)

                    pl, vl, kl, ent, cf = compiled_pg_step(
                        sp_mx, gl_mx, ref_logits, leg_mx, act_mx, olp_mx, adv_mx, ret_mx, lr_arr
                    )
                    pl_acc = pl_acc + pl
                    vl_acc = vl_acc + vl
                    kl_acc = kl_acc + kl
                    ent_acc = ent_acc + ent
                    cf_acc = cf_acc + cf
                    mx.async_eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)
                    steps_done += 1
                    # Keep at most 4 steps in-flight so peak GPU/RSS memory stays tightly bounded!
                    if (si + 1) % 4 == 0:
                        mx.eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)

                    if si + 1 < len(step_indices):
                        cur_pkg = _prep_step(si + 1, step_indices[si + 1])

                mx.eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)
                pl_sum = float(pl_acc.item())
                vl_sum = float(vl_acc.item())
                kl_sum = float(kl_acc.item())
                ent_sum = float(ent_acc.item())
                cf_sum = float(cf_acc.item())

        tr_sec = time.perf_counter() - t1
        denom = max(1, steps_done)
        elapsed_h = (time.perf_counter() - run_start) / 3600.0
        gph = total_games / max(1e-6, elapsed_h)

        pool_str = ""
        if stats["pool_games"] > 0:
            pool_str = (
                f" | vsPool={int(stats['pool_wins'])}/{int(stats['pool_losses'])}/{int(stats['pool_draws'])}"
            )

        mem_mb = (mx.get_active_memory() + mx.get_cache_memory()) / (1024 * 1024)
        print(
            f"[PG {it:04d}/{cfg.iterations:04d}] "
            f"roll={roll_sec:.1f}s ({int(stats['samples'])} pos, avg={stats['avg_len']:.1f}, "
            f"D={int(stats['draws'])}[r={int(stats['draw_rep'])},nc={int(stats['draw_no_cap'])},sc={int(stats['draw_step_cap'])}]) | "
            f"tr={tr_sec:.1f}s ({steps_done}st) | lr={cur_lr:.2e} | "
            f"pol={pl_sum/denom:+.4f} val={vl_sum/denom:.4f} kl={kl_sum/denom:.4f} "
            f"ent={ent_sum/denom:.3f} clip={cf_sum/denom:.2f}{pool_str} | "
            f"mem={mem_mb:.0f}MB | {gph:.0f} games/h",
            flush=True,
        )

        # Save checkpoints
        save_mlx_as_pt(model, model_cfg, start_iter + it, latest_ckpt, extra={"pg_config": asdict(cfg)})
        if it % cfg.save_every == 0 or it == cfg.iterations:
            save_mlx_as_pt(
                model,
                model_cfg,
                start_iter + it,
                run_path / f"ckpt_{it:04d}.pt",
                extra={"pg_config": asdict(cfg)},
            )

        # Periodically snapshot into the historical opponent pool (keep anchor at slot 0; reuse slots in-place!)
        if cfg.snapshot_every > 0 and it % cfg.snapshot_every == 0:
            max_pool = max(2, cfg.opp_pool_size)
            if len(opp_runners) < max_pool:
                snap = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
                snap.sync_from(model)
                opp_runners.append(snap)
            else:
                # Overwrite oldest non-anchor slot in-place to avoid allocating/compiling new Metal runners forever
                ring_len = max_pool - 1
                target_slot = 1 + (pool_write_cursor % ring_len)
                opp_runners[target_slot].sync_from(model)
                pool_write_cursor += 1

        # Explicitly free rollout arrays & clear Metal cache every iter -> flat O(1) memory forever
        del batch
        if it % max(1, cfg.snapshot_every) == 0 or mx.get_cache_memory() > 1536 * 1024 * 1024:
            gc.collect()
        mx.clear_cache()

        # Periodic fast pure 0-search Arena check vs original anchor checkpoint
        if cfg.eval_every > 0 and (it % cfg.eval_every == 0 or it == cfg.iterations):
            learner_runner.sync_from(model)
            res = _fast_pure_arena(
                learner_runner,
                anchor_runner,
                pairs=cfg.eval_pairs,
                seed=90000 + it,
                max_total_steps=cfg.max_total_steps,
            )
            print(
                f"  --> [vs Anchor {cfg.eval_pairs * 2}g PURE 0-SEARCH] "
                f"W={int(res['w'])} L={int(res['l'])} D={int(res['d'])} (rep={int(res['rep'])}) | "
                f"Score={res['score']*100:.1f}% | ELO={res['elo']:+.1f}",
                flush=True,
            )

    return latest_ckpt


def parse_pg_args() -> PGConfig:
    p = argparse.ArgumentParser(description="Pure 0-Search Transformer PPO Self-Evolution (MLX)")
    p.add_argument("--resume", default="", help="Starting .pt checkpoint (also used as KL anchor)")
    p.add_argument("--init-random", action="store_true", help="Start from pure random weights (RL-Zero; pair with --kl-coef 0)")
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--run-dir", default="runs/m3max_tf_v3_pg")
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--parallel-games", type=int, default=256)
    p.add_argument("--max-total-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--max-steps-per-iter", type=int, default=96)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.2)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--sample-temp", type=float, default=1.0)
    p.add_argument("--opening-temp", type=float, default=1.0)
    p.add_argument("--opening-plies", type=int, default=8)
    p.add_argument("--opp-pool-prob", type=float, default=0.35)
    p.add_argument("--opp-pool-size", type=int, default=6)
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-fp16-rollout", action="store_true")
    p.add_argument("--no-bf16-train", action="store_true")
    p.add_argument("--no-continuous", action="store_true", help="Disable always-full rolling pool (use wave mode)")
    args = p.parse_args()
    return PGConfig(
        resume=args.resume,
        init_random=args.init_random,
        channels=args.channels,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        run_dir=args.run_dir,
        iterations=args.iterations,
        parallel_games=args.parallel_games,
        max_total_steps=args.max_total_steps,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        max_steps_per_iter=args.max_steps_per_iter,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        clip_eps=args.clip_eps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        value_coef=args.value_coef,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        sample_temp=args.sample_temp,
        opening_temp=args.opening_temp,
        opening_plies=args.opening_plies,
        opp_pool_prob=args.opp_pool_prob,
        opp_pool_size=args.opp_pool_size,
        snapshot_every=args.snapshot_every,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_pairs=args.eval_pairs,
        seed=args.seed,
        fp16_rollout=not args.no_fp16_rollout,
        bf16_train=not args.no_bf16_train,
        continuous=not args.no_continuous,
    )


if __name__ == "__main__":
    pg_train_loop(parse_pg_args())
