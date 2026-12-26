"""Pure 0-Search Multi-K PPO Trainer for v4 Looped-Transformer (with Native Mutual Draw).

Trains a single compact 0.98M-param `looped_transformer` across multiple loop depths
K ∈ {1, 2, 3, 4, 6} simultaneously, with native bidirectional mutual-draw actions
(3600=OFFER_DRAW, 3601=ACCEPT_DRAW, 3602=DECLINE_DRAW).

Upgrades in this revision:
- Zero-copy Rust `PgEnvBatch(mutual_draw=True)` rollout (~10x faster CPU encoding & sampling).
- Compact CSR legal-action storage + ping-pong double-buffered masks + 4-step `mx.async_eval` flush.
- True 3-tier league opponent pool (with zero Metal compile leak):
    * 50% Self-Play (learner vs learner, random K per slot)
    * 30% Recent Ring Buffer (fixed-size rolling snapshots reused in-place)
    * 20% Permanent Milestones (slot 0 = starting anchor + frozen checkpoints)
          incl. `wildcard_prob` share at low K & high temperature (`wildcard_temp=1.35`)
          to preserve robustness against chaotic / weak opponents.
- Reuses battle-tested `_compute_gae` from `mlx_pg.py`; leaves legacy v3 `mlx_pg.py` untouched.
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
import numpy as np

from . import _core
from .eval_v4 import _pit_runners_pure
from .mlx_model import (
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from .mlx_pg import _compute_gae
from .mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from .model import (
    ACTION_SPACE,
    ACTION_SPACE_V4,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
)

# Opponent tier tags used inside rollout assignment
_TIER_SELF = 0
_TIER_RECENT = 1
_TIER_MILESTONE = 2
_TIER_G7 = 3


@dataclass
class PGV4Config:
    resume: str
    run_dir: str = "runs/m1max_v4_looped/pg"
    iterations: int = 80
    parallel_games: int = 256
    max_total_steps: int = 400
    batch_size: int = 1024
    ppo_epochs: int = 1
    max_steps_per_iter: int = 48
    lr: float = 4e-5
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
    loop_choices: str = "1,2,3,4,6"
    k_per_iter: int = 1  # 1 = rotate 1 shared K/iter (eliminates 5x rollout fragmentation); 0 = mix all K per game
    # 3-tier league opponent pool (remaining share = self-play = 1 - recent - milestone)
    recent_pool_prob: float = 0.30
    recent_pool_size: int = 4
    snapshot_every: int = 15
    milestone_pool_prob: float = 0.20
    max_milestones: int = 4
    milestone_every: int = 30
    wildcard_prob: float = 0.25  # fraction of milestone-tier games played weak/chaotic
    wildcard_temp: float = 1.35
    opp_temp_opening: float = 0.5
    opp_temp: float = 0.35
    save_every: int = 20
    eval_every: int = 20
    eval_pairs: int = 60
    seed: int = 2026
    fp16_rollout: bool = True
    bf16_train: bool = True
    mutual_draw: bool = True
    contempt: float = 0.0
    g7_pool_prob: float = 0.0
    g7_sharp_frac: float = 0.60


class ThreeTierOpponentPool:
    """Fixed-budget 3-tier league opponent pool with in-place ring reuse (zero compile leak).

    - Tier 1 (`_TIER_SELF`): current learner vs itself.
    - Tier 2 (`_TIER_RECENT`): ring buffer of up to `recent_pool_size` rolling snapshots.
    - Tier 3 (`_TIER_MILESTONE`): slot 0 permanently pinned to the starting anchor, plus up to
      `max_milestones - 1` permanently frozen historical checkpoints. A configurable fraction
      (`wildcard_prob`) plays weak/chaotic (minimum loop depth K + high `wildcard_temp`).
    """

    def __init__(self, anchor_runner: Any, cfg: PGV4Config) -> None:
        self.cfg = cfg
        self.recent_runners: list[Any] = []
        self.milestone_runners: list[Any] = [anchor_runner]
        self._recent_cursor = 0

    def sample_matchup(
        self,
        loop_choices: list[int],
        rng: np.random.Generator,
        active_k: int | None = None,
    ) -> tuple[int, int, int, bool]:
        """Return `(tier, runner_idx, opp_k, is_wildcard)` for one rollout game.

        When `active_k` is provided (`k_per_iter=1`), standard opponents share `active_k` so
        rollout GPU calls stay maximally batched; wildcards still use `min(loop_choices)` (weak).
        """
        u = float(rng.random())
        rec_p = max(0.0, float(self.cfg.recent_pool_prob))
        mile_p = max(0.0, float(self.cfg.milestone_pool_prob))
        if rec_p + mile_p > 0.95:
            scale = 0.95 / (rec_p + mile_p)
            rec_p *= scale
            mile_p *= scale

        # If recent ring is not populated yet (before first snapshot), divert its share to milestones.
        if u < rec_p and self.recent_runners:
            idx = int(rng.integers(0, len(self.recent_runners)))
            k = int(active_k) if active_k is not None else int(loop_choices[int(rng.integers(0, len(loop_choices)))])
            return _TIER_RECENT, idx, k, False

        if u < rec_p + mile_p and self.milestone_runners:
            idx = int(rng.integers(0, len(self.milestone_runners)))
            is_wild = float(rng.random()) < max(0.0, float(self.cfg.wildcard_prob))
            if is_wild:
                # Weak / chaotic wildcard: minimum thinking depth K + high sampling temperature
                k = int(min(loop_choices))
            else:
                k = int(active_k) if active_k is not None else int(loop_choices[int(rng.integers(0, len(loop_choices)))])
            return _TIER_MILESTONE, idx, k, is_wild

        return _TIER_SELF, -1, 0, False

    def get_runner(self, tier: int, idx: int) -> Any:
        if tier == _TIER_RECENT:
            return self.recent_runners[idx]
        if tier == _TIER_MILESTONE:
            return self.milestone_runners[idx]
        raise ValueError(f"Unexpected opponent tier: {tier}")

    def maybe_update(self, it: int, model: Any, model_cfg: Any, runner_factory: Any | None = None) -> None:
        """Update rolling recent ring and/or permanently archive a milestone snapshot."""
        factory = runner_factory or (lambda: MlxInferenceRunner(model_cfg, use_fp16=self.cfg.fp16_rollout))

        # Tier 2: recent rolling ring buffer (in-place overwrite prevents Metal runner leak!)
        if self.cfg.snapshot_every > 0 and it % self.cfg.snapshot_every == 0 and self.cfg.recent_pool_size > 0:
            max_rec = max(1, int(self.cfg.recent_pool_size))
            if len(self.recent_runners) < max_rec:
                snap = factory()
                snap.sync_from(model)
                self.recent_runners.append(snap)
            else:
                slot = self._recent_cursor % max_rec
                self.recent_runners[slot].sync_from(model)
                self._recent_cursor += 1

        # Tier 3: permanent historical milestones (slot 0 = anchor, never overwritten)
        if (
            self.cfg.milestone_every > 0
            and it % self.cfg.milestone_every == 0
            and len(self.milestone_runners) < max(1, int(self.cfg.max_milestones))
        ):
            snap = factory()
            snap.sync_from(model)
            self.milestone_runners.append(snap)


def _collect_rollout_v4(
    learner_runner: Any,
    opp_pool: ThreeTierOpponentPool,
    cfg: PGV4Config,
    loop_choices: list[int],
    iter_seed: int,
    rng: np.random.Generator,
    active_k: int | None = None,
    gf_dim: int = GLOBAL_FEATURES_V4,
    act_dim: int = ACTION_SPACE_V4,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Zero-copy Rust `PgEnvBatch(mutual_draw=True)` rollout with 3-tier league & compact CSR masks."""
    n_games = cfg.parallel_games
    env = _core.PgEnvBatch(n_games, seed=iter_seed, max_total_steps=cfg.max_total_steps, mutual_draw=True)

    opp_tier: list[int] = []
    opp_idx: list[int] = []
    opp_k: list[int] = []
    opp_wild: list[bool] = []
    opp_g7_temp: list[float] = []
    learner_is_p0: list[bool] = []
    learner_k: list[int] = []
    # Defragment GPU launches: pick 1 representative recent + 1 milestone snapshot per iteration
    # (preserves full pool diversity across iterations while collapsing ~8 tiny batches into 2 big ones!).
    active_rec_idx = int(rng.integers(0, len(opp_pool.recent_runners))) if opp_pool.recent_runners else -1
    active_mile_idx = int(rng.integers(0, len(opp_pool.milestone_runners))) if opp_pool.milestone_runners else -1
    sharp_cut = max(0.0, min(1.0, float(cfg.g7_sharp_frac)))
    med_cut = sharp_cut + (1.0 - sharp_cut) * 0.625
    for i in range(n_games):
        lk = int(active_k) if active_k is not None else int(loop_choices[int(rng.integers(0, len(loop_choices)))])
        learner_k.append(lk)
        if cfg.g7_pool_prob > 0.0 and rng.random() < cfg.g7_pool_prob:
            u = float(rng.random())
            g7_t = 0.0 if u < sharp_cut else (0.35 if u < med_cut else 0.85)
            opp_tier.append(_TIER_G7)
            opp_idx.append(0)
            opp_k.append(lk)
            opp_wild.append(g7_t >= 0.7)
            opp_g7_temp.append(g7_t)
            learner_is_p0.append(bool((i + iter_seed) % 2 == 0))
        else:
            tier, idx, ok, is_wild = opp_pool.sample_matchup(loop_choices, rng, active_k=active_k)
            if tier == _TIER_RECENT and active_rec_idx >= 0:
                idx = active_rec_idx
            elif tier == _TIER_MILESTONE and active_mile_idx >= 0:
                idx = active_mile_idx
            opp_tier.append(tier)
            opp_idx.append(idx)
            opp_k.append(ok)
            opp_wild.append(is_wild)
            opp_g7_temp.append(0.0)
            learner_is_p0.append(True if tier == _TIER_SELF else bool((i + iter_seed) % 2 == 0))

    trajs: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, int]]]] = [
        [[], []] for _ in range(n_games)
    ]
    active = env.active_indices()
    ply = 0

    while active:
        turns = env.current_turns(active)
        learner_by_k: dict[int, tuple[list[int], list[int]]] = {}
        # Group opponents by (tier, runner_idx, k, is_wild) for maximally batched GPU calls
        opp_groups: dict[tuple[int, int, int, bool], list[int]] = {}
        g7_games: list[int] = []
        g7_temps: list[float] = []
        for gi, turn in zip(active, turns):
            tr = opp_tier[gi]
            if tr == _TIER_SELF or (turn == 0) == learner_is_p0[gi]:
                bucket = learner_by_k.setdefault(learner_k[gi], ([], []))
                bucket[0].append(gi)
                bucket[1].append(turn)
            elif tr == _TIER_G7:
                g7_games.append(gi)
                g7_temps.append(opp_g7_temp[gi])
            else:
                key = (tr, opp_idx[gi], opp_k[gi], opp_wild[gi])
                opp_groups.setdefault(key, []).append(gi)

        temp = float(cfg.opening_temp if ply < cfg.opening_plies else cfg.sample_temp)
        for k, (grp, grp_turns) in learner_by_k.items():
            b = len(grp)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(grp)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES_V4)
            if gf_dim != GLOBAL_FEATURES_V4:
                gl_np = gl_np[:, :gf_dim].copy()
            elif not cfg.mutual_draw:
                gl_np = gl_np.copy()
                gl_np[:, 32:35] = 0.0
            if not cfg.mutual_draw:
                raw_offs = np.frombuffer(off_bytes, dtype=np.uint32)
                raw_acts = np.frombuffer(act_bytes, dtype=np.uint16)
                f_offs = np.empty((b + 1,), dtype=np.uint32)
                f_offs[0] = 0
                f_chunks: list[np.ndarray] = []
                for idx_in in range(b):
                    sub_a = raw_acts[int(raw_offs[idx_in]) : int(raw_offs[idx_in + 1])]
                    sub_a = sub_a[sub_a < ACTION_SPACE]
                    f_chunks.append(sub_a)
                    f_offs[idx_in + 1] = f_offs[idx_in] + sub_a.size
                off_bytes = f_offs.tobytes()
                act_bytes = (np.concatenate(f_chunks, axis=0) if f_chunks else np.zeros((0,), dtype=np.uint16)).tobytes()
            logits_mx, vals_mx = learner_runner.forward_with_loops(mx.array(sp_np), mx.array(gl_np), k)
            mx.eval(logits_mx, vals_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            vals_np = np.asarray(vals_mx, dtype=np.float32)
            if not cfg.mutual_draw and act_dim > ACTION_SPACE:
                logits_np = logits_np.copy()
                logits_np[:, ACTION_SPACE:] = -1e9
            ch_bytes, lp_bytes = env.sample_and_step(
                grp, logits_np.tobytes(), act_dim, off_bytes, act_bytes, temp
            )
            chosen = np.frombuffer(ch_bytes, dtype=np.int32)
            old_lps = np.frombuffer(lp_bytes, dtype=np.float32)
            offsets = np.frombuffer(off_bytes, dtype=np.uint32)
            acts_flat = np.frombuffer(act_bytes, dtype=np.uint16)
            for idx_in in range(b):
                act = int(chosen[idx_in])
                if act < 0:
                    continue
                gi = grp[idx_in]
                p0 = int(offsets[idx_in])
                p1 = int(offsets[idx_in + 1])
                trajs[gi][grp_turns[idx_in]].append(
                    (
                        sp_np[idx_in],
                        gl_np[idx_in],
                        acts_flat[p0:p1],
                        act,
                        float(old_lps[idx_in]),
                        float(vals_np[idx_in]),
                        k,
                    )
                )

        std_o_temp = float(cfg.opp_temp_opening if ply < cfg.opening_plies else cfg.opp_temp)
        wild_temp = float(cfg.wildcard_temp)
        for (tr, oi, k, is_wild), grp in opp_groups.items():
            b = len(grp)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(grp)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES_V4)
            if gf_dim != GLOBAL_FEATURES_V4:
                gl_np = gl_np[:, :gf_dim].copy()
            elif not cfg.mutual_draw:
                gl_np = gl_np.copy()
                gl_np[:, 32:35] = 0.0
            if not cfg.mutual_draw:
                raw_offs = np.frombuffer(off_bytes, dtype=np.uint32)
                raw_acts = np.frombuffer(act_bytes, dtype=np.uint16)
                f_offs = np.empty((b + 1,), dtype=np.uint32)
                f_offs[0] = 0
                f_chunks = []
                for idx_in in range(b):
                    sub_a = raw_acts[int(raw_offs[idx_in]) : int(raw_offs[idx_in + 1])]
                    sub_a = sub_a[sub_a < ACTION_SPACE]
                    f_chunks.append(sub_a)
                    f_offs[idx_in + 1] = f_offs[idx_in] + sub_a.size
                off_bytes = f_offs.tobytes()
                act_bytes = (np.concatenate(f_chunks, axis=0) if f_chunks else np.zeros((0,), dtype=np.uint16)).tobytes()
            runner = opp_pool.get_runner(tr, oi)
            logits_mx, _ = runner.forward_with_loops(mx.array(sp_np), mx.array(gl_np), k)
            mx.eval(logits_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            if not cfg.mutual_draw and act_dim > ACTION_SPACE:
                logits_np = logits_np.copy()
                logits_np[:, ACTION_SPACE:] = -1e9
            o_temp = wild_temp if is_wild else std_o_temp
            env.sample_and_step(grp, logits_np.tobytes(), act_dim, off_bytes, act_bytes, o_temp)

        if g7_games:
            env.step_g7(g7_games, g7_temps)

        active = env.active_indices()
        ply += 1

    summaries = env.game_summaries()
    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    act_list: list[int] = []
    legal_rows: list[np.ndarray] = []
    old_lp_list: list[float] = []
    adv_list: list[float] = []
    ret_list: list[float] = []
    k_list: list[int] = []

    draws = draw_rep = draw_nc = draw_sc = draw_mut = 0
    total_steps_sum = 0
    rec_w = rec_l = rec_d = 0
    mile_w = mile_l = mile_d = 0
    g7_w = g7_l = g7_d = 0
    wild_games = 0

    for gi, (phase, _win_cause, draw_cause, total_steps, z0, z1) in enumerate(summaries):
        total_steps_sum += int(total_steps)
        if phase not in (1, 2):
            draws += 1
            if draw_cause == 1:
                draw_rep += 1
            elif draw_cause == 2:
                draw_nc += 1
            elif draw_cause == 5:
                draw_mut += 1
            else:
                draw_sc += 1
            if cfg.contempt != 0.0:
                z0 = -float(cfg.contempt)
                z1 = -float(cfg.contempt)

        tr = opp_tier[gi]
        if tr == _TIER_RECENT:
            if phase in (1, 2):
                if (phase == 1) == learner_is_p0[gi]:
                    rec_w += 1
                else:
                    rec_l += 1
            else:
                rec_d += 1
        elif tr == _TIER_MILESTONE:
            if opp_wild[gi]:
                wild_games += 1
            if phase in (1, 2):
                if (phase == 1) == learner_is_p0[gi]:
                    mile_w += 1
                else:
                    mile_l += 1
            else:
                mile_d += 1
        elif tr == _TIER_G7:
            if phase in (1, 2):
                if (phase == 1) == learner_is_p0[gi]:
                    g7_w += 1
                else:
                    g7_l += 1
            else:
                g7_d += 1

        for slot, z in ((0, float(z0)), (1, float(z1))):
            t_list = trajs[gi][slot]
            if not t_list:
                continue
            vals = [step[5] for step in t_list]
            advs, rets = _compute_gae(vals, z, cfg.gamma, cfg.gae_lambda)
            for t, (s_arr, g_arr, acts, act_id, old_lp, _v, k_t) in enumerate(t_list):
                sp_list.append(s_arr)
                gl_list.append(g_arr)
                legal_rows.append(acts)
                act_list.append(act_id)
                old_lp_list.append(old_lp)
                adv_list.append(advs[t])
                ret_list.append(rets[t])
                k_list.append(k_t)

    n = len(act_list)
    if n == 0:
        return {"act": np.zeros((0,), dtype=np.int32)}, {"games": float(n_games), "samples": 0.0, "avg_len": 0.0}

    adv_arr = np.asarray(adv_list, dtype=np.float32)
    if n > 1:
        adv_arr = (adv_arr - float(adv_arr.mean())) / (float(adv_arr.std()) + 1e-6)

    leg_offsets = np.empty((n + 1,), dtype=np.int64)
    leg_offsets[0] = 0
    for i, a_row in enumerate(legal_rows):
        leg_offsets[i + 1] = leg_offsets[i] + a_row.shape[0]
    leg_acts = np.concatenate(legal_rows, axis=0)

    batch = {
        "sp": np.stack(sp_list, axis=0).astype(np.float32, copy=False),
        "gl": np.stack(gl_list, axis=0).astype(np.float32, copy=False),
        "leg_off": leg_offsets,
        "leg_act": leg_acts,
        "act": np.asarray(act_list, dtype=np.int32),
        "old_lp": np.asarray(old_lp_list, dtype=np.float32),
        "adv": adv_arr,
        "ret": np.asarray(ret_list, dtype=np.float32),
        "k": np.asarray(k_list, dtype=np.int32),
    }
    stats = {
        "games": float(n_games),
        "samples": float(n),
        "avg_len": total_steps_sum / max(1, n_games),
        "draws": float(draws),
        "draw_rep": float(draw_rep),
        "draw_no_cap": float(draw_nc),
        "draw_step_cap": float(draw_sc),
        "draw_mutual": float(draw_mut),
        "rec_w": float(rec_w),
        "rec_l": float(rec_l),
        "rec_d": float(rec_d),
        "mile_w": float(mile_w),
        "mile_l": float(mile_l),
        "mile_d": float(mile_d),
        "g7_w": float(g7_w),
        "g7_l": float(g7_l),
        "g7_d": float(g7_d),
        "wild_games": float(wild_games),
    }
    return batch, stats


def pg_v4_train_loop(cfg: PGV4Config) -> Path:
    run_path = Path(cfg.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    mx.random.seed(cfg.seed)
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    loop_choices = [int(x.strip()) for x in cfg.loop_choices.split(",") if x.strip()]

    model, model_cfg, start_iter = load_pt_into_mlx(cfg.resume)
    assert model_cfg.arch == "looped_transformer", f"Expected looped_transformer, got {model_cfg.arch}"
    gf_dim = int(getattr(model_cfg, "global_features", GLOBAL_FEATURES_V4))
    has_draw_head = bool(getattr(model_cfg, "enable_mutual_draw", False))
    act_dim = ACTION_SPACE_V4 if has_draw_head else ACTION_SPACE
    if not has_draw_head and cfg.mutual_draw:
        print("[v4 PG] Note: checkpoint has no draw_head -> forcing mutual_draw=False", flush=True)
        cfg.mutual_draw = False
    self_p = max(0.0, 1.0 - cfg.recent_pool_prob - cfg.milestone_pool_prob)
    print(
        f"[v4 PG] Loaded {cfg.resume} (iter={start_iter}) | "
        f"{model_cfg.num_prelude}+{model_cfg.num_loop_blocks}xK+{model_cfg.num_postlude} d={model_cfg.channels} "
        f"| Params={count_mlx_parameters(model):,} | loop_choices={loop_choices} | MUTUAL DRAW {'ON' if cfg.mutual_draw else 'OFF'} | "
        f"League={self_p*100:.0f}%/{cfg.recent_pool_prob*100:.0f}%/{cfg.milestone_pool_prob*100:.0f}% "
        f"(wild={cfg.wildcard_prob*100:.0f}%@T={cfg.wildcard_temp})",
        flush=True,
    )

    optimizer = MlxHybridMuonAdamW(model, kind=cfg.optimizer, weight_decay=cfg.weight_decay)
    learner_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner.sync_from(model)
    opp_pool = ThreeTierOpponentPool(anchor_runner, cfg)
    ref_runner = anchor_runner

    clip_eps = float(cfg.clip_eps)
    val_coef = float(cfg.value_coef)
    kl_coef = float(cfg.kl_coef)
    ent_coef = float(cfg.entropy_coef)
    use_bf16 = bool(cfg.bf16_train)
    compile_state = [model.state, optimizer.state]
    step_fn_by_k: dict[int, Any] = {}

    def compute_ppo_loss_v4(
        logits: mx.array,
        pred_v: mx.array,
        ref_logits: mx.array,
        legal_m: mx.array,
        act_idx: mx.array,
        old_lp: mx.array,
        adv: mx.array,
        ret: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
        l32 = logits.astype(mx.float32)
        v32 = pred_v.astype(mx.float32)
        rl32 = mx.stop_gradient(ref_logits.astype(mx.float32))

        neg_inf = mx.array(-1e9, dtype=mx.float32)
        ml = mx.where(legal_m, l32, neg_inf)
        lp = ml - mx.logsumexp(ml, axis=-1, keepdims=True)
        probs = mx.exp(lp)

        mrl = mx.where(legal_m, rl32, neg_inf)
        rlp = mrl - mx.logsumexp(mrl, axis=-1, keepdims=True)

        new_lp = mx.take_along_axis(lp, act_idx[:, None], axis=-1).squeeze(-1)
        ratio = mx.exp(mx.clip(new_lp - old_lp, -10.0, 10.0))
        clipped = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pol_loss = -mx.mean(mx.minimum(ratio * adv, clipped * adv))
        clip_frac = mx.mean((mx.abs(ratio - 1.0) > clip_eps).astype(mx.float32))

        zero = mx.array(0.0, dtype=mx.float32)
        safe_lp = mx.maximum(lp, -40.0)
        safe_rlp = mx.maximum(rlp, -40.0)
        kl_ref = mx.mean(mx.sum(mx.where(legal_m, probs * (safe_lp - safe_rlp), zero), axis=-1))
        entropy = -mx.mean(mx.sum(mx.where(legal_m, probs * safe_lp, zero), axis=-1))
        val_loss = mx.mean((v32 - ret) ** 2)
        total = pol_loss + val_coef * val_loss + kl_coef * kl_ref - ent_coef * entropy
        return total, (pol_loss, val_loss, kl_ref, entropy, clip_frac)

    def get_step_fn(k: int) -> Any:
        fn = step_fn_by_k.get(k)
        if fn is not None:
            return fn

        if use_bf16:
            def loss_fn_bf16(fp32_params, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret):
                model.update(cast_mlx_params(fp32_params, mx.bfloat16))
                logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=k)
                return compute_ppo_loss_v4(logits, pred_v, ref_logits, legal_m, act_idx, old_lp, adv, ret)

            vg = mx.value_and_grad(loss_fn_bf16, argnums=0)

            @partial(mx.compile, inputs=compile_state, outputs=compile_state)
            def _step(sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret, lr_arr):
                fp32_params = model.trainable_parameters()
                (_tot, metrics), grads = vg(fp32_params, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret)
                model.update(fp32_params)
                optimizer.apply_gradients(grads, model, lr_arr)
                return metrics
        else:
            def loss_fn_fp32(model_ref, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret):
                logits, pred_v = model_ref(sp_b, gl_b, num_loops=k)
                return compute_ppo_loss_v4(logits, pred_v, ref_logits, legal_m, act_idx, old_lp, adv, ret)

            vg = mx.value_and_grad(loss_fn_fp32, argnums=0)

            @partial(mx.compile, inputs=compile_state, outputs=compile_state)
            def _step(sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret, lr_arr):
                (_tot, metrics), grads = vg(model, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret)
                optimizer.apply_gradients(grads, model, lr_arr)
                return metrics

        step_fn_by_k[k] = _step
        return _step

    with (run_path / "pg_v4_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    latest_ckpt = run_path / "latest.pt"
    run_start = time.perf_counter()
    total_games = 0
    warmup_iters = max(1, min(6, cfg.iterations // 12))

    def compute_lr(it: int) -> float:
        if it <= warmup_iters and cfg.iterations >= 10:
            return cfg.lr * (0.25 + 0.75 * (it / warmup_iters))
        prog = min(1.0, max(0.0, (it - warmup_iters) / max(1, cfg.iterations - warmup_iters)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    for it in range(1, cfg.iterations + 1):
        cur_lr = compute_lr(it)
        lr_arr = mx.array(cur_lr, dtype=mx.float32)
        learner_runner.sync_from(model)

        active_k = loop_choices[(it - 1) % len(loop_choices)] if cfg.k_per_iter == 1 else None
        t0 = time.perf_counter()
        batch, stats = _collect_rollout_v4(
            learner_runner, opp_pool, cfg, loop_choices, cfg.seed + it, rng, active_k=active_k,
            gf_dim=gf_dim, act_dim=act_dim,
        )
        roll_sec = time.perf_counter() - t0
        total_games += int(stats["games"])

        t1 = time.perf_counter()
        n = batch["act"].shape[0]
        pl_s = vl_s = kl_s = ent_s = cf_s = 0.0
        steps_done = 0

        if n > 0:
            leg_off = batch["leg_off"]
            leg_act = batch["leg_act"]
            sp_all = batch["sp"]
            gl_all = batch["gl"]
            act_all = batch["act"]
            olp_all = batch["old_lp"]
            adv_all = batch["adv"]
            ret_all = batch["ret"]
            k_arr = batch["k"]

            chunks: list[tuple[int, np.ndarray]] = []
            for _ep in range(cfg.ppo_epochs):
                for k in loop_choices:
                    idxs = np.nonzero(k_arr == k)[0]
                    rng.shuffle(idxs)
                    for start in range(0, idxs.shape[0], cfg.batch_size):
                        sub = idxs[start : start + cfg.batch_size]
                        if sub.shape[0] >= 16:
                            chunks.append((k, sub))
            rng.shuffle(chunks)
            chunks = chunks[: cfg.max_steps_per_iter * cfg.ppo_epochs]

            if chunks:
                eff_bs = max(int(sub.shape[0]) for _, sub in chunks)
                legal_bufs = [
                    np.empty((eff_bs, act_dim), dtype=np.bool_),
                    np.empty((eff_bs, act_dim), dtype=np.bool_),
                ]
                zero_ref = mx.zeros((eff_bs, act_dim), dtype=mx.float32) if kl_coef == 0.0 else None
                pl_acc = mx.array(0.0, dtype=mx.float32)
                vl_acc = mx.array(0.0, dtype=mx.float32)
                kl_acc = mx.array(0.0, dtype=mx.float32)
                ent_acc = mx.array(0.0, dtype=mx.float32)
                cf_acc = mx.array(0.0, dtype=mx.float32)

                def _prep(slot_i: int, idx: np.ndarray) -> tuple[mx.array, ...]:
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

                cur_pkg = _prep(0, chunks[0][1])
                for si, (k, _idx) in enumerate(chunks):
                    sp_mx, gl_mx, leg_mx, act_mx, olp_mx, adv_mx, ret_mx = cur_pkg
                    if kl_coef == 0.0:
                        cur_b = int(sp_mx.shape[0])
                        ref_logits = zero_ref[:cur_b] if cur_b < eff_bs else zero_ref
                    else:
                        ref_logits, _ = ref_runner.forward_with_loops(sp_mx, gl_mx, k)

                    pl, vl, kl, ent, cf = get_step_fn(k)(
                        sp_mx, gl_mx, ref_logits, leg_mx, act_mx, olp_mx, adv_mx, ret_mx, lr_arr
                    )
                    pl_acc = pl_acc + pl
                    vl_acc = vl_acc + vl
                    kl_acc = kl_acc + kl
                    ent_acc = ent_acc + ent
                    cf_acc = cf_acc + cf
                    mx.async_eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)
                    steps_done += 1
                    # Keep at most 4 steps in-flight so RSS/Metal memory stays tightly bounded.
                    if (si + 1) % 4 == 0:
                        mx.eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)
                    if si + 1 < len(chunks):
                        cur_pkg = _prep(si + 1, chunks[si + 1][1])

                mx.eval(pl_acc, vl_acc, kl_acc, ent_acc, cf_acc, model.state, optimizer.state)
                pl_s = float(pl_acc.item())
                vl_s = float(vl_acc.item())
                kl_s = float(kl_acc.item())
                ent_s = float(ent_acc.item())
                cf_s = float(cf_acc.item())

        tr_sec = time.perf_counter() - t1
        denom = max(1, steps_done)
        elapsed_h = (time.perf_counter() - run_start) / 3600.0
        gph = total_games / max(1e-6, elapsed_h)
        mem_mb = (mx.get_active_memory() + mx.get_cache_memory()) / (1024 * 1024)
        k_tag = f"K={active_k}" if active_k is not None else "K=mix"
        print(
            f"[v4 PG {it:04d}/{cfg.iterations:04d} {k_tag}] roll={roll_sec:.1f}s ({int(stats['samples'])} pos, avg={stats['avg_len']:.1f}, "
            f"D={int(stats['draws'])}[r={int(stats['draw_rep'])},nc={int(stats['draw_no_cap'])},sc={int(stats['draw_step_cap'])},mut={int(stats['draw_mutual'])}]) | "
            f"tr={tr_sec:.1f}s ({steps_done}st) | lr={cur_lr:.2e} | pol={pl_s/denom:+.4f} val={vl_s/denom:.4f} "
            f"kl={kl_s/denom:.4f} ent={ent_s/denom:.3f} clip={cf_s/denom:.2f} | "
            f"vsRec={int(stats['rec_w'])}/{int(stats['rec_l'])}/{int(stats['rec_d'])} "
            f"vsMile={int(stats['mile_w'])}/{int(stats['mile_l'])}/{int(stats['mile_d'])}(w={int(stats['wild_games'])}) "
            + (f"vsG7={int(stats['g7_w'])}/{int(stats['g7_l'])}/{int(stats['g7_d'])} " if cfg.g7_pool_prob > 0.0 else "")
            + f"| mem={mem_mb:.0f}MB | {gph:.0f} g/h",
            flush=True,
        )

        save_mlx_as_pt(model, model_cfg, start_iter + it, latest_ckpt, extra={"pg_v4_config": asdict(cfg)})
        if it % cfg.save_every == 0 or it == cfg.iterations:
            save_mlx_as_pt(model, model_cfg, start_iter + it, run_path / f"ckpt_{it:04d}.pt", extra={"pg_v4_config": asdict(cfg)})

        opp_pool.maybe_update(it, model, model_cfg)

        del batch
        if it % max(1, cfg.snapshot_every) == 0 or mx.get_cache_memory() > 1536 * 1024 * 1024:
            gc.collect()
        mx.clear_cache()

        if cfg.eval_every > 0 and (it % cfg.eval_every == 0 or it == cfg.iterations):
            learner_runner.sync_from(model)
            res = _pit_runners_pure(
                learner_runner, model_cfg, model_cfg.default_loops,
                anchor_runner, model_cfg, model_cfg.default_loops,
                pairs=cfg.eval_pairs, seed=91000 + it, mutual_draw=cfg.mutual_draw,
            )
            print(
                f"  --> [vs Anchor K={model_cfg.default_loops} {cfg.eval_pairs*2}g] "
                f"W={res['w']} L={res['l']} D={res['d']}[rep={res['rep']},mut={res['mutual']}] | "
                f"Score={res['score']*100:.1f}% | ELO={res['elo']:+.1f}",
                flush=True,
            )

    return latest_ckpt


def parse_args() -> PGV4Config:
    p = argparse.ArgumentParser(description="Multi-K pure 0-search PPO for v4 Looped-Transformer + Mutual Draw")
    p.add_argument("--resume", required=True)
    p.add_argument("--run-dir", default="runs/m1max_v4_looped/pg")
    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--parallel-games", type=int, default=256)
    p.add_argument("--max-total-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--max-steps-per-iter", type=int, default=48)
    p.add_argument("--lr", type=float, default=4e-5)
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
    p.add_argument("--loop-choices", default="1,2,3,4,6")
    p.add_argument("--k-per-iter", type=int, default=1, help="1 = rotate one shared K per iter (fast full batches); 0 = mix all K per game")
    # 3-tier league opponent pool
    p.add_argument("--recent-pool-prob", type=float, default=0.30)
    p.add_argument("--recent-pool-size", type=int, default=4)
    p.add_argument("--snapshot-every", type=int, default=15)
    p.add_argument("--milestone-pool-prob", type=float, default=0.20)
    p.add_argument("--max-milestones", type=int, default=4)
    p.add_argument("--milestone-every", type=int, default=30)
    p.add_argument("--wildcard-prob", type=float, default=0.25)
    p.add_argument("--wildcard-temp", type=float, default=1.35)
    p.add_argument("--opp-temp-opening", type=float, default=0.5)
    p.add_argument("--opp-temp", type=float, default=0.35)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-pairs", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-fp16-rollout", action="store_true")
    p.add_argument("--no-bf16-train", action="store_true")
    p.add_argument("--no-mutual-draw", action="store_true", help="Mask mutual-draw actions during rollout & eval so games play out endgames")
    p.add_argument("--contempt", type=float, default=0.0, help="Draw reward penalty (e.g. 0.25 maps draw z=0 -> -0.25 to break 70-step draws)")
    p.add_argument("--g7-pool-prob", type=float, default=0.0, help="Fraction of rollout games vs built-in pure-Rust Gen 7 heuristic (sharp/med/weak mix)")
    p.add_argument("--g7-sharp-frac", type=float, default=0.60, help="Share of G7 games played at sharp temp=0.0 (remainder split med/weak)")
    args = p.parse_args()
    return PGV4Config(
        resume=args.resume,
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
        loop_choices=args.loop_choices,
        k_per_iter=args.k_per_iter,
        recent_pool_prob=args.recent_pool_prob,
        recent_pool_size=args.recent_pool_size,
        snapshot_every=args.snapshot_every,
        milestone_pool_prob=args.milestone_pool_prob,
        max_milestones=args.max_milestones,
        milestone_every=args.milestone_every,
        wildcard_prob=args.wildcard_prob,
        wildcard_temp=args.wildcard_temp,
        opp_temp_opening=args.opp_temp_opening,
        opp_temp=args.opp_temp,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_pairs=args.eval_pairs,
        seed=args.seed,
        fp16_rollout=not args.no_fp16_rollout,
        bf16_train=not args.no_bf16_train,
        mutual_draw=not args.no_mutual_draw,
        contempt=args.contempt,
        g7_pool_prob=args.g7_pool_prob,
        g7_sharp_frac=args.g7_sharp_frac,
    )


if __name__ == "__main__":
    pg_v4_train_loop(parse_args())
