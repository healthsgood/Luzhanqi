"""Pure 0-Search Multi-K PPO Trainer for v4 Looped-Transformer (with Native Mutual Draw).

Trains a single compact 0.98M-param `looped_transformer` across multiple loop depths
K ∈ {1, 2, 3, 4, 6} simultaneously, with native bidirectional mutual-draw actions
(3600=OFFER_DRAW, 3601=ACCEPT_DRAW, 3602=DECLINE_DRAW).

Key improvements over legacy v3 `mlx_pg.py`:
- Randomizes loop count K per rollout slot & training step so EVERY K forms a smooth ELO ladder.
- Exact terminal rewards with `MutualAgreement = 0.0` vs `Repetition = -0.35` (real draw theory!).
- Calls `mx.clear_cache()` and `gc.collect()` every iter with a 2GB cache cap to keep memory flat.
- Leaves legacy v3 `mlx_pg.py` 100% untouched.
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
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from .mlx_pg import _sample_actions_from_logits
from .mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from .model import (
    ACTION_SPACE_V4,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
)


@dataclass
class PGV4Config:
    resume: str
    run_dir: str = "runs/m1max_v4_looped/pg"
    iterations: int = 80
    parallel_games: int = 256
    max_total_steps: int = 400
    batch_size: int = 512
    ppo_epochs: int = 1
    max_steps_per_iter: int = 96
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
    opp_pool_prob: float = 0.35
    opp_pool_size: int = 4
    snapshot_every: int = 15
    save_every: int = 20
    eval_every: int = 20
    eval_pairs: int = 60
    seed: int = 2026
    fp16_rollout: bool = True
    bf16_train: bool = True


def _encode_v4(engines: list[_core.GameEngine]) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    b = len(engines)
    sp = np.empty((b, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl = np.empty((b, GLOBAL_FEATURES_V4), dtype=np.float32)
    legal_list: list[list[int]] = []
    for i, eng in enumerate(engines):
        s_flat, g_flat = eng.encode_observation_v4(sym=0)
        sp[i] = np.asarray(s_flat, dtype=np.float32).reshape(SPATIAL_CHANNELS, NODE_COUNT)
        gl[i] = np.asarray(g_flat, dtype=np.float32)
        legal_list.append(eng.legal_actions())
    return sp, gl, legal_list


def _collect_rollout_v4(
    learner_runner: MlxInferenceRunner,
    opp_runners: list[MlxInferenceRunner],
    cfg: PGV4Config,
    loop_choices: list[int],
    iter_seed: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    n_games = cfg.parallel_games
    engines = [
        _core.GameEngine.new_sampled_rules(
            seed=iter_seed * 10000 + i,
            max_total_steps=cfg.max_total_steps,
            mutual_draw=True,
        )
        for i in range(n_games)
    ]

    opp_idx: list[int] = []
    learner_is_p0: list[bool] = []
    learner_k: list[int] = []
    opp_k: list[int] = []
    for i in range(n_games):
        learner_k.append(int(loop_choices[int(rng.integers(0, len(loop_choices)))]))
        opp_k.append(int(loop_choices[int(rng.integers(0, len(loop_choices)))]))
        if opp_runners and rng.random() < cfg.opp_pool_prob:
            opp_idx.append(int(rng.integers(0, len(opp_runners))))
            learner_is_p0.append(bool((i + iter_seed) % 2 == 0))
        else:
            opp_idx.append(-1)
            learner_is_p0.append(True)

    trajs: list[list[list[tuple[np.ndarray, np.ndarray, list[int], int, float, float, int]]]] = [
        [[], []] for _ in range(n_games)
    ]
    active = list(range(n_games))
    ply = 0

    while active:
        learner_by_k: dict[int, list[int]] = {}
        opp_by_ok: dict[tuple[int, int], list[int]] = {}
        for gi in active:
            turn = engines[gi].current_turn
            oi = opp_idx[gi]
            if oi < 0 or (turn == 0) == learner_is_p0[gi]:
                learner_by_k.setdefault(learner_k[gi], []).append(gi)
            else:
                opp_by_ok.setdefault((oi, opp_k[gi]), []).append(gi)

        for k, grp in learner_by_k.items():
            sp_np, gl_np, legal_list = _encode_v4([engines[i] for i in grp])
            logits_mx, vals_mx = learner_runner.forward_with_loops(mx.array(sp_np), mx.array(gl_np), k)
            mx.eval(logits_mx, vals_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            vals_np = np.asarray(vals_mx, dtype=np.float32)
            temp = cfg.opening_temp if ply < cfg.opening_plies else cfg.sample_temp
            chosen, old_lps = _sample_actions_from_logits(logits_np, legal_list, temp, rng)
            for idx_in, gi in enumerate(grp):
                act = chosen[idx_in]
                if act < 0:
                    continue
                turn = engines[gi].current_turn
                trajs[gi][turn].append((sp_np[idx_in], gl_np[idx_in], legal_list[idx_in], act, old_lps[idx_in], float(vals_np[idx_in]), k))
                engines[gi].apply_action(act)

        for (oi, k), grp in opp_by_ok.items():
            sp_np, gl_np, legal_list = _encode_v4([engines[i] for i in grp])
            logits_mx, _ = opp_runners[oi].forward_with_loops(mx.array(sp_np), mx.array(gl_np), k)
            mx.eval(logits_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            o_temp = 0.5 if ply < cfg.opening_plies else 0.35
            chosen, _ = _sample_actions_from_logits(logits_np, legal_list, o_temp, rng)
            for idx_in, gi in enumerate(grp):
                act = chosen[idx_in]
                if act >= 0:
                    engines[gi].apply_action(act)

        active = [i for i in active if not engines[i].is_over]
        ply += 1

    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    act_list: list[int] = []
    legal_rows: list[list[int]] = []
    old_lp_list: list[float] = []
    adv_list: list[float] = []
    ret_list: list[float] = []
    k_list: list[int] = []

    draws = draw_rep = draw_nc = draw_sc = draw_mut = 0
    total_steps_sum = 0
    pool_w = pool_l = pool_d = 0

    for gi, eng in enumerate(engines):
        total_steps_sum += int(eng.total_steps)
        if eng.phase == 3:
            draws += 1
            dc = int(eng.draw_cause)
            if dc == 1:
                draw_rep += 1
            elif dc == 2:
                draw_nc += 1
            elif dc == 5:
                draw_mut += 1
            else:
                draw_sc += 1
        if opp_idx[gi] >= 0:
            if eng.phase == 3:
                pool_d += 1
            elif (eng.phase == 1) == learner_is_p0[gi]:
                pool_w += 1
            else:
                pool_l += 1

        for slot in (0, 1):
            traj = trajs[gi][slot]
            if not traj:
                continue
            z = float(eng.adjudicated_value(slot))
            t_len = len(traj)
            advs = np.empty((t_len,), dtype=np.float32)
            rets = np.empty((t_len,), dtype=np.float32)
            gae = 0.0
            next_v = z
            for t in range(t_len - 1, -1, -1):
                cur_v = traj[t][5]
                rew = z if t == t_len - 1 else 0.0
                if t == t_len - 1:
                    delta = rew - cur_v
                    gae = delta
                else:
                    delta = cfg.gamma * next_v - cur_v
                    gae = delta + cfg.gamma * cfg.gae_lambda * gae
                advs[t] = gae
                rets[t] = z
                next_v = cur_v

            for t in range(t_len):
                sp_t, gl_t, leg_t, act_t, lp_t, _v_t, k_t = traj[t]
                sp_list.append(sp_t)
                gl_list.append(gl_t)
                act_list.append(act_t)
                legal_rows.append(leg_t)
                old_lp_list.append(lp_t)
                adv_list.append(float(advs[t]))
                ret_list.append(float(rets[t]))
                k_list.append(k_t)

    n = len(act_list)
    if n == 0:
        return {"act": np.zeros((0,), dtype=np.int32)}, {"games": float(n_games), "samples": 0.0, "avg_len": 0.0}

    legal_arr = np.zeros((n, ACTION_SPACE_V4), dtype=np.bool_)
    for i, acts in enumerate(legal_rows):
        legal_arr[i, acts] = True

    adv_arr = np.asarray(adv_list, dtype=np.float32)
    adv_std = float(np.std(adv_arr))
    if adv_std > 1e-6:
        adv_arr = (adv_arr - float(np.mean(adv_arr))) / adv_std

    batch = {
        "sp": np.stack(sp_list, axis=0).astype(np.float32),
        "gl": np.stack(gl_list, axis=0).astype(np.float32),
        "legal": legal_arr,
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
        "pool_w": float(pool_w),
        "pool_l": float(pool_l),
        "pool_d": float(pool_d),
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
    print(
        f"[v4 PG] Loaded {cfg.resume} (iter={start_iter}) | "
        f"{model_cfg.num_prelude}+{model_cfg.num_loop_blocks}xK+{model_cfg.num_postlude} d={model_cfg.channels} "
        f"| Params={count_mlx_parameters(model):,} | loop_choices={loop_choices} | MUTUAL DRAW ON"
    )

    optimizer = MlxHybridMuonAdamW(model, kind=cfg.optimizer, weight_decay=cfg.weight_decay)
    learner_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
    anchor_runner.sync_from(model)
    opp_runners: list[MlxInferenceRunner] = [anchor_runner]
    pool_write_cursor = 0
    ref_runner = anchor_runner

    clip_eps = float(cfg.clip_eps)
    val_coef = float(cfg.value_coef)
    kl_coef = float(cfg.kl_coef)
    ent_coef = float(cfg.entropy_coef)
    compile_state = [model.state, optimizer.state]
    step_fn_by_k: dict[int, Any] = {}

    def get_step_fn(k: int) -> Any:
        fn = step_fn_by_k.get(k)
        if fn is not None:
            return fn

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
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=k)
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

        vg = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def _step(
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
            (_tot, metrics), grads = vg(fp32_params, sp_b, gl_b, ref_logits, legal_m, act_idx, old_lp, adv, ret)
            model.update(fp32_params)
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

        t0 = time.perf_counter()
        batch, stats = _collect_rollout_v4(learner_runner, opp_runners, cfg, loop_choices, cfg.seed + it, rng)
        roll_sec = time.perf_counter() - t0
        total_games += int(stats["games"])

        t1 = time.perf_counter()
        n = batch["act"].shape[0]
        pl_s = vl_s = kl_s = ent_s = cf_s = 0.0
        steps_done = 0

        if n > 0:
            # Group by K so every compiled step runs cleanly with its matched rollout loop depth!
            k_arr = batch["k"]
            chunks: list[tuple[int, np.ndarray]] = []
            for k in loop_choices:
                idxs = np.nonzero(k_arr == k)[0]
                rng.shuffle(idxs)
                for start in range(0, idxs.shape[0], cfg.batch_size):
                    sub = idxs[start : start + cfg.batch_size]
                    if sub.shape[0] >= 16:
                        chunks.append((k, sub))
            rng.shuffle(chunks)

            for k, idx in chunks[: cfg.max_steps_per_iter * cfg.ppo_epochs]:
                sp_mx = mx.array(batch["sp"][idx])
                gl_mx = mx.array(batch["gl"][idx])
                ref_logits, _ = ref_runner.forward_with_loops(sp_mx, gl_mx, k)
                mx.eval(ref_logits)
                pl, vl, kl, ent, cf = get_step_fn(k)(
                    sp_mx,
                    gl_mx,
                    ref_logits,
                    mx.array(batch["legal"][idx]),
                    mx.array(batch["act"][idx]),
                    mx.array(batch["old_lp"][idx]),
                    mx.array(batch["adv"][idx]),
                    mx.array(batch["ret"][idx]),
                    lr_arr,
                )
                mx.eval(pl, vl, kl, ent, cf, model.state, optimizer.state)
                pl_s += float(pl.item())
                vl_s += float(vl.item())
                kl_s += float(kl.item())
                ent_s += float(ent.item())
                cf_s += float(cf.item())
                steps_done += 1

        tr_sec = time.perf_counter() - t1
        denom = max(1, steps_done)
        elapsed_h = (time.perf_counter() - run_start) / 3600.0
        gph = total_games / max(1e-6, elapsed_h)
        mem_mb = (mx.get_active_memory() + mx.get_cache_memory()) / (1024 * 1024)
        print(
            f"[v4 PG {it:04d}/{cfg.iterations:04d}] roll={roll_sec:.1f}s ({int(stats['samples'])} pos, avg={stats['avg_len']:.1f}, "
            f"D={int(stats['draws'])}[r={int(stats['draw_rep'])},nc={int(stats['draw_no_cap'])},sc={int(stats['draw_step_cap'])},mut={int(stats['draw_mutual'])}]) | "
            f"tr={tr_sec:.1f}s ({steps_done}st) | lr={cur_lr:.2e} | pol={pl_s/denom:+.4f} val={vl_s/denom:.4f} "
            f"kl={kl_s/denom:.4f} ent={ent_s/denom:.3f} clip={cf_s/denom:.2f} | "
            f"vsPool={int(stats['pool_w'])}/{int(stats['pool_l'])}/{int(stats['pool_d'])} | mem={mem_mb:.0f}MB | {gph:.0f} g/h",
            flush=True,
        )

        save_mlx_as_pt(model, model_cfg, start_iter + it, latest_ckpt, extra={"pg_v4_config": asdict(cfg)})
        if it % cfg.save_every == 0 or it == cfg.iterations:
            save_mlx_as_pt(model, model_cfg, start_iter + it, run_path / f"ckpt_{it:04d}.pt", extra={"pg_v4_config": asdict(cfg)})

        if cfg.snapshot_every > 0 and it % cfg.snapshot_every == 0:
            max_pool = max(2, cfg.opp_pool_size)
            if len(opp_runners) < max_pool:
                snap = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_rollout)
                snap.sync_from(model)
                opp_runners.append(snap)
            else:
                ring_len = max_pool - 1
                target_slot = 1 + (pool_write_cursor % ring_len)
                opp_runners[target_slot].sync_from(model)
                pool_write_cursor += 1

        del batch
        gc.collect()
        mx.clear_cache()

        if cfg.eval_every > 0 and (it % cfg.eval_every == 0 or it == cfg.iterations):
            learner_runner.sync_from(model)
            res = _pit_runners_pure(
                learner_runner, model_cfg, model_cfg.default_loops,
                anchor_runner, model_cfg, model_cfg.default_loops,
                pairs=cfg.eval_pairs, seed=91000 + it, mutual_draw=True,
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
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--max-steps-per-iter", type=int, default=96)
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
    p.add_argument("--opp-pool-prob", type=float, default=0.35)
    p.add_argument("--opp-pool-size", type=int, default=4)
    p.add_argument("--snapshot-every", type=int, default=15)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-pairs", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-fp16-rollout", action="store_true")
    p.add_argument("--no-bf16-train", action="store_true")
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
        opp_pool_prob=args.opp_pool_prob,
        opp_pool_size=args.opp_pool_size,
        snapshot_every=args.snapshot_every,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_pairs=args.eval_pairs,
        seed=args.seed,
        fp16_rollout=not args.no_fp16_rollout,
        bf16_train=not args.no_bf16_train,
    )


if __name__ == "__main__":
    pg_v4_train_loop(parse_args())
