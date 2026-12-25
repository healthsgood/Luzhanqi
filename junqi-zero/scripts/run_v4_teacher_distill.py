"""Native v4->v4 Super-Teacher Distillation (`v4_pg12` K=6 -> Tiny Looped Students).

Collects ONE golden dataset from a v4 `looped_transformer` teacher at `teacher_loops` (default K=6):
  - Soft board policy KL over legal moves (0..3599)
  - Value MSE
  - REAL native mutual-draw distillation (ZERO hand-crafted sigmoid!):
      * Offer probability `p_offer` computed directly from teacher's `l_3600` vs legal board logits
      * Accept/Decline probabilities `[p_acc, p_dec]` queried directly from teacher on response states
        (`global[32]=1, global[33]=0, global[34]=0`)

Trains chosen tiers (default S4,S5) with identical hyperparameters to `run_scaling_distill.py`
and evaluates directly against:
  - Previous pg23-distilled sibling (`S4_d32_61K.pt` / `S5_d16_21K.pt`), both hard (`mutual=False`)
    and native mutual-draw (`mutual=True`)
  - `v4_pg12` teacher (`K=3`, `K=6`)
  - `pg23_auto` (`K=1,3,6`, `mutual=False`)
  - `sft_init.pt` (`K=3`)
  - Internal `K=1 vs K=3` and `K=6 vs K=3` ladder
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_scaling_distill import build_tiers  # noqa: E402

from junqi_zero import _core  # noqa: E402
from junqi_zero.eval_v4 import _pit_runners_pure  # noqa: E402
from junqi_zero.mlx_model import (  # noqa: E402
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from junqi_zero.mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner  # noqa: E402
from junqi_zero.model import (  # noqa: E402
    ACTION_ACCEPT_DRAW,
    ACTION_DECLINE_DRAW,
    ACTION_OFFER_DRAW,
    ACTION_SPACE,
    ACTION_SPACE_V4,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


def _collect_v4_teacher_dataset(
    teacher_runner: MlxInferenceRunner,
    teacher_loops: int,
    games: int,
    draw_synth_prob: float,
    seed: int,
    max_total_steps: int = 400,
    opening_temp: float = 1.25,
    teacher_temp: float = 0.9,
    explore_eps: float = 0.08,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    batch_games = 256
    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    val_list: list[float] = []
    off_list: list[int] = [0]
    act_list: list[np.ndarray] = []
    prob_list: list[np.ndarray] = []
    # Real teacher draw supervision:
    #   offer_flag (uint8), p_offer (f32), resp_flag (uint8), p_accept (f32)
    draw_arr_list: list[tuple[int, float, int, float]] = []

    games_done = 0
    total_steps_sum = 0
    t0 = time.perf_counter()

    while games_done < games:
        n = min(batch_games, games - games_done)
        env = _core.PgEnvBatch(n, seed=seed * 1000 + games_done, max_total_steps=max_total_steps, mutual_draw=True)
        active = env.active_indices()
        ply = 0

        while active:
            b = len(active)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(active)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_v4 = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES_V4)
            offsets = np.frombuffer(off_bytes, dtype=np.uint32)
            acts_flat = np.frombuffer(act_bytes, dtype=np.uint16)

            sp_mx = mx.array(sp_np)
            logits_mx, vals_mx = teacher_runner.forward_with_loops(sp_mx, mx.array(gl_v4), teacher_loops)
            mx.eval(logits_mx, vals_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            vals_np = np.asarray(vals_mx, dtype=np.float32)

            # Query teacher's REAL Accept/Decline logits on a random subset of positions (tot >= 20)
            tot_steps_arr = np.rint(gl_v4[:, 6] * 400.0).astype(np.int32)
            resp_sel = np.nonzero((tot_steps_arr >= 20) & (rng.random(b) < draw_synth_prob))[0]
            resp_p_acc: dict[int, float] = {}
            if resp_sel.size > 0:
                gl_resp = gl_v4[resp_sel].copy()
                gl_resp[:, 32] = 1.0
                gl_resp[:, 33] = 0.0
                gl_resp[:, 34] = 0.0
                r_logits_mx, _ = teacher_runner.forward_with_loops(
                    mx.array(sp_np[resp_sel]), mx.array(gl_resp), teacher_loops
                )
                mx.eval(r_logits_mx)
                r_logits = np.asarray(r_logits_mx, dtype=np.float32)
                for j, row_i in enumerate(resp_sel):
                    la = float(r_logits[j, ACTION_ACCEPT_DRAW])
                    ld = float(r_logits[j, ACTION_DECLINE_DRAW])
                    m = max(la, ld)
                    ea = math.exp(max(-30.0, la - m))
                    ed = math.exp(max(-30.0, ld - m))
                    resp_p_acc[int(row_i)] = ea / (ea + ed)

            # Strictly exclude draw actions during rollout so games finish naturally without early handshake abort
            logits_pad = np.full((b, ACTION_SPACE_V4), -1e9, dtype=np.float32)
            logits_pad[:, :ACTION_SPACE] = logits_np[:, :ACTION_SPACE]
            temp = opening_temp if ply < 10 else teacher_temp
            if explore_eps > 0.0:
                exp_mask = rng.random(b) < explore_eps
                if np.any(exp_mask):
                    logits_pad[exp_mask, :ACTION_SPACE] = 0.0

            filt_offs = np.empty((b + 1,), dtype=np.uint32)
            filt_offs[0] = 0
            filt_chunks: list[np.ndarray] = []

            for i in range(b):
                p0 = int(offsets[i])
                p1 = int(offsets[i + 1])
                raw_acts = acts_flat[p0:p1]
                acts = raw_acts[raw_acts < ACTION_SPACE]
                filt_chunks.append(acts)
                filt_offs[i + 1] = filt_offs[i] + acts.size
                if acts.size == 0:
                    continue
                raw = logits_np[i, acts]
                rmax = float(np.max(raw))
                t_exp = np.exp(np.clip(raw - rmax, -30.0, 0.0))
                t_sum = float(np.sum(t_exp))
                t_probs = t_exp / t_sum

                gl_row = gl_v4[i].copy()
                if i in resp_p_acc:
                    gl_row[32] = 1.0
                    gl_row[33] = 0.0
                    gl_row[34] = 0.0
                    draw_arr_list.append((0, 0.0, 1, float(resp_p_acc[i])))
                elif gl_v4[i, 33] > 0.5:
                    # Teacher's real probability of choosing OFFER_DRAW (3600) vs all legal board moves
                    lo = float(logits_np[i, ACTION_OFFER_DRAW])
                    eo = math.exp(max(-30.0, min(30.0, lo - rmax)))
                    p_offer = eo / (t_sum + eo)
                    draw_arr_list.append((1, float(p_offer), 0, 0.0))
                else:
                    draw_arr_list.append((0, 0.0, 0, 0.0))

                sp_list.append(sp_np[i].astype(np.float16))
                gl_list.append(gl_row)
                val_list.append(float(vals_np[i]))
                act_list.append(acts.astype(np.uint16, copy=True))
                prob_list.append(t_probs.astype(np.float32, copy=False))
                off_list.append(off_list[-1] + int(acts.size))

            filt_acts = np.concatenate(filt_chunks, axis=0) if filt_chunks else np.zeros((0,), dtype=np.uint16)
            env.sample_and_step(
                active, logits_pad.tobytes(), ACTION_SPACE_V4, filt_offs.tobytes(), filt_acts.tobytes(), float(temp)
            )
            active = env.active_indices()
            ply += 1

        for summ in env.game_summaries():
            total_steps_sum += int(summ[3])
        games_done += n
        dt = time.perf_counter() - t0
        print(
            f"  [v4 K={teacher_loops} Rollout] {games_done}/{games} games | pos={len(val_list):,} | "
            f"avg_len={total_steps_sum / games_done:.1f} | {games_done / max(1e-6, dt / 3600):.0f} g/h",
            flush=True,
        )

    draw_arr = np.asarray(draw_arr_list, dtype=np.float32)
    offer_mask = draw_arr[:, 0] > 0.5
    resp_mask = draw_arr[:, 2] > 0.5
    mean_off = float(draw_arr[offer_mask, 1].mean()) if np.any(offer_mask) else 0.0
    mean_acc = float(draw_arr[resp_mask, 3].mean()) if np.any(resp_mask) else 0.0
    print(
        f"[v4 Teacher Draw Stats] offer_states={int(offer_mask.sum()):,} (mean p_offer={mean_off:.3f}) | "
        f"resp_states={int(resp_mask.sum()):,} (mean p_accept={mean_acc:.3f})",
        flush=True,
    )
    return {
        "sp": np.stack(sp_list, axis=0),
        "gl": np.stack(gl_list, axis=0),
        "val": np.asarray(val_list, dtype=np.float32),
        "off": np.asarray(off_list, dtype=np.int64),
        "act": np.concatenate(act_list, axis=0),
        "prob": np.concatenate(prob_list, axis=0),
        "draw": draw_arr,
    }


def train_student_real_draw(
    name: str,
    v4_cfg: ModelConfig,
    peak_lr: float,
    ds: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    loop_choices: list[int],
    out_path: Path,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)

    model = MlxJunqiZeroNet(v4_cfg)
    mx.eval(model.parameters())
    params_n = count_mlx_parameters(model)
    optimizer = MlxHybridMuonAdamW(model, kind="muon", weight_decay=1e-4)

    num_pos = ds["val"].shape[0]
    bs = min(batch_size, num_pos)
    steps_per_epoch = max(1, num_pos // bs)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, min(60, total_steps // 12))

    compile_state = [model.state, optimizer.state]
    step_fn_by_k: dict[int, Any] = {}

    def get_step_fn(k: int) -> Any:
        fn = step_fn_by_k.get(k)
        if fn is not None:
            return fn

        def loss_fn_bf16(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t):
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=k)
            logits32 = logits.astype(mx.float32)
            pred_v32 = pred_v.astype(mx.float32)
            board_logits = logits32[:, :ACTION_SPACE]
            draw_logits = logits32[:, ACTION_SPACE:]

            neg_inf = mx.array(-1e9, dtype=mx.float32)
            masked_l = mx.where(legal_m, board_logits, neg_inf)
            lse_board = mx.logsumexp(masked_l, axis=-1, keepdims=True)
            log_probs = masked_l - lse_board
            pol_loss = -mx.mean(mx.sum(pol_t * log_probs, axis=-1))
            val_loss = mx.mean((pred_v32 - val_t) ** 2)

            # Real soft distillation on Accept/Decline (2-way softmax CE)
            resp_active = draw_m[:, 1]
            resp_l = draw_logits[:, 1:3]
            resp_lp = resp_l - mx.logsumexp(resp_l, axis=-1, keepdims=True)
            resp_ce = -mx.sum(draw_t[:, 1:3] * resp_lp, axis=-1)
            resp_loss = mx.sum(mx.where(resp_active, resp_ce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(resp_active.astype(mx.float32)) + 1e-6
            )

            # Real calibrated BCE on Offer logit relative to board logsumexp!
            offer_active = draw_m[:, 0]
            rel_offer = draw_logits[:, 0] - lse_board[:, 0]
            offer_bce = mx.logaddexp(mx.array(0.0, dtype=mx.float32), rel_offer) - draw_t[:, 0] * rel_offer
            offer_loss = mx.sum(mx.where(offer_active, offer_bce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(offer_active.astype(mx.float32)) + 1e-6
            )
            draw_loss = resp_loss + 0.75 * offer_loss

            pred_best = mx.argmax(masked_l, axis=-1)
            tgt_best = mx.argmax(pol_t, axis=-1)
            top1_acc = mx.mean((pred_best == tgt_best).astype(mx.float32))
            total = pol_loss + 2.0 * val_loss + 0.5 * draw_loss
            return total, (pol_loss, val_loss, draw_loss, top1_acc)

        vg = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def _step(sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t, lr_arr):
            fp32_params = model.trainable_parameters()
            (_tot, metrics), grads = vg(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t)
            model.update(fp32_params)
            optimizer.apply_gradients(grads, model, lr_arr)
            return metrics

        step_fn_by_k[k] = _step
        return _step

    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES_V4), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)
    draw_m_b = np.zeros((bs, 3), dtype=np.bool_)
    draw_t_b = np.zeros((bs, 3), dtype=np.float32)

    order = np.arange(num_pos, dtype=np.int64)
    sp_all, gl_all, val_all = ds["sp"], ds["gl"], ds["val"]
    off_all, act_all, prob_all, draw_all = ds["off"], ds["act"], ds["prob"], ds["draw"]

    print(
        f"\n=== Training {name} (from v4_pg12 real draw!) | params={params_n:,} (FP16≈{params_n*2/1024/1024:.2f} MB) | "
        f"lr={peak_lr:.1e} ===",
        flush=True,
    )
    t_start = time.perf_counter()
    global_step = 0
    last_pol = last_val = last_draw = last_acc = 0.0
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        rng.shuffle(order)
        pl_s = vl_s = dl_s = acc_s = 0.0
        for s in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = peak_lr * (0.15 + 0.85 * (global_step / warmup_steps))
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                cur_lr = peak_lr * (0.08 + 0.92 * cos)

            idxs = order[s * bs : (s + 1) * bs]
            np.copyto(sp_b, sp_all[idxs])
            np.copyto(gl_b, gl_all[idxs])
            np.copyto(val_b, val_all[idxs])
            pol_b.fill(0.0)
            mask_b.fill(False)
            for i, pos_idx in enumerate(idxs):
                p0 = int(off_all[pos_idx])
                p1 = int(off_all[pos_idx + 1])
                acts = act_all[p0:p1].astype(np.int64)
                pol_b[i, acts] = prob_all[p0:p1]
                mask_b[i, acts] = True

            dsub = draw_all[idxs]
            draw_m_b[:, 0] = dsub[:, 0] > 0.5
            draw_m_b[:, 1] = dsub[:, 2] > 0.5
            draw_m_b[:, 2] = draw_m_b[:, 1]
            draw_t_b[:, 0] = dsub[:, 1]
            draw_t_b[:, 1] = dsub[:, 3]
            draw_t_b[:, 2] = 1.0 - dsub[:, 3]

            k = int(loop_choices[int(rng.integers(0, len(loop_choices)))])
            pl, vl, dl, acc = get_step_fn(k)(
                mx.array(sp_b), mx.array(gl_b), mx.array(pol_b), mx.array(mask_b),
                mx.array(val_b), mx.array(draw_m_b), mx.array(draw_t_b),
                mx.array(cur_lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, dl, acc, model.state, optimizer.state)
            pl_s += float(pl.item())
            vl_s += float(vl.item())
            dl_s += float(dl.item())
            acc_s += float(acc.item())

        last_pol = pl_s / steps_per_epoch
        last_val = vl_s / steps_per_epoch
        last_draw = dl_s / steps_per_epoch
        last_acc = 100.0 * acc_s / steps_per_epoch
        print(
            f"  [Ep {ep}/{epochs}] {time.perf_counter()-t_ep:.1f}s | pol={last_pol:.4f} val={last_val:.4f} "
            f"draw={last_draw:.4f} | top1={last_acc:.1f}%",
            flush=True,
        )

    save_mlx_as_pt(model, v4_cfg, 0, out_path)
    train_sec = time.perf_counter() - t_start
    del optimizer, step_fn_by_k
    mx.clear_cache()
    gc.collect()
    return {
        "model": model,
        "params": params_n,
        "train_sec": train_sec,
        "pol": last_pol,
        "val": last_val,
        "draw": last_draw,
        "top1": last_acc,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="runs/m1max_g7_nomcts/pg23_auto/v4_pg12.pt")
    p.add_argument("--teacher-loops", type=int, default=6)
    p.add_argument("--pg23", default="runs/m1max_g7_nomcts/pg23_auto/latest.pt")
    p.add_argument("--sft-init", default="runs/m1max_g7_nomcts/sft_init.pt")
    p.add_argument("--prev-dir", default="runs/scaling_distill_pg23")
    p.add_argument("--out-dir", default="runs/scaling_distill_v4pg12")
    p.add_argument("--games", type=int, default=2400)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-pairs", type=int, default=250)
    p.add_argument("--ladder-pairs", type=int, default=150)
    p.add_argument("--only", default="S4,S5")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    loop_choices = [1, 2, 3, 4, 6]

    print(
        f"[v4->v4 Distill] Teacher={args.teacher} (K={args.teacher_loops}) | games={args.games} | only={args.only}",
        flush=True,
    )
    t_model, t_cfg, t_it = load_pt_into_mlx(args.teacher)
    t_runner = MlxInferenceRunner(t_cfg, use_fp16=True)
    t_runner.sync_from(t_model)
    ds = _collect_v4_teacher_dataset(t_runner, args.teacher_loops, args.games, 0.22, args.seed)
    del t_model
    mx.clear_cache()

    p_runner = p_cfg = None
    if Path(args.pg23).is_file():
        pm, p_cfg, _ = load_pt_into_mlx(args.pg23)
        p_runner = MlxInferenceRunner(p_cfg, use_fp16=True)
        p_runner.sync_from(pm)
        del pm

    s_runner = s_cfg = None
    if Path(args.sft_init).is_file():
        sm, s_cfg, _ = load_pt_into_mlx(args.sft_init)
        s_runner = MlxInferenceRunner(s_cfg, use_fp16=True)
        s_runner.sync_from(sm)
        del sm

    tiers = build_tiers(loop_choices)
    if args.only:
        prefixes = tuple(x.strip() for x in args.only.split(",") if x.strip())
        tiers = [t for t in tiers if t[0].startswith(prefixes)]

    csv_path = out_dir / "results.csv"
    rows: list[dict[str, Any]] = []

    for idx, (name, cfg, lr) in enumerate(tiers):
        ckpt_path = out_dir / f"{name}.pt"
        info = train_student_real_draw(
            name, cfg, lr, ds, args.epochs, args.batch_size, loop_choices, ckpt_path, args.seed + idx * 17
        )
        st_runner = MlxInferenceRunner(cfg, use_fp16=True)
        st_runner.sync_from(info["model"])

        # vs v4_pg12 (K=3 and K=6, hard + mutual)
        r_v4_3 = _pit_runners_pure(st_runner, cfg, 3, t_runner, t_cfg, 3, pairs=args.eval_pairs, seed=8100 + idx * 10, mutual_draw=False)
        r_v4_6 = _pit_runners_pure(st_runner, cfg, 6, t_runner, t_cfg, 6, pairs=args.eval_pairs, seed=8200 + idx * 10, mutual_draw=False)
        r_v4_mut = _pit_runners_pure(st_runner, cfg, 3, t_runner, t_cfg, 3, pairs=args.eval_pairs, seed=8300 + idx * 10, mutual_draw=True)

        # vs pg23_auto (K=1,3,6) & vs sft_init (K=3)
        elo_pg23_1 = elo_pg23_3 = elo_pg23_6 = float("nan")
        if p_runner is not None and p_cfg is not None:
            elo_pg23_1 = _pit_runners_pure(st_runner, cfg, 1, p_runner, p_cfg, None, pairs=args.eval_pairs, seed=8400 + idx * 10, mutual_draw=False)["elo"]
            elo_pg23_3 = _pit_runners_pure(st_runner, cfg, 3, p_runner, p_cfg, None, pairs=args.eval_pairs, seed=8500 + idx * 10, mutual_draw=False)["elo"]
            elo_pg23_6 = _pit_runners_pure(st_runner, cfg, 6, p_runner, p_cfg, None, pairs=args.eval_pairs, seed=8600 + idx * 10, mutual_draw=False)["elo"]
        elo_sft = float("nan")
        if s_runner is not None and s_cfg is not None:
            elo_sft = _pit_runners_pure(st_runner, cfg, 3, s_runner, s_cfg, None, pairs=args.eval_pairs, seed=8700 + idx * 10, mutual_draw=False)["elo"]

        # Direct head-to-head vs old pg23-distilled sibling!
        elo_vs_old_hard = elo_vs_old_mut = float("nan")
        mut_vs_old = 0
        old_ckpt = Path(args.prev_dir) / f"{name}.pt"
        if old_ckpt.is_file():
            om, o_cfg, _ = load_pt_into_mlx(str(old_ckpt))
            o_runner = MlxInferenceRunner(o_cfg, use_fp16=True)
            o_runner.sync_from(om)
            elo_vs_old_hard = _pit_runners_pure(st_runner, cfg, 3, o_runner, o_cfg, 3, pairs=args.eval_pairs, seed=8800 + idx * 10, mutual_draw=False)["elo"]
            rm = _pit_runners_pure(st_runner, cfg, 3, o_runner, o_cfg, 3, pairs=args.eval_pairs, seed=8900 + idx * 10, mutual_draw=True)
            elo_vs_old_mut = rm["elo"]
            mut_vs_old = int(rm["mutual"])
            del om, o_runner

        # Internal K ladder
        r_k1 = _pit_runners_pure(st_runner, cfg, 1, st_runner, cfg, 3, pairs=args.ladder_pairs, seed=9000 + idx * 10, mutual_draw=False)
        r_k6 = _pit_runners_pure(st_runner, cfg, 6, st_runner, cfg, 3, pairs=args.ladder_pairs, seed=9100 + idx * 10, mutual_draw=False)

        row = {
            "tier": name,
            "params": info["params"],
            "fp16_mb": round(info["params"] * 2 / 1024 / 1024, 3),
            "train_sec": round(info["train_sec"], 1),
            "pol_loss": round(info["pol"], 4),
            "val_loss": round(info["val"], 4),
            "draw_loss": round(info["draw"], 4),
            "top1_pct": round(info["top1"], 1),
            "vs_v4_k3": round(r_v4_3["elo"], 1),
            "vs_v4_k6": round(r_v4_6["elo"], 1),
            "vs_v4_mut": round(r_v4_mut["elo"], 1),
            "mut_vs_v4": int(r_v4_mut["mutual"]),
            "vs_pg23_k1": round(elo_pg23_1, 1),
            "vs_pg23_k3": round(elo_pg23_3, 1),
            "vs_pg23_k6": round(elo_pg23_6, 1),
            "vs_sft_k3": round(elo_sft, 1),
            "vs_old_hard": round(elo_vs_old_hard, 1),
            "vs_old_mut": round(elo_vs_old_mut, 1),
            "mut_vs_old": mut_vs_old,
            "k1_vs_k3": round(r_k1["elo"], 1),
            "k6_vs_k3": round(r_k6["elo"], 1),
            "k6_minus_k1": round(r_k6["elo"] - r_k1["elo"], 1),
        }
        rows.append(row)
        print(
            f"  --> [{name} v4pg12] top1={row['top1_pct']:.1f}% | vs_old_pg23_student(hard/mut)={row['vs_old_hard']:+.1f}/{row['vs_old_mut']:+.1f}(mut={row['mut_vs_old']}) | "
            f"vsV4(K3/K6/mut)={row['vs_v4_k3']:+.1f}/{row['vs_v4_k6']:+.1f}/{row['vs_v4_mut']:+.1f}(mut={row['mut_vs_v4']}) | "
            f"vsPG23(K1/K3/K6)={row['vs_pg23_k1']:+.1f}/{row['vs_pg23_k3']:+.1f}/{row['vs_pg23_k6']:+.1f} | "
            f"vsSFT={row['vs_sft_k3']:+.1f} | K6-K1={row['k6_minus_k1']:+.1f}",
            flush=True,
        )

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        del info["model"], st_runner
        mx.clear_cache()
        gc.collect()

    print("\n================ v4_pg12 (K=6) -> TINY STUDENTS SUMMARY ================")
    for r in rows:
        print(
            f"{r['tier']:14s} | {r['params']:>7,d} ({r['fp16_mb']:.2f}MB) | top1={r['top1_pct']:4.1f}% | "
            f"vsOLD={r['vs_old_hard']:+6.1f} (mut={r['vs_old_mut']:+6.1f}) | "
            f"vsPG23(K1/K3/K6)={r['vs_pg23_k1']:+6.1f}/{r['vs_pg23_k3']:+6.1f}/{r['vs_pg23_k6']:+6.1f} | "
            f"vsSFT={r['vs_sft_k3']:+6.1f} | K6-K1={r['k6_minus_k1']:+5.1f} | {r['train_sec']:.0f}s"
        )
    print(f"CSV saved to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
