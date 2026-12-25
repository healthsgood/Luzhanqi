"""Fast Apple MLX Teacher -> v4 Looped-Transformer Distiller (with Native Mutual Draw).

Distills any trained v3 `transformer` teacher checkpoint (e.g. `v3_pg3/latest.pt` on M3 Max
or `g7_nomcts/pg1/latest.pt` on M1 Max) into a compact 0.98M-param v4 `looped_transformer`:
  - 1 prelude block + 2 shared recurrent blocks * K loops + 1 postlude block (d=128, H=8)
  - 3 extra global features (`global[32..35]`) and 3 extra native draw logits (`3600..3602`)
  - Per-step random K ∈ `loop_choices` (default 1,2,3,4,6) -> single checkpoint powers adaptive difficulty!
  - Full soft-KL distillation against teacher's legal board probabilities + value MSE
  - Value-calibrated synthetic mutual-draw supervision (Offer / Accept / Decline)

Usage:
  python -m junqi_zero.mlx_distill_v4 \
    --teacher runs/m3max_tf_v3_pg3/latest.pt \
    --out runs/m3max_v4_looped/distill.pt \
    --games 2000 --epochs 3
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from . import _core
from .mlx_model import (
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from .mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from .model import (
    ACTION_ACCEPT_DRAW,
    ACTION_DECLINE_DRAW,
    ACTION_OFFER_DRAW,
    ACTION_SPACE,
    ACTION_SPACE_V4,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)


@dataclass
class DistillV4Config:
    teacher: str
    out: str = "runs/m1max_v4_looped/distill.pt"
    games: int = 1200
    epochs: int = 3
    batch_size: int = 512
    lr: float = 1.4e-3
    min_lr_ratio: float = 0.08
    weight_decay: float = 1e-4
    optimizer: str = "muon"
    channels: int = 128
    num_heads: int = 8
    num_prelude: int = 1
    num_loop_blocks: int = 2
    num_postlude: int = 1
    default_loops: int = 3
    max_loops: int = 8
    loop_choices: str = "1,2,3,4,6"
    max_total_steps: int = 400
    teacher_temp: float = 0.9
    opening_temp: float = 1.25
    explore_eps: float = 0.08
    draw_synth_prob: float = 0.22
    seed: int = 2026


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _collect_teacher_dataset(
    teacher_runner: MlxInferenceRunner,
    cfg: DistillV4Config,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Plays ultra-fast zero-copy Rust `PgEnvBatch(mutual_draw=True)` games with the v3 teacher."""
    batch_games = 256
    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    val_list: list[float] = []
    off_list: list[int] = [0]
    act_list: list[np.ndarray] = []
    prob_list: list[np.ndarray] = []
    # Draw target metadata: (is_pending_draw, can_offer_draw, steps_since_cap, total_steps)
    meta_list: list[tuple[int, int, int, int]] = []

    games_done = 0
    total_steps_sum = 0
    t0 = time.perf_counter()

    while games_done < cfg.games:
        n = min(batch_games, cfg.games - games_done)
        env = _core.PgEnvBatch(
            n,
            seed=cfg.seed * 1000 + games_done,
            max_total_steps=cfg.max_total_steps,
            mutual_draw=True,
        )
        active = env.active_indices()
        ply = 0

        while active:
            b = len(active)
            sp_bytes, gl_bytes, off_bytes, act_bytes = env.encode_batch(active)
            sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(b, SPATIAL_CHANNELS, NODE_COUNT)
            gl_v4 = np.frombuffer(gl_bytes, dtype=np.float32).reshape(b, GLOBAL_FEATURES_V4)
            offsets = np.frombuffer(off_bytes, dtype=np.uint32)
            acts_flat = np.frombuffer(act_bytes, dtype=np.uint16)

            gl_t = np.ascontiguousarray(gl_v4[:, :GLOBAL_FEATURES])
            logits_mx, vals_mx = teacher_runner._forward(mx.array(sp_np), mx.array(gl_t))
            mx.eval(logits_mx, vals_mx)
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            vals_np = np.asarray(vals_mx, dtype=np.float32)

            # Build padded (b, 3603) logits so Rust `sample_and_step` never picks draw actions (>=3600).
            logits_pad = np.full((b, ACTION_SPACE_V4), -1e9, dtype=np.float32)
            logits_pad[:, :ACTION_SPACE] = logits_np

            temp = cfg.opening_temp if ply < 10 else cfg.teacher_temp
            # Apply slight explore_eps noise via uniform random logits override on selected rows.
            if cfg.explore_eps > 0.0:
                exp_mask = rng.random(b) < cfg.explore_eps
                if np.any(exp_mask):
                    logits_pad[exp_mask, :ACTION_SPACE] = 0.0

            # Strictly exclude mutual-draw actions (>= 3600) from the CSR mask passed to Rust `sample_and_step`
            # (avoiding float32 `exp(-40)` tail rounding ever picking OFFER_DRAW during teacher rollout).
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
                t_raw = raw - float(np.max(raw))
                t_exp = np.exp(np.clip(t_raw, -30.0, 0.0))
                t_probs = t_exp / float(np.sum(t_exp))

                sp_list.append(sp_np[i].astype(np.float16))
                gl_list.append(gl_v4[i].copy())
                val_list.append(float(vals_np[i]))
                act_list.append(acts.astype(np.uint16, copy=True))
                prob_list.append(t_probs.astype(np.float32, copy=False))
                off_list.append(off_list[-1] + int(acts.size))

                no_cap_denom = 70.0 if gl_v4[i, 4] > 0.5 else 300.0
                steps_since_cap = int(round(float(gl_v4[i, 5]) * no_cap_denom))
                tot_steps = int(round(float(gl_v4[i, 6]) * 400.0))
                meta_list.append((0, 1 if gl_v4[i, 33] > 0.5 else 0, steps_since_cap, tot_steps))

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
            f"  [Distill Rollout] {games_done}/{cfg.games} games | pos={len(val_list):,} | "
            f"avg_len={total_steps_sum / games_done:.1f} | {games_done / max(1e-6, dt / 3600):.0f} g/h",
            flush=True,
        )

    return {
        "sp": np.stack(sp_list, axis=0),
        "gl": np.stack(gl_list, axis=0),
        "val": np.asarray(val_list, dtype=np.float32),
        "off": np.asarray(off_list, dtype=np.int64),
        "act": np.concatenate(act_list, axis=0),
        "prob": np.concatenate(prob_list, axis=0),
        "meta": np.asarray(meta_list, dtype=np.int32),
    }


def _fill_draw_targets(
    pol_batch: np.ndarray,
    mask_batch: np.ndarray,
    gl_batch: np.ndarray,
    val_batch: np.ndarray,
    meta_batch: np.ndarray,
    draw_mask_batch: np.ndarray,
    draw_tgt_batch: np.ndarray,
    draw_synth_prob: float,
    rng: np.random.Generator,
) -> None:
    """Populate synthetic native mutual-draw supervision for both offer and response states."""
    bs = val_batch.shape[0]
    draw_mask_batch.fill(False)
    draw_tgt_batch.fill(0.0)

    for i in range(bs):
        v = float(val_batch[i])
        can_offer = int(meta_batch[i, 1]) == 1
        no_cap = int(meta_batch[i, 2])
        tot = int(meta_batch[i, 3])

        # With probability `draw_synth_prob`, convert a eligible board position into a synthetic
        # incoming draw-offer response state (`global[32]=1, global[33]=0`) so the draw head
        # sees abundant balanced Accept/Decline training signal across the entire value range.
        if tot >= 20 and rng.random() < draw_synth_prob:
            gl_batch[i, 32] = 1.0
            gl_batch[i, 33] = 0.0
            gl_batch[i, 34] = 0.0
            # Board moves are irrelevant on a response turn; supervise draw head sharply!
            stagnant_bonus = 0.12 if (no_cap >= 22 or tot >= 120) else 0.0
            p_acc = _sigmoid((-v + stagnant_bonus) * 9.0)
            p_acc = min(0.98, max(0.02, p_acc))
            draw_mask_batch[i, 1] = True  # ACCEPT
            draw_mask_batch[i, 2] = True  # DECLINE
            draw_tgt_batch[i, 1] = p_acc
            draw_tgt_batch[i, 2] = 1.0 - p_acc
            # Keep board loss weight normal (mask untouched) so board representation stays sharp.
            continue

        if can_offer:
            # Offer draw target: very rare when winning, gentle rise when deadlocked/losing.
            if no_cap >= 30 and v <= 0.06:
                p_offer = min(0.45, 0.15 + 0.008 * (no_cap - 30) + max(0.0, -v) * 0.25)
            elif v <= -0.35 and tot >= 50:
                p_offer = 0.22
            else:
                p_offer = 0.01
            draw_mask_batch[i, 0] = True  # OFFER
            draw_tgt_batch[i, 0] = p_offer
            # Compare OFFER logit vs baseline board max logit via auxiliary binary CE inside draw_head:
            # draw_tgt[i, 1] unused when only offer slot active; handled cleanly via BCE on logit 3600!
            draw_tgt_batch[i, 1] = 0.0


def run_distill_v4(cfg: DistillV4Config) -> Path:
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    mx.random.seed(cfg.seed)
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)

    loop_choices = [int(x.strip()) for x in cfg.loop_choices.split(",") if x.strip()]
    if not loop_choices:
        loop_choices = [cfg.default_loops]

    # 1. Load teacher model into fast FP16 MLX runner
    teacher_model, teacher_cfg, teacher_iter = load_pt_into_mlx(cfg.teacher)
    teacher_runner = MlxInferenceRunner(teacher_cfg, use_fp16=True)
    teacher_runner.sync_from(teacher_model)
    print(
        f"[v4 Distill] Teacher={cfg.teacher} (iter={teacher_iter}, arch={teacher_cfg.arch}, "
        f"{teacher_cfg.num_blocks}L d={teacher_cfg.channels}) | loop_choices={loop_choices}"
    )

    # 2. Collect teacher soft-policy dataset across all 16 rules
    ds = _collect_teacher_dataset(teacher_runner, cfg, rng)
    num_pos = ds["val"].shape[0]
    del teacher_runner, teacher_model
    mx.clear_cache()

    # 3. Initialize compact v4 Looped-Transformer
    v4_cfg = ModelConfig(
        arch="looped_transformer",
        channels=cfg.channels,
        num_blocks=cfg.num_prelude + cfg.num_loop_blocks + cfg.num_postlude,
        num_heads=cfg.num_heads,
        num_prelude=cfg.num_prelude,
        num_loop_blocks=cfg.num_loop_blocks,
        num_postlude=cfg.num_postlude,
        default_loops=cfg.default_loops,
        max_loops=max(cfg.max_loops, max(loop_choices)),
        enable_mutual_draw=True,
        global_features=GLOBAL_FEATURES_V4,
    )
    model = MlxJunqiZeroNet(v4_cfg)
    mx.eval(model.parameters())
    optimizer = MlxHybridMuonAdamW(model, kind=cfg.optimizer, weight_decay=cfg.weight_decay)
    opt_counts = optimizer.param_counts
    print(
        f"[v4 Distill] Student=looped_transformer ({v4_cfg.num_prelude}+{v4_cfg.num_loop_blocks}xK+{v4_cfg.num_postlude}, "
        f"d={v4_cfg.channels} H={v4_cfg.num_heads}) | Params={count_mlx_parameters(model):,} "
        f"(muon={opt_counts['muon_params']:,}, adamw={opt_counts['adamw_params']:,}) | positions={num_pos:,}"
    )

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
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
            draw_m: mx.array,
            draw_t: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=k)
            logits32 = logits.astype(mx.float32)
            pred_v32 = pred_v.astype(mx.float32)

            board_logits = logits32[:, :ACTION_SPACE]
            draw_logits = logits32[:, ACTION_SPACE:]

            # Board soft-KL / cross-entropy
            neg_inf = mx.array(-1e9, dtype=mx.float32)
            masked_l = mx.where(legal_m, board_logits, neg_inf)
            log_probs = masked_l - mx.logsumexp(masked_l, axis=-1, keepdims=True)
            pol_loss = -mx.mean(mx.sum(pol_t * log_probs, axis=-1))

            # Value MSE
            val_loss = mx.mean((pred_v32 - val_t) ** 2)

            # Mutual draw head auxiliary loss:
            # - On response states (draw_m[:, 1] & draw_m[:, 2]): 2-way soft CE over [ACCEPT, DECLINE]
            # - On offer-eligible states (draw_m[:, 0]): calibrated BCE on offer logit relative to 0
            resp_active = draw_m[:, 1]
            resp_l = draw_logits[:, 1:3]
            resp_lp = resp_l - mx.logsumexp(resp_l, axis=-1, keepdims=True)
            resp_ce = -mx.sum(draw_t[:, 1:3] * resp_lp, axis=-1)
            resp_loss = mx.sum(mx.where(resp_active, resp_ce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(resp_active.astype(mx.float32)) + 1e-6
            )

            offer_active = draw_m[:, 0]
            offer_l = draw_logits[:, 0]
            offer_bce = mx.logaddexp(mx.array(0.0, dtype=mx.float32), offer_l) - draw_t[:, 0] * offer_l
            offer_loss = mx.sum(mx.where(offer_active, offer_bce, mx.array(0.0, dtype=mx.float32))) / (
                mx.sum(offer_active.astype(mx.float32)) + 1e-6
            )
            draw_loss = resp_loss + 0.5 * offer_loss

            pred_best = mx.argmax(masked_l, axis=-1)
            tgt_best = mx.argmax(pol_t, axis=-1)
            top1_acc = mx.mean((pred_best == tgt_best).astype(mx.float32))

            total = pol_loss + 2.0 * val_loss + 0.35 * draw_loss
            return total, (pol_loss, val_loss, draw_loss, top1_acc)

        vg = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def _step(
            sp_b: mx.array,
            gl_b: mx.array,
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
            draw_m: mx.array,
            draw_t: mx.array,
            lr_arr: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
            fp32_params = model.trainable_parameters()
            (_tot, metrics), grads = vg(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t, draw_m, draw_t)
            model.update(fp32_params)
            optimizer.apply_gradients(grads, model, lr_arr)
            return metrics

        step_fn_by_k[k] = _step
        return _step

    bs = min(cfg.batch_size, num_pos)
    steps_per_epoch = max(1, num_pos // bs)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, min(60, total_steps // 12))

    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES_V4), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)
    draw_m_b = np.zeros((bs, 3), dtype=np.bool_)
    draw_t_b = np.zeros((bs, 3), dtype=np.float32)

    order = np.arange(num_pos, dtype=np.int64)
    sp_all = ds["sp"]
    gl_all = ds["gl"]
    val_all = ds["val"]
    off_all = ds["off"]
    act_all = ds["act"]
    prob_all = ds["prob"]
    meta_all = ds["meta"]

    global_step = 0
    for ep in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        rng.shuffle(order)
        pl_s = vl_s = dl_s = acc_s = 0.0

        for s in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = cfg.lr * (0.15 + 0.85 * (global_step / warmup_steps))
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                cur_lr = cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos)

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

            _fill_draw_targets(pol_b, mask_b, gl_b, val_b, meta_all[idxs], draw_m_b, draw_t_b, cfg.draw_synth_prob, rng)

            k = int(loop_choices[int(rng.integers(0, len(loop_choices)))])
            step_fn = get_step_fn(k)
            pl, vl, dl, acc = step_fn(
                mx.array(sp_b),
                mx.array(gl_b),
                mx.array(pol_b),
                mx.array(mask_b),
                mx.array(val_b),
                mx.array(draw_m_b),
                mx.array(draw_t_b),
                mx.array(cur_lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, dl, acc, model.state, optimizer.state)
            pl_s += float(pl.item())
            vl_s += float(vl.item())
            dl_s += float(dl.item())
            acc_s += float(acc.item())

        dt = time.perf_counter() - t_ep
        print(
            f"[v4 Distill Ep {ep:02d}/{cfg.epochs:02d}] time={dt:.1f}s | lr={cur_lr:.2e} | "
            f"pol={pl_s/steps_per_epoch:.4f} val={vl_s/steps_per_epoch:.4f} draw={dl_s/steps_per_epoch:.4f} | "
            f"top1_teacher_acc={100.0 * acc_s / steps_per_epoch:.1f}%",
            flush=True,
        )

    save_mlx_as_pt(
        model,
        v4_cfg,
        iteration=0,
        target=out_path,
        extra={"distilled_from": cfg.teacher, "loop_choices": loop_choices, "distill_games": cfg.games},
    )
    print(f"[v4 Distill] Saved looped v4 checkpoint -> {out_path}")
    return out_path


def parse_args() -> DistillV4Config:
    p = argparse.ArgumentParser(description="Distill a v3 checkpoint into compact v4 Looped-Transformer + Mutual Draw")
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", default="runs/m1max_v4_looped/distill.pt")
    p.add_argument("--games", type=int, default=1200)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-prelude", type=int, default=1)
    p.add_argument("--num-loop-blocks", type=int, default=2)
    p.add_argument("--num-postlude", type=int, default=1)
    p.add_argument("--default-loops", type=int, default=3)
    p.add_argument("--max-loops", type=int, default=8)
    p.add_argument("--loop-choices", default="1,2,3,4,6")
    p.add_argument("--max-total-steps", type=int, default=400)
    p.add_argument("--teacher-temp", type=float, default=0.9)
    p.add_argument("--opening-temp", type=float, default=1.25)
    p.add_argument("--explore-eps", type=float, default=0.08)
    p.add_argument("--draw-synth-prob", type=float, default=0.22)
    p.add_argument("--seed", type=int, default=2026)
    return DistillV4Config(**vars(p.parse_args()))


if __name__ == "__main__":
    run_distill_v4(parse_args())
