"""DAgger Blind-Spot Distillation for Tiny S5 (21K) vs Gen 7 Heuristic.

Plays the student (`S5`) against a mix of Rust Gen 7 heuristics (sharp/med/weak),
harvests positions strictly from games where the student LOST or DREW (plus a 20%
anchor sample from won games to prevent forgetting), labels them with the undefeated
`g7_pg23_auto` (`best.pt`) teacher, and fine-tunes the student cleanly at K=3.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from junqi_zero import _core
from junqi_zero.eval_arena import _logits_to_legal_policies
from junqi_zero.mlx_model import cast_mlx_params, load_pt_into_mlx, save_mlx_as_pt
from junqi_zero.mlx_train import MlxHybridMuonAdamW, MlxInferenceRunner
from junqi_zero.model import (
    ACTION_SPACE,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_V4,
    NODE_COUNT,
    SPATIAL_CHANNELS,
)


def collect_blind_spots(
    student_runner: MlxInferenceRunner,
    student_k: int,
    teacher_runner: MlxInferenceRunner,
    teacher_is_v4: bool,
    teacher_loops: int | None,
    pairs: int,
    seed: int,
    win_keep_prob: float = 0.15,
    sharp_focus: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    temps = [0.0, 0.0, 0.0, 0.35, 0.85] if sharp_focus else [0.0, 0.35, 0.85]
    sp_keep: list[np.ndarray] = []
    gl_keep: list[np.ndarray] = []
    val_keep: list[float] = []
    off_keep: list[int] = [0]
    act_keep: list[np.ndarray] = []
    prob_keep: list[np.ndarray] = []

    tot_w = tot_l = tot_d = 0
    kept_games = 0
    batch_pairs = 128
    done = 0
    t0 = time.perf_counter()

    while done < pairs:
        npairs = min(batch_pairs, pairs - done)
        engines: list[_core.GameEngine] = []
        a_is_p0: list[bool] = []
        g_temps: list[float] = []
        for i in range(npairs):
            g_t = temps[(done + i) % len(temps)]
            e1 = _core.GameEngine.new_sampled_rules(seed=seed * 100 + done + i, max_total_steps=400, mutual_draw=False)
            e2 = e1.clone_engine()
            engines.extend([e1, e2])
            a_is_p0.extend([True, False])
            g_temps.extend([g_t, g_t])

        trajs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(len(engines))]
        recent_moves: list[list[deque[int]]] = [[deque(maxlen=2), deque(maxlen=2)] for _ in range(len(engines))]
        active = list(range(len(engines)))
        ply = 0

        while active:
            grp_a = [i for i in active if (engines[i].current_turn == 0) == a_is_p0[i]]
            grp_g7 = [i for i in active if (engines[i].current_turn == 0) != a_is_p0[i]]
            if grp_a:
                b = len(grp_a)
                sp_np = np.empty((b, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
                gl_np = np.empty((b, GLOBAL_FEATURES_V4), dtype=np.float32)
                legal_list: list[list[int]] = []
                for i, gi in enumerate(grp_a):
                    s_f, g_f = engines[gi].encode_observation_v4(sym=0)
                    sp_np[i] = np.asarray(s_f, dtype=np.float32).reshape(SPATIAL_CHANNELS, NODE_COUNT)
                    gl_np[i] = np.asarray(g_f, dtype=np.float32)
                    acts = [a for a in engines[gi].legal_actions() if a < ACTION_SPACE]
                    legal_list.append(acts)
                    trajs[gi].append((sp_np[i].copy(), gl_np[i].copy(), np.asarray(acts, dtype=np.uint16)))

                logits_mx, vals_mx = student_runner.forward_with_loops(mx.array(sp_np), mx.array(gl_np), student_k)
                mx.eval(logits_mx, vals_mx)
                pols = _logits_to_legal_policies(
                    np.asarray(logits_mx, dtype=np.float32),
                    np.asarray(vals_mx, dtype=np.float32),
                    legal_list,
                )
                for gi, (acts, probs, _) in zip(grp_a, pols):
                    if not acts:
                        continue
                    ts = engines[gi].current_turn
                    p_arr = np.asarray(probs, dtype=np.float32).copy()
                    hist = recent_moves[gi][ts]
                    if hist and len(acts) > 1:
                        pen = {divmod(pa, NODE_COUNT)[1] * NODE_COUNT + divmod(pa, NODE_COUNT)[0] for pa in hist if 0 <= pa < ACTION_SPACE}
                        for ai, aid in enumerate(acts):
                            if aid in pen:
                                p_arr[ai] *= 0.1
                    if ply < 12:
                        p = np.power(np.maximum(p_arr, 1e-8), 1.0 / 0.35)
                        p /= max(1e-8, float(p.sum()))
                        act = acts[int(rng.choice(len(acts), p=p))]
                    else:
                        act = acts[int(np.argmax(p_arr))]
                    recent_moves[gi][ts].append(act)
                    engines[gi].apply_action(act)

            for gi in grp_g7:
                ts = engines[gi].current_turn
                hist = recent_moves[gi][ts]
                prev_mv = hist[-1] if hist else None
                act = engines[gi].g7_action(prev_mv, g_temps[gi], seed * 10007 + done * 97 + gi * 31 + ply)
                if act is not None:
                    recent_moves[gi][ts].append(int(act))
                    engines[gi].apply_action(int(act))

            active = [i for i in active if not engines[i].is_over]
            ply += 1

        # Keep ALL positions from losses/draws (2x weight on losses via duplicate) + small anchor slice from wins
        batch_sp: list[np.ndarray] = []
        batch_gl: list[np.ndarray] = []
        batch_acts: list[np.ndarray] = []
        for gi, eng in enumerate(engines):
            copies = 1
            if eng.phase in (1, 2):
                if (eng.phase == 1) == a_is_p0[gi]:
                    tot_w += 1
                    if rng.random() >= win_keep_prob:
                        continue
                else:
                    tot_l += 1
                    copies = 2 if sharp_focus else 1
            else:
                tot_d += 1
            kept_games += 1
            for _ in range(copies):
                for s_a, g_a, acts_a in trajs[gi]:
                    if acts_a.size > 0:
                        batch_sp.append(s_a)
                        batch_gl.append(g_a)
                        batch_acts.append(acts_a)

        # Label blind-spot positions with teacher (supports both v3 and v4 looped_transformer!)
        if batch_sp:
            m = len(batch_sp)
            for s0 in range(0, m, 512):
                s1 = min(m, s0 + 512)
                sp_b = np.stack(batch_sp[s0:s1], axis=0)
                gl_b = np.stack(batch_gl[s0:s1], axis=0)
                if teacher_is_v4:
                    gl_t = gl_b.copy()
                    gl_t[:, 32:35] = 0.0
                    tl_mx, tv_mx = teacher_runner.forward_with_loops(mx.array(sp_b), mx.array(gl_t), teacher_loops)
                else:
                    gl_t = np.ascontiguousarray(gl_b[:, :GLOBAL_FEATURES])
                    tl_mx, tv_mx = teacher_runner._forward(mx.array(sp_b), mx.array(gl_t))
                mx.eval(tl_mx, tv_mx)
                tl = np.asarray(tl_mx, dtype=np.float32)
                tv = np.asarray(tv_mx, dtype=np.float32)
                for j in range(s1 - s0):
                    acts = batch_acts[s0 + j]
                    raw = tl[j, acts]
                    ex = np.exp(np.clip(raw - float(np.max(raw)), -30.0, 0.0))
                    probs = ex / float(np.sum(ex))
                    sp_keep.append(sp_b[j].astype(np.float16))
                    gl_keep.append(gl_b[j])
                    val_keep.append(float(tv[j]))
                    act_keep.append(acts)
                    prob_keep.append(probs.astype(np.float32))
                    off_keep.append(off_keep[-1] + int(acts.size))

        done += npairs
        print(
            f"  [DAgger Rollout] {done*2}/{pairs*2} games | W={tot_w} L={tot_l} D={tot_d} | "
            f"kept_games={kept_games} pos={len(val_keep):,} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    return {
        "sp": np.stack(sp_keep, axis=0),
        "gl": np.stack(gl_keep, axis=0),
        "val": np.asarray(val_keep, dtype=np.float32),
        "off": np.asarray(off_keep, dtype=np.int64),
        "act": np.concatenate(act_keep, axis=0),
        "prob": np.concatenate(prob_keep, axis=0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--student", default="runs/m1max_s5_21k_rl1/latest.pt")
    p.add_argument("--teacher", default="runs/m1max_g7_nomcts/best.pt")
    p.add_argument("--out", default="runs/m1max_s5_g7_killer/dagger_init.pt")
    p.add_argument("--pairs", type=int, default=600)
    p.add_argument("--student-k", type=int, default=3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--teacher-loops", type=int, default=3)
    p.add_argument("--sharp-focus", action="store_true")
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)

    s_model, s_cfg, s_it = load_pt_into_mlx(args.student)
    s_runner = MlxInferenceRunner(s_cfg, use_fp16=True)
    s_runner.sync_from(s_model)

    t_model, t_cfg, _ = load_pt_into_mlx(args.teacher)
    t_runner = MlxInferenceRunner(t_cfg, use_fp16=True)
    t_runner.sync_from(t_model)
    t_is_v4 = int(getattr(t_cfg, "global_features", GLOBAL_FEATURES)) == GLOBAL_FEATURES_V4
    t_loops = args.teacher_loops if t_cfg.arch == "looped_transformer" else None
    del t_model

    print(
        f"[DAgger] Collecting blind-spot games: {args.student} vs G7(sharp_focus={args.sharp_focus}) "
        f"labeled by {args.teacher} (v4={t_is_v4}, K={t_loops})",
        flush=True,
    )
    ds = collect_blind_spots(
        s_runner, args.student_k, t_runner, t_is_v4, t_loops, args.pairs, args.seed,
        sharp_focus=args.sharp_focus,
    )
    del s_runner, t_runner
    mx.clear_cache()

    num_pos = ds["val"].shape[0]
    bs = min(args.batch_size, num_pos)
    steps_per_ep = max(1, num_pos // bs)
    total_steps = steps_per_ep * args.epochs
    optimizer = MlxHybridMuonAdamW(s_model, kind="muon", weight_decay=1e-4)
    compile_state = [s_model.state, optimizer.state]

    def loss_fn(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t):
        s_model.update(cast_mlx_params(fp32_params, mx.bfloat16))
        logits, pred_v = s_model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16), num_loops=args.student_k)
        l32 = logits[:, :ACTION_SPACE].astype(mx.float32)
        v32 = pred_v.astype(mx.float32)
        ml = mx.where(legal_m, l32, mx.array(-1e9, dtype=mx.float32))
        lp = ml - mx.logsumexp(ml, axis=-1, keepdims=True)
        pl = -mx.mean(mx.sum(pol_t * lp, axis=-1))
        vl = mx.mean((v32 - val_t) ** 2)
        acc = mx.mean((mx.argmax(ml, axis=-1) == mx.argmax(pol_t, axis=-1)).astype(mx.float32))
        return pl + 2.0 * vl, (pl, vl, acc)

    vg = mx.value_and_grad(loss_fn, argnums=0)

    @partial(mx.compile, inputs=compile_state, outputs=compile_state)
    def step_fn(sp_b, gl_b, pol_t, legal_m, val_t, lr_arr):
        fp32_p = s_model.trainable_parameters()
        (_t, met), grads = vg(fp32_p, sp_b, gl_b, pol_t, legal_m, val_t)
        s_model.update(fp32_p)
        optimizer.apply_gradients(grads, s_model, lr_arr)
        return met

    rng = np.random.default_rng(args.seed + 1)
    order = np.arange(num_pos, dtype=np.int64)
    sp_b = np.empty((bs, SPATIAL_CHANNELS, NODE_COUNT), dtype=np.float32)
    gl_b = np.empty((bs, GLOBAL_FEATURES_V4), dtype=np.float32)
    pol_b = np.zeros((bs, ACTION_SPACE), dtype=np.float32)
    mask_b = np.zeros((bs, ACTION_SPACE), dtype=np.bool_)
    val_b = np.empty((bs,), dtype=np.float32)

    gstep = 0
    for ep in range(1, args.epochs + 1):
        rng.shuffle(order)
        pl_s = vl_s = ac_s = 0.0
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            idxs = order[s * bs : (s + 1) * bs]
            np.copyto(sp_b, ds["sp"][idxs])
            np.copyto(gl_b, ds["gl"][idxs])
            np.copyto(val_b, ds["val"][idxs])
            pol_b.fill(0.0)
            mask_b.fill(False)
            for i, pi in enumerate(idxs):
                p0, p1 = int(ds["off"][pi]), int(ds["off"][pi + 1])
                acts = ds["act"][p0:p1].astype(np.int64)
                pol_b[i, acts] = ds["prob"][p0:p1]
                mask_b[i, acts] = True
            pl, vl, ac = step_fn(
                mx.array(sp_b), mx.array(gl_b), mx.array(pol_b), mx.array(mask_b), mx.array(val_b),
                mx.array(lr, dtype=mx.float32),
            )
            mx.eval(pl, vl, ac, s_model.state, optimizer.state)
            pl_s += float(pl.item())
            vl_s += float(vl.item())
            ac_s += float(ac.item())
        print(
            f"  [DAgger Ep {ep}/{args.epochs}] pol={pl_s/steps_per_ep:.4f} val={vl_s/steps_per_ep:.4f} "
            f"top1={100.0*ac_s/steps_per_ep:.1f}%",
            flush=True,
        )

    save_mlx_as_pt(s_model, s_cfg, s_it, out_path)
    print(f"[DAgger] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
