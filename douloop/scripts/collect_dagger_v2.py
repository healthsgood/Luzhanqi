"""Multi-core fp16 Hybrid DAgger collector storing raw dual-teacher scores (PDC logits + DZ Q).

Game mix (gi % 6, seat_rot = gi % 3):
  0: v2 vs v2              (student self-play)
  1: v2(L) vs PDC(P)       (student Landlord vs PDC)
  2: PDC(L) vs v2(P)       (PDC Landlord vs student Peasant)
  3: v2(L) vs DZ(P)        (student Landlord vs DZ)
  4: DZ(L) vs v2(P)        (DZ Landlord vs student Peasant)
  5: PDC vs DZ             (alternating L/P teacher anchor)

Every m > 1 state is labeled by BOTH teachers (saving calibrated p_blend AND raw pdc_logits/dz_q).
All large float arrays are stored as float16 to cut disk & RAM in half (~0.125 GB / 1K games).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from douloop import _core
from douloop.model import DouLoopConfig, DouLoopNet, load_mlx_npz_into_torch
from douloop.teachers import DualTeacherBundle


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(1e-12, float(e.sum()))


def _rollout_chunk(args: tuple) -> dict[str, np.ndarray]:
    (
        worker_id, start_game, num_games, max_hist, max_actions, seed0,
        t_pdc, t_dz, w_pdc_l, w_pdc_p,
        student_npz, d_model, loop_blocks, loops, v2,
    ) = args
    torch.set_num_threads(1)
    teachers = DualTeacherBundle()

    student_cfg = DouLoopConfig(
        static_dim=_core.DL_STATIC_FEATS,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=max_hist,
        d_model=d_model,
        num_heads=4,
        num_loop_blocks=loop_blocks,
        default_loops=loops,
        role_in_adaln=v2,
        cond_dim=16 if v2 else 0,
        semantic_tokens=v2,
        act_loops=2 if v2 else 1,
    )
    student = DouLoopNet(student_cfg)
    load_mlx_npz_into_torch(student, student_npz)
    student.eval()

    rng = np.random.default_rng(seed0 + start_game * 17 + worker_id)

    s_list, h_list, hv_list, a_list, av_list, r_list, p_list = [], [], [], [], [], [], []
    pdc_list, dz_list = [], []
    wp_list, ev_list, seat_list, mode_list = [], [], [], []
    ent_pdc_sum = ent_dz_sum = ent_cnt = 0
    mode_counts = np.zeros(6, dtype=np.int64)

    with torch.no_grad():
        for offset in range(num_games):
            gi = start_game + offset
            mode = gi % 6
            mode_counts[mode] += 1
            e = _core.GameEngine(seed=seed0 + gi, seat_rot=gi % 3)
            # Determine actor kind for Landlord (0) and Peasants (1, 2)
            if mode == 0:
                l_actor, p_actor = "v2", "v2"
            elif mode == 1:
                l_actor, p_actor = "v2", "pdc"
            elif mode == 2:
                l_actor, p_actor = "pdc", "v2"
            elif mode == 3:
                l_actor, p_actor = "v2", "dz"
            elif mode == 4:
                l_actor, p_actor = "dz", "v2"
            else:
                if (gi // 6) % 2 == 0:
                    l_actor, p_actor = "pdc", "dz"
                else:
                    l_actor, p_actor = "dz", "pdc"

            ep_start = len(s_list)
            ep_seats: list[int] = []

            while not e.over:
                m = e.num_legal()
                if m <= 0:
                    break
                seat = e.turn
                actor = l_actor if seat == 0 else p_actor

                xi, sq, _, af = e.encode_pdc()
                z, xb, xd = e.encode_douzero()
                pdc_logits = teachers.pdc[seat].score_single(
                    torch.tensor(xi, dtype=torch.float32),
                    torch.tensor(sq, dtype=torch.float32).view(10, 540),
                    torch.tensor(af, dtype=torch.float32).view(m, 186),
                ).numpy()
                dz_vals = teachers.dz[seat].score_single(
                    torch.tensor(z, dtype=torch.float32).view(5, 162),
                    torch.tensor(xb, dtype=torch.float32).view(m, xd),
                ).numpy()

                p_pdc = _softmax(pdc_logits / t_pdc)
                p_dz = _softmax(dz_vals / t_dz)
                wp = w_pdc_l if seat == 0 else w_pdc_p
                p_blend = wp * p_pdc + (1.0 - wp) * p_dz

                s_v = h_v = a_v = r_v = None
                h_arr = h_ok = a_arr = None
                if m > 1 or actor == "v2":
                    s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
                    h_arr = np.asarray(h_v, dtype=np.float32).reshape(max_hist, _core.DL_HIST_DIM)
                    h_ok = np.abs(h_arr).sum(axis=1) > 0
                    a_arr = np.asarray(a_v, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)

                if m > 1:
                    ent_pdc_sum += float(-(p_pdc * np.log(np.maximum(p_pdc, 1e-12))).sum())
                    ent_dz_sum += float(-(p_dz * np.log(np.maximum(p_dz, 1e-12))).sum())
                    ent_cnt += 1

                    pdc_rel = pdc_logits - float(np.max(pdc_logits))
                    if m > max_actions:
                        keep = np.argsort(-p_blend)[:max_actions]
                        a_pad = a_arr[keep].astype(np.float16)
                        av_pad = np.ones(max_actions, dtype=bool)
                        p_pad = p_blend[keep]
                        p_pad = (p_pad / max(1e-12, float(p_pad.sum()))).astype(np.float16)
                        pdc_pad = np.clip(pdc_rel[keep], -32.0, 0.0).astype(np.float16)
                        dz_pad = np.clip(dz_vals[keep], -32.0, 32.0).astype(np.float16)
                    else:
                        a_pad = np.zeros((max_actions, _core.DL_ACT_DIM), dtype=np.float16)
                        av_pad = np.zeros(max_actions, dtype=bool)
                        p_pad = np.zeros(max_actions, dtype=np.float16)
                        pdc_pad = np.zeros(max_actions, dtype=np.float16)
                        dz_pad = np.zeros(max_actions, dtype=np.float16)
                        a_pad[:m] = a_arr.astype(np.float16)
                        av_pad[:m] = True
                        p_pad[:m] = p_blend.astype(np.float16)
                        pdc_pad[:m] = np.clip(pdc_rel, -32.0, 0.0).astype(np.float16)
                        dz_pad[:m] = np.clip(dz_vals, -32.0, 32.0).astype(np.float16)

                    s_list.append(np.asarray(s_v, dtype=np.float16))
                    h_list.append(h_arr.astype(np.float16))
                    hv_list.append(h_ok)
                    a_list.append(a_pad)
                    av_list.append(av_pad)
                    r_list.append(np.asarray(r_v, dtype=np.float16))
                    p_list.append(p_pad)
                    pdc_list.append(pdc_pad)
                    dz_list.append(dz_pad)
                    ep_seats.append(seat)

                if m == 1:
                    act = 0
                elif actor == "v2":
                    # Slice history to actual valid suffix (faster CPU forward, exact same output)
                    logits_t, _, _ = student(
                        torch.from_numpy(np.asarray(s_v, dtype=np.float32))[None, :],
                        torch.from_numpy(h_arr)[None, :, :],
                        torch.from_numpy(a_arr)[None, :, :],
                        torch.from_numpy(np.asarray(r_v, dtype=np.float32))[None, :],
                        torch.from_numpy(h_ok)[None, :],
                        torch.ones((1, m), dtype=torch.bool),
                        num_loops=loops,
                    )
                    lg = logits_t[0].numpy()
                    if e.seq_len < 6:
                        ps = _softmax(lg)
                        ps = np.power(np.maximum(ps, 1e-8), 1.4)
                        ps /= ps.sum()
                        act = int(rng.choice(m, p=ps))
                    else:
                        act = int(np.argmax(lg))
                elif actor == "pdc":
                    if e.seq_len < 6:
                        ps = np.power(np.maximum(p_pdc, 1e-8), 1.4)
                        ps /= ps.sum()
                        act = int(rng.choice(m, p=ps))
                    else:
                        act = int(np.argmax(pdc_logits))
                else:
                    if e.seq_len < 6:
                        ps = np.power(np.maximum(p_dz, 1e-8), 1.4)
                        ps /= ps.sum()
                        act = int(rng.choice(m, p=ps))
                    else:
                        act = int(np.argmax(dz_vals))

                e.step_index(act)

            if e.over:
                for st in ep_seats:
                    wp_list.append(e.win_target(st))
                    ev_list.append(e.payoff(st))
                    seat_list.append(st)
                    mode_list.append(mode)
            else:
                del s_list[ep_start:], h_list[ep_start:], hv_list[ep_start:]
                del a_list[ep_start:], av_list[ep_start:], r_list[ep_start:]
                del p_list[ep_start:], pdc_list[ep_start:], dz_list[ep_start:]

    return {
        "s": np.stack(s_list, axis=0),
        "h": np.stack(h_list, axis=0),
        "hv": np.stack(hv_list, axis=0),
        "a": np.stack(a_list, axis=0),
        "av": np.stack(av_list, axis=0),
        "r": np.stack(r_list, axis=0),
        "p": np.stack(p_list, axis=0),
        "pdc_logits": np.stack(pdc_list, axis=0),
        "dz_q": np.stack(dz_list, axis=0),
        "wp": np.asarray(wp_list, dtype=np.float32),
        "ev": np.asarray(ev_list, dtype=np.float32),
        "seat": np.asarray(seat_list, dtype=np.int8),
        "mode": np.asarray(mode_list, dtype=np.int8),
        "ent_pdc_sum": np.asarray([ent_pdc_sum], dtype=np.float64),
        "ent_dz_sum": np.asarray([ent_dz_sum], dtype=np.float64),
        "ent_cnt": np.asarray([ent_cnt], dtype=np.int64),
        "mode_counts": mode_counts,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--student-npz", required=True)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--loop-blocks", type=int, default=4)
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--v1", dest="v2", action="store_false")
    p.set_defaults(v2=True)
    p.add_argument("--games", type=int, default=33000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-actions", type=int, default=96)
    p.add_argument("--t-pdc", type=float, default=1.3)
    p.add_argument("--t-dz", type=float, default=0.05)
    p.add_argument("--w-pdc-l", type=float, default=0.35)
    p.add_argument("--w-pdc-p", type=float, default=0.65)
    p.add_argument("--seed", type=int, default=888001)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_workers = max(1, min(args.workers, args.games))
    per = args.games // n_workers
    rem = args.games % n_workers
    chunks = []
    cur = 0
    for wid in range(n_workers):
        ng = per + (1 if wid < rem else 0)
        if ng <= 0:
            continue
        chunks.append((
            wid, cur, ng, args.max_hist, args.max_actions, args.seed,
            args.t_pdc, args.t_dz, args.w_pdc_l, args.w_pdc_p,
            args.student_npz, args.d_model, args.loop_blocks, args.loops, args.v2,
        ))
        cur += ng

    print(
        f"[DAgger] Collecting {args.games:,} games ({n_workers} workers, seed={args.seed}) "
        f"driver={args.student_npz} -> {out_path} (fp16 + raw pdc_logits/dz_q)",
        flush=True,
    )
    if n_workers == 1:
        parts = [_rollout_chunk(chunks[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_rollout_chunk, chunks))

    keys = ("s", "h", "hv", "a", "av", "r", "p", "pdc_logits", "dz_q", "wp", "ev", "seat", "mode")
    merged = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in keys}
    ent_cnt = int(sum(pt["ent_cnt"][0] for pt in parts))
    ent_pdc = float(sum(pt["ent_pdc_sum"][0] for pt in parts)) / max(1, ent_cnt)
    ent_dz = float(sum(pt["ent_dz_sum"][0] for pt in parts)) / max(1, ent_cnt)
    mc = sum(pt["mode_counts"] for pt in parts)
    del parts

    np.savez(out_path, **merged)
    dt = time.time() - t0
    sz_gb = out_path.stat().st_size / 1e9
    print(
        f"[DAgger] Saved {merged['s'].shape[0]:,} states ({sz_gb:.2f} GB fp16) in {dt:.1f}s "
        f"({args.games/dt:.1f} g/s) | H: PDC={ent_pdc:.3f} DZ={ent_dz:.3f} | modes={mc.tolist()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
