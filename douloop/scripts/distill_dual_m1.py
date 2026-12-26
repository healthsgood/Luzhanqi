"""M1 Dual-Teacher Distillation for DouLoop (3P Standard + 腾讯欢乐 base).

Collects a shared rollout dataset driven 50/50 by TWO orthogonal SOTA teachers:
  - `PerfectDouCPP` u600000 (MIT, PPO + Oracle; peasant specialist)
  - `DouZero-ADP` (ICML 2021, DMC; landlord specialist)

Every decision state is dual-labeled by BOTH teachers (soft policy average),
plus exact game outcome (`wp_target`) and `symlog(adp_payoff)`.

Trains `DouLoopNet` (`1 + 2×K + 1` Looped-Transformer + Cross-Action Attention)
on Apple Silicon MPS (or CUDA/CPU) and evaluates on duplicate deals against:
  1. `PerfectDouCPP u600000`
  2. `DouZero-ADP`
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from douloop import _core
from douloop.model import DouLoopConfig, DouLoopNet, count_params, symlog
from douloop.teachers import DualTeacherBundle


def _rollout_and_label(
    teachers: DualTeacherBundle,
    num_games: int,
    max_hist: int,
    max_actions: int,
    seed0: int,
    t_pdc: float,
    t_dz: float,
    w_pdc_l: float,
    w_pdc_p: float,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed0)
    s_list: list[np.ndarray] = []
    h_list: list[np.ndarray] = []
    hv_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    av_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []
    wp_list: list[float] = []
    ev_list: list[float] = []
    seat_list: list[int] = []

    t0 = time.time()
    for gi in range(num_games):
        e = _core.GameEngine(seed=seed0 + gi, seat_rot=gi % 3)
        # Mix rollout driver: 50% PDC, 50% DouZero (eliminates single-teacher distribution bias!)
        driver = 0 if (gi % 2 == 0) else 1
        ep_start = len(s_list)
        ep_seats: list[int] = []

        while not e.over:
            m = e.num_legal()
            if m <= 0:
                break
            seat = e.turn
            x_imp, seq, _extra, af = e.encode_pdc()
            z, xb, x_dim = e.encode_douzero()

            pdc_logits = teachers.pdc[seat].score_single(
                torch.tensor(x_imp, dtype=torch.float32),
                torch.tensor(seq, dtype=torch.float32).view(10, 540),
                torch.tensor(af, dtype=torch.float32).view(m, 186),
            ).numpy()
            dz_vals = teachers.dz[seat].score_single(
                torch.tensor(z, dtype=torch.float32).view(5, 162),
                torch.tensor(xb, dtype=torch.float32).view(m, x_dim),
            ).numpy()

            # Compute orthogonal soft-policy blend (higher PDC weight on peasants, DZ on landlord!)
            p_pdc = _softmax(pdc_logits / t_pdc)
            p_dz = _softmax(dz_vals / t_dz)
            wp = w_pdc_l if seat == 0 else w_pdc_p
            p_blend = wp * p_pdc + (1.0 - wp) * p_dz

            if m > 1:
                s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
                h_arr = np.asarray(h_v, dtype=np.float32).reshape(max_hist, _core.DL_HIST_DIM)
                h_ok = (np.abs(h_arr).sum(axis=1) > 0)
                a_arr = np.asarray(a_v, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)

                if m > max_actions:
                    # Keep top-K by blended prob (plus guaranteed argmax)
                    keep = np.argsort(-p_blend)[:max_actions]
                    a_pad = a_arr[keep]
                    av_pad = np.ones(max_actions, dtype=bool)
                    p_pad = p_blend[keep]
                    p_pad = p_pad / max(1e-12, float(p_pad.sum()))
                else:
                    a_pad = np.zeros((max_actions, _core.DL_ACT_DIM), dtype=np.float32)
                    av_pad = np.zeros(max_actions, dtype=bool)
                    p_pad = np.zeros(max_actions, dtype=np.float32)
                    a_pad[:m] = a_arr
                    av_pad[:m] = True
                    p_pad[:m] = p_blend

                s_list.append(np.asarray(s_v, dtype=np.float32))
                h_list.append(h_arr)
                hv_list.append(h_ok)
                a_list.append(a_pad)
                av_list.append(av_pad)
                r_list.append(np.asarray(r_v, dtype=np.float32))
                p_list.append(p_pad)
                ep_seats.append(seat)

            # Sample slightly for opening diversity (first 4 plies)
            if e.seq_len < 4 and m > 1:
                ps = p_pdc if driver == 0 else p_dz
                ps = np.power(np.maximum(ps, 1e-8), 1.5)
                ps /= ps.sum()
                act = int(rng.choice(m, p=ps))
            else:
                act = int(np.argmax(pdc_logits if driver == 0 else dz_vals))
            e.step_index(act)

        if e.over:
            for st in ep_seats:
                wp_list.append(e.win_target(st))
                ev_list.append(e.payoff(st))
                seat_list.append(st)
        else:
            del s_list[ep_start:], h_list[ep_start:], hv_list[ep_start:]
            del a_list[ep_start:], av_list[ep_start:], r_list[ep_start:], p_list[ep_start:]

        if (gi + 1) % 250 == 0 or (gi + 1) == num_games:
            dt = time.time() - t0
            print(f"  [Rollout] {gi+1}/{num_games} games -> {len(s_list):,} states ({dt:.1f}s, {(gi+1)/dt:.1f} g/s)", flush=True)

    return {
        "s": np.stack(s_list),
        "h": np.stack(h_list),
        "hv": np.stack(hv_list),
        "a": np.stack(a_list),
        "av": np.stack(av_list),
        "r": np.stack(r_list),
        "p": np.stack(p_list),
        "wp": np.asarray(wp_list, dtype=np.float32),
        "ev": np.asarray(ev_list, dtype=np.float32),
        "seat": np.asarray(seat_list, dtype=np.int8),
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(1e-12, float(e.sum()))


@torch.no_grad()
def _eval_vs_teacher(
    model: DouLoopNet,
    teachers: DualTeacherBundle,
    opp_kind: str,
    deals: int,
    max_hist: int,
    loops: int,
    device: str,
    seed0: int = 90000,
) -> dict[str, float]:
    model.eval()
    l_wins = p_wins = 0
    l_adp = p_adp = 0.0

    def student_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(max_hist, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=1) > 0
        s_t = torch.from_numpy(np.asarray(s_v, dtype=np.float32)).unsqueeze(0).to(device)
        h_t = torch.from_numpy(h_arr).unsqueeze(0).to(device)
        hv_t = torch.from_numpy(h_ok).unsqueeze(0).to(device)
        a_t = torch.from_numpy(np.asarray(a_v, dtype=np.float32).reshape(1, m, _core.DL_ACT_DIM)).to(device)
        av_t = torch.ones((1, m), dtype=torch.bool, device=device)
        r_t = torch.from_numpy(np.asarray(r_v, dtype=np.float32)).unsqueeze(0).to(device)
        logits, _, _ = model(s_t, h_t, a_t, r_t, hv_t, av_t, num_loops=loops)
        return int(logits[0].argmax().item())

    def opp_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        if opp_kind == "pdc":
            xi, sq, _, af = e.encode_pdc()
            sc = teachers.pdc[e.turn].score_single(
                torch.tensor(xi, dtype=torch.float32),
                torch.tensor(sq, dtype=torch.float32).view(10, 540),
                torch.tensor(af, dtype=torch.float32).view(m, 186),
            )
            return int(sc.argmax().item())
        z, xb, xd = e.encode_douzero()
        sc = teachers.dz[e.turn].score_single(
            torch.tensor(z, dtype=torch.float32).view(5, 162),
            torch.tensor(xb, dtype=torch.float32).view(m, xd),
        )
        return int(sc.argmax().item())

    for d in range(deals):
        seed = seed0 + d
        # Student as Landlord
        e = _core.GameEngine(seed=seed, seat_rot=0)
        while not e.over:
            e.step_index(student_act(e) if e.turn == 0 else opp_act(e))
        l_wins += int(e.winner == 0)
        l_adp += e.payoff(0)
        # Student as Peasants
        e = _core.GameEngine(seed=seed, seat_rot=0)
        while not e.over:
            e.step_index(opp_act(e) if e.turn == 0 else student_act(e))
        p_wins += int(e.winner == 1)
        p_adp += e.payoff(1)

    wp_l = l_wins / deals
    wp_p = p_wins / deals
    adp_l = l_adp / deals
    adp_p = p_adp / deals
    return {
        "wp_l": wp_l,
        "wp_p": wp_p,
        "wp": 0.5 * (wp_l + wp_p),
        "adp_l": adp_l,
        "adp_p": adp_p,
        "adp": 0.5 * (adp_l + adp_p),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=1500)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-actions", type=int, default=128)
    p.add_argument("--eval-deals", type=int, default=100)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/m1_dual_distill/latest.pt")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DouLoop M1] device={device} | games={args.games} epochs={args.epochs} d={args.d_model} H={args.num_heads} K={args.loops}", flush=True)

    teachers = DualTeacherBundle()
    data = _rollout_and_label(
        teachers,
        num_games=args.games,
        max_hist=args.max_hist,
        max_actions=args.max_actions,
        seed0=args.seed,
        t_pdc=1.0,
        t_dz=0.35,
        w_pdc_l=0.35,  # DouZero is stronger as Landlord
        w_pdc_p=0.65,  # PerfectDouCPP is stronger as Peasant
    )
    n = data["s"].shape[0]
    print(f"[Dataset] {n:,} states | landlord={(data['seat']==0).sum():,} peasant={(data['seat']!=0).sum():,}", flush=True)

    cfg = DouLoopConfig(
        max_hist=args.max_hist,
        d_model=args.d_model,
        num_heads=args.num_heads,
        default_loops=args.loops,
    )
    model = DouLoopNet(cfg).to(device)
    total_p, head_p = count_params(model)
    print(f"[Model] Params={total_p:,} (heads={head_p:,}, {100.0*head_p/total_p:.2f}% | trunk={100.0*(total_p-head_p)/total_p:.2f}%)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * math.ceil(n / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    # Keep numpy arrays on CPU, slice batches to GPU cleanly (fast & low memory)
    rng = np.random.default_rng(args.seed + 1)
    idx_all = np.arange(n)

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(idx_all)
        t0 = time.time()
        pol_sum = wp_sum = ev_sum = top1_sum = 0.0
        steps = 0
        for st in range(0, n, args.batch_size):
            bi = idx_all[st : st + args.batch_size]
            s_t = torch.from_numpy(data["s"][bi]).to(device)
            h_t = torch.from_numpy(data["h"][bi]).to(device)
            hv_t = torch.from_numpy(data["hv"][bi]).to(device)
            a_t = torch.from_numpy(data["a"][bi]).to(device)
            av_t = torch.from_numpy(data["av"][bi]).to(device)
            r_t = torch.from_numpy(data["r"][bi]).to(device)
            p_t = torch.from_numpy(data["p"][bi]).to(device)
            wp_t = torch.from_numpy(data["wp"][bi]).to(device)
            ev_t = symlog(torch.from_numpy(data["ev"][bi]).to(device))

            logits, wp_logit, ev_pred = model(s_t, h_t, a_t, r_t, hv_t, av_t, num_loops=args.loops)
            log_p = F.log_softmax(logits, dim=-1)
            # Soft cross-entropy against valid actions only
            pol_loss = -(p_t * torch.where(av_t, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()
            wp_loss = F.binary_cross_entropy_with_logits(wp_logit, wp_t)
            ev_loss = F.mse_loss(ev_pred, ev_t)
            loss = pol_loss + 0.35 * wp_loss + 0.25 * ev_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            pol_sum += float(pol_loss.item())
            wp_sum += float(wp_loss.item())
            ev_sum += float(ev_loss.item())
            top1_sum += float((logits.argmax(dim=-1) == p_t.argmax(dim=-1)).float().mean().item())
            steps += 1

        print(
            f"  [Ep {ep:02d}/{args.epochs}] pol={pol_sum/steps:.4f} wp={wp_sum/steps:.4f} "
            f"ev={ev_sum/steps:.4f} top1={100*top1_sum/steps:.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "games": args.games, "states": n}, out_path)
    print(f"[Saved] {out_path}", flush=True)

    # Evaluate on duplicate deals against BOTH orthogonal teachers!
    for opp, label in (("pdc", "PerfectDouCPP u600k"), ("dz", "DouZero-ADP")):
        t0 = time.time()
        res = _eval_vs_teacher(model, teachers, opp, args.eval_deals, args.max_hist, args.loops, device)
        print(
            f"  [Eval {args.eval_deals*2}g vs {label} ({time.time()-t0:.1f}s)] "
            f"L: WP={100*res['wp_l']:.1f}% ADP={res['adp_l']:+.3f} | "
            f"P: WP={100*res['wp_p']:.1f}% ADP={res['adp_p']:+.3f} | "
            f"All: WP={100*res['wp']:.1f}% ADP={res['adp']:+.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
