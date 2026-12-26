"""M1.1 Multi-Core Cached Dual-Teacher Distillation & Model-Size Sweep for DouLoop.

Improvements over M1:
  1. Richer zero-cheating Rust features (static=182, act=32 incl. own Oracle min_steps & break flags)
  2. Action-to-action self-attention inside CrossActionBlock (true horizontal comparison)
  3. Multi-process CPU rollout (8 workers) + cached `.npz` dataset on disk (reusable for ablations)
  4. Entropy-calibrated dual-teacher blend + multi-size sweep (`d=48 ~240K`, `d=64 ~400K`, `d=96 ~880K`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from douloop import _core
from douloop.model import DouLoopConfig, DouLoopNet, count_params, symlog
from douloop.teachers import DualTeacherBundle


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(1e-12, float(e.sum()))


def _rollout_chunk(args: tuple) -> dict[str, np.ndarray]:
    worker_id, start_game, num_games, max_hist, max_actions, seed0, t_pdc, t_dz, w_pdc_l, w_pdc_p = args
    torch.set_num_threads(1)
    teachers = DualTeacherBundle()
    rng = np.random.default_rng(seed0 + start_game * 13 + worker_id)

    s_list, h_list, hv_list, a_list, av_list, r_list, p_list = [], [], [], [], [], [], []
    wp_list, ev_list, seat_list = [], [], []
    ent_pdc_sum = ent_dz_sum = ent_cnt = 0

    for offset in range(num_games):
        gi = start_game + offset
        e = _core.GameEngine(seed=seed0 + gi, seat_rot=gi % 3)
        driver = 0 if (gi % 2 == 0) else 1
        ep_start = len(s_list)
        ep_seats: list[int] = []

        while not e.over:
            m = e.num_legal()
            if m <= 0:
                break
            seat = e.turn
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

            if m > 1:
                ent_pdc_sum += float(-(p_pdc * np.log(np.maximum(p_pdc, 1e-12))).sum())
                ent_dz_sum += float(-(p_dz * np.log(np.maximum(p_dz, 1e-12))).sum())
                ent_cnt += 1

                s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
                h_arr = np.asarray(h_v, dtype=np.float32).reshape(max_hist, _core.DL_HIST_DIM)
                h_ok = np.abs(h_arr).sum(axis=1) > 0
                a_arr = np.asarray(a_v, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)

                if m > max_actions:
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

            if e.seq_len < 6 and m > 1:
                ps = p_pdc if driver == 0 else p_dz
                ps = np.power(np.maximum(ps, 1e-8), 1.4)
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

    return {
        "s": np.stack(s_list).astype(np.float16),
        "h": np.stack(h_list).astype(np.float16),
        "hv": np.stack(hv_list),
        "a": np.stack(a_list).astype(np.float16),
        "av": np.stack(av_list),
        "r": np.stack(r_list).astype(np.float16),
        "p": np.stack(p_list).astype(np.float16),
        "wp": np.asarray(wp_list, dtype=np.float32),
        "ev": np.asarray(ev_list, dtype=np.float32),
        "seat": np.asarray(seat_list, dtype=np.int8),
        "ent_stats": np.asarray([ent_pdc_sum, ent_dz_sum, float(ent_cnt)], dtype=np.float64),
    }


def _collect_or_load_dataset(cache_path: Path, args: argparse.Namespace) -> dict[str, np.ndarray]:
    if cache_path.exists() and not args.recollect:
        t0 = time.time()
        z = np.load(cache_path)
        data = {k: z[k] for k in z.files}
        print(f"[Cache] Loaded {cache_path}: {data['s'].shape[0]:,} states in {time.time()-t0:.1f}s", flush=True)
        return data

    t0 = time.time()
    n_w = max(1, args.workers)
    per = args.games // n_w
    rem = args.games % n_w
    tasks = []
    cur = 0
    for wi in range(n_w):
        cnt = per + (1 if wi < rem else 0)
        if cnt <= 0:
            continue
        tasks.append((wi, cur, cnt, args.max_hist, args.max_actions, args.seed, args.t_pdc, args.t_dz, 0.35, 0.65))
        cur += cnt

    print(f"[Rollout] Collecting {args.games} games across {len(tasks)} workers (T_pdc={args.t_pdc}, T_dz={args.t_dz})...", flush=True)
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        parts = list(ex.map(_rollout_chunk, tasks))

    data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in ("s", "h", "hv", "a", "av", "r", "p", "wp", "ev", "seat")}
    ent = np.sum([p["ent_stats"] for p in parts], axis=0)
    print(
        f"[Rollout Done] {data['s'].shape[0]:,} states in {time.time()-t0:.1f}s ({args.games/(time.time()-t0):.1f} g/s) | "
        f"Mean Entropy: PDC={ent[0]/max(1,ent[2]):.3f} DZ={ent[1]/max(1,ent[2]):.3f}",
        flush=True,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    print(f"[Cache] Saved {cache_path} ({cache_path.stat().st_size/1024/1024:.1f} MB)", flush=True)
    return data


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
        e = _core.GameEngine(seed=seed, seat_rot=0)
        while not e.over:
            e.step_index(student_act(e) if e.turn == 0 else opp_act(e))
        l_wins += int(e.winner == 0)
        l_adp += e.payoff(0)

        e = _core.GameEngine(seed=seed, seat_rot=0)
        while not e.over:
            e.step_index(opp_act(e) if e.turn == 0 else student_act(e))
        p_wins += int(e.winner == 1)
        p_adp += e.payoff(1)

    wp_l = l_wins / deals
    wp_p = p_wins / deals
    adp_l = l_adp / deals
    adp_p = p_adp / deals
    return {"wp_l": wp_l, "wp_p": wp_p, "wp": 0.5 * (wp_l + wp_p), "adp_l": adp_l, "adp_p": adp_p, "adp": 0.5 * (adp_l + adp_p)}


def _train_and_eval_one(
    tag: str,
    d_model: int,
    num_heads: int,
    loops: int,
    data: dict[str, np.ndarray],
    teachers: DualTeacherBundle,
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
) -> None:
    cfg = DouLoopConfig(
        static_dim=_core.DL_STATIC_FEATS,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=args.max_hist,
        d_model=d_model,
        num_heads=num_heads,
        default_loops=loops,
    )
    model = DouLoopNet(cfg).to(device)
    total_p, head_p = count_params(model)
    print(f"\n=== [{tag}] d={d_model} H={num_heads} K={loops} | Params={total_p:,} (INT8≈{total_p/1024:.0f} KB, trunk={100*(total_p-head_p)/total_p:.2f}%) ===", flush=True)

    n = data["s"].shape[0]
    lr = args.lr * (64.0 / d_model) ** 0.25
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + d_model)
    perm = rng.permutation(n)
    n_val = max(512, int(0.05 * n))
    val_idx = torch.from_numpy(perm[:n_val]).to(device)
    tr_idx_base = torch.from_numpy(perm[n_val:]).to(device)
    n_tr = tr_idx_base.numel()
    total_steps = args.epochs * math.ceil(n_tr / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    # Keep full dataset resident on Apple Silicon unified memory (1.4 GB FP16 -> zero PCIe/CPU copy!)
    s_all = torch.from_numpy(data["s"]).to(device)
    h_all = torch.from_numpy(data["h"]).to(device)
    hv_all = torch.from_numpy(data["hv"]).to(device)
    a_all = torch.from_numpy(data["a"]).to(device)
    av_all = torch.from_numpy(data["av"]).to(device)
    r_all = torch.from_numpy(data["r"]).to(device)
    p_all = torch.from_numpy(data["p"]).to(device)
    wp_all = torch.from_numpy(data["wp"]).to(device)
    ev_all = symlog(torch.from_numpy(data["ev"]).to(device))

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = tr_idx_base[torch.randperm(n_tr, device=device)]
        pol_s = wp_s = ev_s = 0.0
        steps = 0
        for st in range(0, n_tr, args.batch_size):
            bi = order[st : st + args.batch_size]
            s_t = s_all[bi].float()
            h_t = h_all[bi].float()
            hv_t = hv_all[bi]
            a_t = a_all[bi].float()
            av_t = av_all[bi]
            r_t = r_all[bi].float()
            p_t = p_all[bi].float()
            wp_t = wp_all[bi]
            ev_t = ev_all[bi]

            logits, wp_logit, ev_pred = model(s_t, h_t, a_t, r_t, hv_t, av_t, num_loops=loops)
            log_p = F.log_softmax(logits, dim=-1)
            pol_loss = -(p_t * torch.where(av_t, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()
            wp_loss = F.binary_cross_entropy_with_logits(wp_logit, wp_t)
            ev_loss = F.mse_loss(ev_pred, ev_t)
            loss = pol_loss + 0.30 * wp_loss + 0.20 * ev_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            pol_s += float(pol_loss.item())
            wp_s += float(wp_loss.item())
            ev_s += float(ev_loss.item())
            steps += 1

        if ep in (1, args.epochs // 2, args.epochs):
            model.eval()
            vp = vt = 0.0
            vs = 0
            with torch.no_grad():
                for st in range(0, val_idx.numel(), args.batch_size):
                    bi = val_idx[st : st + args.batch_size]
                    logits, _, _ = model(
                        s_all[bi].float(), h_all[bi].float(), a_all[bi].float(),
                        r_all[bi].float(), hv_all[bi], av_all[bi], num_loops=loops
                    )
                    lp = F.log_softmax(logits, dim=-1)
                    pt = p_all[bi].float()
                    vp += float(-(pt * torch.where(av_all[bi], lp, torch.zeros_like(lp))).sum(dim=-1).mean().item())
                    vt += float((logits.argmax(dim=-1) == pt.argmax(dim=-1)).float().mean().item())
                    vs += 1
            print(
                f"  [Ep {ep:02d}/{args.epochs}] tr_pol={pol_s/steps:.4f} val_pol={vp/vs:.4f} "
                f"val_top1={100*vt/vs:.1f}% wp={wp_s/steps:.4f} ev={ev_s/steps:.4f} ({time.time()-t_start:.1f}s)",
                flush=True,
            )

    ckpt_path = out_dir / f"{tag}.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "params": total_p}, ckpt_path)

    for opp, label in (("pdc", "PDC u600k"), ("dz", "DouZero-ADP")):
        res = _eval_vs_teacher(model, teachers, opp, args.eval_deals, args.max_hist, loops, device)
        print(
            f"  [Eval {args.eval_deals*2}g vs {label}] "
            f"L: {100*res['wp_l']:.1f}% ({res['adp_l']:+.3f}) | "
            f"P: {100*res['wp_p']:.1f}% ({res['adp_p']:+.3f}) | "
            f"All: {100*res['wp']:.1f}% ({res['adp']:+.3f})",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=6000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-actions", type=int, default=96)
    p.add_argument("--t-pdc", type=float, default=1.0)
    p.add_argument("--t-dz", type=float, default=0.30)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-deals", type=int, default=120)
    p.add_argument("--seed", type=int, default=20261)
    p.add_argument("--recollect", action="store_true")
    p.add_argument("--cache", default="runs/m1_1_data/dual_6k.npz")
    p.add_argument("--out-dir", default="runs/m1_1_sweep")
    p.add_argument("--sizes", default="48,64,96", help="Comma-separated d_model sizes to compare")
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _collect_or_load_dataset(Path(args.cache), args)
    if args.collect_only:
        return
    teachers = DualTeacherBundle()

    for ds in args.sizes.split(","):
        d = int(ds.strip())
        _train_and_eval_one(f"DL_d{d}_K3", d, 4, 3, data, teachers, args, device, out_dir)


if __name__ == "__main__":
    main()
