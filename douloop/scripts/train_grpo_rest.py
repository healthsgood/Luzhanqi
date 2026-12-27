"""Critic-free Paired Forked Monte Carlo (KL-regularized GRPO / ReST / ExIt) for DouLoop v2.

Why this breaks the dual-teacher imitation ceiling without M2's Critic collapse:
  1. Zero Critic network & zero extrapolation bias.
  2. Zero-cheating determinization (`GameEngine.determinize_others`) preserves acting hand,
     history, card counts, and public bottom-card constraints.
  3. Common Random Numbers (CRN): every top-K candidate action is rolled out to completion
     on the EXACT same W determinized worlds (eliminating card-luck variance).
  4. Exact closed-form KL-regularized policy improvement on the K candidates:
       p_target[cand] = mass_cand * softmax(log p_ref[cand] + beta * A_group)
       p_target[other] = p_ref[other]
     so unrolled moves keep their reference probability mass (zero collapse / drift).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch

from douloop import _core
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig, DouLoopNet, load_mlx_npz_into_torch
from douloop.teachers import DualTeacherBundle


def _make_cfg(d_model: int, loop_blocks: int, loops: int, max_hist: int = 64) -> DouLoopConfig:
    return DouLoopConfig(
        static_dim=_core.DL_STATIC_FEATS,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=max_hist,
        d_model=d_model,
        num_heads=4,
        num_loop_blocks=loop_blocks,
        default_loops=loops,
        role_in_adaln=True,
        cond_dim=16,
        semantic_tokens=True,
        act_loops=2,
    )


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(1e-12, float(e.sum()))


def _forward_torch_single(net: DouLoopNet, e: _core.GameEngine, max_hist: int, loops: int):
    m = e.num_legal()
    s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
    h_arr = np.asarray(h_v, dtype=np.float32).reshape(max_hist, _core.DL_HIST_DIM)
    h_ok = np.abs(h_arr).sum(axis=1) > 0
    # Trim leading padded history for faster CPU rollout (exact mathematical identity).
    if h_ok.any():
        first_valid = int(np.argmax(h_ok))
        h_sl = h_arr[first_valid:]
        hv_sl = h_ok[first_valid:]
    else:
        h_sl = h_arr[-1:]
        hv_sl = h_ok[-1:]
    a_arr = np.asarray(a_v, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)
    logits, _, _ = net(
        torch.from_numpy(np.asarray(s_v, dtype=np.float32))[None, :],
        torch.from_numpy(h_sl)[None, :, :],
        torch.from_numpy(a_arr)[None, :, :],
        torch.from_numpy(np.asarray(r_v, dtype=np.float32))[None, :],
        torch.from_numpy(hv_sl)[None, :],
        torch.ones((1, m), dtype=torch.bool),
        num_loops=loops,
    )
    return logits[0].numpy(), np.asarray(s_v, dtype=np.float32), h_arr, h_ok, a_arr, np.asarray(r_v, dtype=np.float32)


def _rollout_to_end(net: DouLoopNet, e: _core.GameEngine, max_hist: int, loops: int) -> tuple[float, float, int]:
    """Plays determinized engine greedily to termination; returns (win, payoff, steps)."""
    seat_org = e.turn
    steps = 0
    while not e.over and steps < 200:
        m = e.num_legal()
        if m == 1:
            e.step_index(0)
        else:
            lg, *_ = _forward_torch_single(net, e, max_hist, loops)
            e.step_index(int(np.argmax(lg)))
        steps += 1
    if not e.over:
        return 0.5, 0.0, steps
    return float(e.win_target(seat_org)), float(np.clip(e.payoff(seat_org), -8.0, 8.0)), steps


def _collect_worker(args: tuple) -> dict[str, np.ndarray]:
    (
        wid, n_states, seed_base, model_npz, d_model, loop_blocks, loops,
        max_hist, max_actions, top_k, worlds, beta, adp_w, min_spread, states_per_game,
    ) = args
    torch.set_num_threads(1)
    cfg = _make_cfg(d_model, loop_blocks, loops, max_hist)
    net = DouLoopNet(cfg)
    load_mlx_npz_into_torch(net, model_npz)
    net.eval()

    rng = np.random.default_rng(seed_base + wid * 9973)

    s_out, h_out, hv_out, a_out, av_out, r_out, pt_out, pr_out = [], [], [], [], [], [], [], []
    wp_out, ev_out, seat_out = [], [], []
    spreads = []
    rollouts_done = 0
    games_played = 0
    top1_changed = 0
    kept_states = 0
    skipped_spread = 0

    with torch.no_grad():
        while kept_states < n_states:
            g_seed = int(rng.integers(1, 2_000_000_000))
            e = _core.GameEngine(seed=g_seed, seat_rot=games_played % 3)
            games_played += 1

            # Collect candidate uncertain states encountered during this game.
            cand_snaps = []
            while not e.over:
                m = e.num_legal()
                if m == 1:
                    e.step_index(0)
                    continue
                lg, s_v, h_arr, h_ok, a_arr, r_v = _forward_torch_single(net, e, max_hist, loops)
                probs = _softmax_np(lg)
                top2 = np.sort(probs)[-2:]
                p1, p2 = float(top2[-1]), float(top2[-2])
                # Focus on genuinely ambiguous decisions (ignore forced/trivial moves)
                if m >= 2 and (p1 < 0.88 or (p1 - p2) < 0.55) and m <= max_actions:
                    cand_snaps.append((e.clone_engine(), lg, probs, s_v, h_arr, h_ok, a_arr, r_v, e.turn))
                # Mild opening exploration so we cover diverse branches
                if e.seq_len < 6:
                    ps = np.power(np.maximum(probs, 1e-8), 1.3)
                    ps /= ps.sum()
                    act = int(rng.choice(m, p=ps))
                else:
                    act = int(np.argmax(lg))
                e.step_index(act)

            if not cand_snaps or not e.over:
                continue
            # Subsample up to `states_per_game` uncertain states from this game
            pick_n = min(states_per_game, len(cand_snaps), n_states - kept_states)
            pick_idx = rng.choice(len(cand_snaps), size=pick_n, replace=False)

            for idx in pick_idx:
                snap, lg, p_ref, s_v, h_arr, h_ok, a_arr, r_v, seat = cand_snaps[int(idx)]
                m = len(lg)
                k = min(top_k, m)
                cand_ids = np.argsort(-p_ref)[:k]

                # Common Random Numbers: fork the EXACT same W determinized worlds across all k actions!
                wins = np.zeros(k, dtype=np.float32)
                adps = np.zeros(k, dtype=np.float32)
                for w in range(worlds):
                    w_seed = int(rng.integers(1, 2_000_000_000))
                    det_base = snap.determinize_others(w_seed)
                    for j, aid in enumerate(cand_ids):
                        br = det_base.clone_engine()
                        br.step_index(int(aid))
                        if br.over:
                            wins[j] += float(br.win_target(seat))
                            adps[j] += float(np.clip(br.payoff(seat), -8.0, 8.0))
                        else:
                            # Play remaining game greedily from `seat`'s perspective
                            steps = 0
                            while not br.over and steps < 200:
                                bm = br.num_legal()
                                if bm == 1:
                                    br.step_index(0)
                                else:
                                    blg, *_ = _forward_torch_single(net, br, max_hist, loops)
                                    br.step_index(int(np.argmax(blg)))
                                steps += 1
                            if br.over:
                                wins[j] += float(br.win_target(seat))
                                adps[j] += float(np.clip(br.payoff(seat), -8.0, 8.0))
                            else:
                                wins[j] += 0.5
                        rollouts_done += 1

                wins /= worlds
                adps /= worlds
                # Balanced score: win rate + scaled ADP payoff (prevents bomb-farming or stalling)
                score = (1.0 - adp_w) * wins + adp_w * (adps / 2.0)
                spread = float(score.max() - score.min())
                if spread < min_spread:
                    skipped_spread += 1
                    continue

                # Group-relative advantage (zero Critic!)
                adv = score - float(score.mean())
                # Exact closed-form KL-regularized policy improvement on candidate subset
                cand_logits = lg[cand_ids] + beta * adv
                p_cand_new = _softmax_np(cand_logits)
                cand_mass = float(p_ref[cand_ids].sum())

                p_target = p_ref.copy()
                p_target[cand_ids] = cand_mass * p_cand_new
                p_target /= max(1e-12, float(p_target.sum()))

                if int(np.argmax(p_target)) != int(np.argmax(p_ref)):
                    top1_changed += 1
                spreads.append(spread)

                a_pad = np.zeros((max_actions, _core.DL_ACT_DIM), dtype=np.float32)
                av_pad = np.zeros(max_actions, dtype=bool)
                pt_pad = np.zeros(max_actions, dtype=np.float32)
                pr_pad = np.zeros(max_actions, dtype=np.float32)
                a_pad[:m] = a_arr
                av_pad[:m] = True
                pt_pad[:m] = p_target
                pr_pad[:m] = p_ref

                s_out.append(s_v)
                h_out.append(h_arr)
                hv_out.append(h_ok)
                a_out.append(a_pad)
                av_out.append(av_pad)
                r_out.append(r_v)
                pt_out.append(pt_pad)
                pr_out.append(pr_pad)
                wp_out.append(float(np.sum(p_cand_new * wins)))
                ev_out.append(float(np.sum(p_cand_new * adps)))
                seat_out.append(seat)
                kept_states += 1

    return {
        "s": np.stack(s_out, axis=0),
        "h": np.stack(h_out, axis=0),
        "hv": np.stack(hv_out, axis=0),
        "a": np.stack(a_out, axis=0),
        "av": np.stack(av_out, axis=0),
        "r": np.stack(r_out, axis=0),
        "pt": np.stack(pt_out, axis=0),
        "pr": np.stack(pr_out, axis=0),
        "wp": np.asarray(wp_out, dtype=np.float32),
        "ev": np.asarray(ev_out, dtype=np.float32),
        "seat": np.asarray(seat_out, dtype=np.int8),
        "stats": np.asarray([kept_states, skipped_spread, top1_changed, rollouts_done, games_played, float(np.sum(spreads))], dtype=np.float64),
    }


def _eval_vs_teachers(model: MlxDouLoopNet, teachers: DualTeacherBundle, deals: int, max_hist: int, loops: int, seed0: int = 90000) -> tuple[float, float]:
    def student_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(1, max_hist, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=2) > 0
        a_arr = np.asarray(a_v, dtype=np.float32).reshape(1, m, _core.DL_ACT_DIM)
        a_ok = np.ones((1, m), dtype=bool)
        logits, _, _ = model(
            mx.array(np.asarray(s_v, dtype=np.float32)[None, :]),
            mx.array(h_arr),
            mx.array(a_arr),
            mx.array(np.asarray(r_v, dtype=np.float32)[None, :]),
            mx.array(h_ok),
            mx.array(a_ok),
            num_loops=loops,
        )
        return int(mx.argmax(logits[0]).item())

    def opp_act(opp_kind: str, e: _core.GameEngine) -> int:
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

    wps, adps = [], []
    for opp, label in (("pdc", "PDC u600k"), ("dz", "DouZero-ADP")):
        lw = pw = 0
        la = pa = 0.0
        for d in range(deals):
            seed = seed0 + d
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(student_act(e) if e.turn == 0 else opp_act(opp, e))
            lw += int(e.winner == 0)
            la += e.payoff(0)
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(opp_act(opp, e) if e.turn == 0 else student_act(e))
            pw += int(e.winner == 1)
            pa += e.payoff(1)
        wpl, wpp = lw / deals, pw / deals
        al, ap = la / deals, pa / deals
        wp, adp = 0.5 * (wpl + wpp), 0.5 * (al + ap)
        wps.append(wp)
        adps.append(adp)
        print(
            f"    [Eval {deals*2}g vs {label}] L: {100*wpl:.1f}% ({al:+.3f}) | "
            f"P: {100*wpp:.1f}% ({ap:+.3f}) | All: {100*wp:.1f}% ({adp:+.3f})",
            flush=True,
        )
    avg_wp, avg_adp = float(np.mean(wps)), float(np.mean(adps))
    print(f"    --> AVG WP={100*avg_wp:.2f}% | AVG ADP={avg_adp:+.3f}", flush=True)
    return avg_wp, avg_adp


def _train_on_round(
    model: MlxDouLoopNet,
    data: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> None:
    n = data["s"].shape[0]
    s_all = mx.array(data["s"])
    h_all = mx.array(data["h"])
    hv_all = mx.array(data["hv"])
    a_all = mx.array(data["a"])
    av_all = mx.array(data["av"])
    r_all = mx.array(data["r"])
    pt_all = mx.array(data["pt"])
    pr_all = mx.array(data["pr"])
    wp_all = mx.array(data["wp"])
    ev_all = symlog_mx(mx.array(data["ev"]))

    total_steps = args.train_epochs * max(1, (n + args.batch_size - 1) // args.batch_size)
    lr_sched = optim.cosine_decay(args.lr, max(1, total_steps), end=args.lr * 0.15)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    def loss_fn(m: MlxDouLoopNet, s, h, hv, a, av, r, pt, pr, wp, ev):
        logits, wp_logit, ev_pred = m(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=args.loops,
        )
        lf = logits.astype(mx.float32)
        lp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        # KL(p_target || pi_theta) + anchor KL(p_ref || pi_theta)
        l_new = -mx.sum(mx.where(av, pt * lp, 0.0), axis=-1).mean()
        l_ref = -mx.sum(mx.where(av, pr * lp, 0.0), axis=-1).mean()
        pol_loss = l_new + args.anchor_kl * l_ref
        # Monitor exact KL(pi_theta || p_ref) drift
        pi = mx.exp(lp)
        log_pr = mx.log(mx.maximum(pr, 1e-8))
        kl_drift = mx.sum(mx.where(av, pi * (lp - log_pr), 0.0), axis=-1).mean()
        wpf = wp_logit.astype(mx.float32)
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wp + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        ev_loss = mx.mean((ev_pred.astype(mx.float32) - ev) ** 2)
        return pol_loss + 0.15 * wp_loss + 0.10 * ev_loss, (l_new, kl_drift, wp_loss, ev_loss)

    rng = np.random.default_rng(args.seed + 100)
    t0 = time.time()
    for ep in range(1, args.train_epochs + 1):
        perm = rng.permutation(n)
        ls = ks = ws = es = 0.0
        steps = 0
        for st in range(0, n, args.batch_size):
            bi_np = perm[st : st + args.batch_size]
            if len(bi_np) < 32:
                continue
            bi = mx.array(bi_np)
            (loss, aux), grads = nn.value_and_grad(model, loss_fn)(
                model, s_all[bi], h_all[bi], hv_all[bi], a_all[bi], av_all[bi],
                r_all[bi], pt_all[bi], pr_all[bi], wp_all[bi], ev_all[bi],
            )
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.state, opt.state, aux)
            ls += float(aux[0].item())
            ks += float(aux[1].item())
            ws += float(aux[2].item())
            es += float(aux[3].item())
            steps += 1
        if ep in (1, args.train_epochs):
            print(
                f"    [Train ep {ep}/{args.train_epochs}] ce_new={ls/steps:.4f} "
                f"kl_drift={ks/steps:.4f} wp={ws/steps:.4f} ev={es/steps:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-npz", required=True)
    p.add_argument("--out-dir", default="runs/m2_5_grpo_rest")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--loop-blocks", type=int, default=4)
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-actions", type=int, default=96)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--states-per-round", type=int, default=2400)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--worlds", type=int, default=6)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--adp-w", type=float, default=0.5)
    p.add_argument("--min-spread", type=float, default=0.05)
    p.add_argument("--states-per-game", type=int, default=2)
    p.add_argument("--train-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--anchor-kl", type=float, default=0.25)
    p.add_argument("--eval-deals", type=int, default=1000)
    p.add_argument("--seed", type=int, default=202651)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _make_cfg(args.d_model, args.loop_blocks, args.loops, args.max_hist)
    model = MlxDouLoopNet(cfg, use_fused_msl=True)
    model.load_weights(args.init_npz)
    cur_npz = str(out_dir / "round_00.npz")
    model.save_weights(cur_npz)

    teachers = DualTeacherBundle() if args.eval_deals > 0 else None
    print(
        f"[GRPO/ReST] init={args.init_npz} | d={args.d_model} 1+{args.loop_blocks}x{args.loops}+1 | "
        f"rounds={args.rounds} states/rd={args.states_per_round} K={args.top_k} W={args.worlds} "
        f"beta={args.beta} adp_w={args.adp_w} lr={args.lr} anchor_kl={args.anchor_kl}",
        flush=True,
    )

    best_score = -1e9
    best_npz = cur_npz
    for rd in range(1, args.rounds + 1):
        print(f"\n=== [Round {rd}/{args.rounds}] Paired Forked MC Rollout ===", flush=True)
        t0 = time.time()
        n_workers = max(1, min(args.workers, args.states_per_round))
        per = args.states_per_round // n_workers
        rem = args.states_per_round % n_workers
        chunks = []
        for wid in range(n_workers):
            ns = per + (1 if wid < rem else 0)
            if ns <= 0:
                continue
            chunks.append((
                wid, ns, args.seed + rd * 100_000, cur_npz, args.d_model, args.loop_blocks, args.loops,
                args.max_hist, args.max_actions, args.top_k, args.worlds, args.beta, args.adp_w,
                args.min_spread, args.states_per_game,
            ))
        if n_workers == 1:
            parts = [_collect_worker(chunks[0])]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_collect_worker, chunks))

        keys = ("s", "h", "hv", "a", "av", "r", "pt", "pr", "wp", "ev", "seat")
        merged = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in keys}
        st = sum(pt["stats"] for pt in parts)
        kept, skipped, changed, rolls, games, spread_sum = st
        dt = time.time() - t0
        seat_c = np.bincount(merged["seat"].astype(int), minlength=3).tolist()
        print(
            f"  [Collect] {int(kept)} states (skipped={int(skipped)}, games={int(games)}, rolls={int(rolls):,}) "
            f"in {dt:.1f}s ({rolls/dt:.0f} roll/s) | top1_changed={100*changed/max(1,kept):.1f}% | "
            f"mean_spread={spread_sum/max(1,kept):.3f} | seat={seat_c}",
            flush=True,
        )

        _train_on_round(model, merged, args)
        cur_npz = str(out_dir / f"round_{rd:02d}.npz")
        model.save_weights(cur_npz)

        if teachers is not None:
            avg_wp, avg_adp = _eval_vs_teachers(model, teachers, args.eval_deals, args.max_hist, args.loops)
            sc = avg_wp + 0.1 * avg_adp
            if sc > best_score:
                best_score = sc
                best_npz = cur_npz
                model.save_weights(str(out_dir / "best_mlx.npz"))
        mx.clear_cache()

    print(f"\n[GRPO/ReST] Done. Best checkpoint: {best_npz}", flush=True)


if __name__ == "__main__":
    main()
