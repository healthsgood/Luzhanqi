"""M2.2 Trainer: Unbiased State-Value God Critic (V_god) + Sharp Teacher Mixed Pool (PDC/DZ).

Applies the two empirical findings from M2.0/M2.1 + junqi-zero Lesson #5:
  1. Uses ``MlxGodValueCritic`` V_god(s_full, h, r) instead of action-value Q_god(s, a):
     - ZERO action extrapolation / OOD overestimation bias over 100+ untaken moves
     - Much lower variance than blind V_actor(o_t) (reads all 3 hands + bombs + exact min_steps)
     - 2x faster than CrossActionBlock Critic
  2. Mixes frozen sharp teachers (PDC u600k + DouZero-ADP) into the rollout pool (like G7 in junqi-zero),
     rotating the learner symmetrically across Landlord and Peasant seats.
  3. Calls ``mx.clear_cache()`` every iter to prevent the Metal buffer cache slowdown seen in M2.1.

Strictly saves ACTOR-ONLY weights (*.npz). God Critic weights are never mixed into Actor checkpoints.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import torch

from douloop import _core
from douloop.mlx_critic import GodCriticConfig, MlxGodValueCritic
from douloop.mlx_model import MlxDouLoopNet
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


def _symlog_np(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _clear_mlx_cache() -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def _bucket_cap(h_len: int, m_len: int) -> tuple[int, int]:
    for hc, mc in ((24, 16), (32, 32), (48, 48), (64, 96), (64, 192)):
        if h_len <= hc and m_len <= mc:
            return hc, mc
    return 64, max(192, m_len)


def _teacher_act(e: _core.GameEngine, teachers: DualTeacherBundle, opp: str) -> int:
    m = e.num_legal()
    if opp == "pdc":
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


def _rollout_mixed(
    actor: MlxDouLoopNet,
    teachers: DualTeacherBundle,
    n_games: int,
    teacher_frac: float,
    max_hist: int,
    max_act: int,
    loops: int,
    seed0: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
    pdc_share: float = 0.5,
    landlord_weight: float = 1.0,
    teacher_weight: float = 1.5,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Run ``n_games`` parallel games: (1-teacher_frac) pure self-play + teacher_frac vs PDC/DZ."""
    engines = [_core.GameEngine(seed=seed0 + i, seat_rot=i % 3) for i in range(n_games)]
    # opp_type[i]: "self" | "pdc" | "dz"; learner_role[i]: 0=Landlord, 1=Peasant, -1=all seats
    n_teacher = int(round(n_games * teacher_frac))
    n_pdc = int(round(n_teacher * pdc_share))
    opp_type: list[str] = []
    learner_role: list[int] = []
    for i in range(n_games):
        if i < n_teacher:
            opp_type.append("pdc" if i < n_pdc else "dz")
            learner_role.append(i % 2)  # alternates Landlord / Peasant symmetrically
        else:
            opp_type.append("self")
            learner_role.append(-1)

    recs: list[tuple] = []
    overtake_opp = overtake_cnt = 0
    bomb_moves = total_moves = 0

    active = list(range(n_games))
    while active:
        actor_gids: list[int] = []
        for gi in active:
            e = engines[gi]
            ot = opp_type[gi]
            if ot == "self":
                actor_gids.append(gi)
            else:
                learner_is_l = learner_role[gi] == 0
                if learner_is_l == (e.turn == 0):
                    actor_gids.append(gi)
                else:
                    e.step_index(_teacher_act(e, teachers, ot))

        if actor_gids:
            m_list = [engines[gi].num_legal() for gi in actor_gids]
            h_cap, m_cap = _bucket_cap(max_hist, max(m_list))
            b = len(actor_gids)
            s_arr = np.zeros((b, _core.DL_STATIC_FEATS), dtype=np.float32)
            h_arr = np.zeros((b, h_cap, _core.DL_HIST_DIM), dtype=np.float32)
            hv_arr = np.zeros((b, h_cap), dtype=bool)
            a_arr = np.zeros((b, m_cap, _core.DL_ACT_DIM), dtype=np.float32)
            av_arr = np.zeros((b, m_cap), dtype=bool)
            r_arr = np.zeros((b, _core.DL_RULE_DIM), dtype=np.float32)
            god_arr = np.zeros((b, _core.DL_GOD_STATIC_DIM), dtype=np.float32)

            for bi, gi in enumerate(actor_gids):
                e = engines[gi]
                m = m_list[bi]
                sv, hv_flat, av_flat, rv = e.encode_douloop(h_cap)
                s_arr[bi] = sv
                hf = np.asarray(hv_flat, dtype=np.float32).reshape(h_cap, _core.DL_HIST_DIM)
                h_arr[bi] = hf
                hv_arr[bi] = np.abs(hf).sum(axis=1) > 0
                af = np.asarray(av_flat, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)
                mc = min(m, m_cap)
                a_arr[bi, :mc] = af[:mc]
                av_arr[bi, :mc] = True
                r_arr[bi] = rv
                god_arr[bi] = e.encode_god()

            logits, _, _ = actor(
                mx.array(s_arr).astype(mx.bfloat16),
                mx.array(h_arr).astype(mx.bfloat16),
                mx.array(a_arr).astype(mx.bfloat16),
                mx.array(r_arr).astype(mx.bfloat16),
                mx.array(hv_arr),
                mx.array(av_arr),
                num_loops=loops,
            )
            lf = np.asarray(logits.astype(mx.float32))
            for bi, gi in enumerate(actor_gids):
                e = engines[gi]
                m = min(m_list[bi], m_cap)
                row_l = lf[bi, :m] / max(1e-3, temperature)
                row_l -= row_l.max()
                p = np.exp(row_l)
                p /= p.sum()
                act = int(rng.choice(m, p=p))
                total_moves += 1
                if a_arr[bi, act, 20] > 0.5:
                    bomb_moves += 1
                if e.turn != 0 and np.any(a_arr[bi, :m, 31] > 0.5) and a_arr[bi, act, 23] < 0.5:
                    overtake_opp += 1
                    if a_arr[bi, act, 31] > 0.5:
                        overtake_cnt += 1

                if m <= max_act:
                    a_pad = np.zeros((max_act, _core.DL_ACT_DIM), dtype=np.float16)
                    av_pad = np.zeros((max_act,), dtype=bool)
                    a_pad[:m] = a_arr[bi, :m].astype(np.float16)
                    av_pad[:m] = True
                    h_pad = np.zeros((max_hist, _core.DL_HIST_DIM), dtype=np.float16)
                    hv_pad = np.zeros((max_hist,), dtype=bool)
                    h_pad[-h_cap:] = h_arr[bi].astype(np.float16)
                    hv_pad[-h_cap:] = hv_arr[bi]
                    recs.append((
                        s_arr[bi].astype(np.float16),
                        h_pad,
                        hv_pad,
                        a_pad,
                        av_pad,
                        r_arr[bi].astype(np.float16),
                        god_arr[bi].astype(np.float16),
                        gi,
                        int(e.turn),
                        act,
                        float(np.log(max(p[act], 1e-8))),
                        (teacher_weight if opp_type[gi] != "self" else 1.0) * (landlord_weight if e.turn == 0 else 1.0),
                    ))
                e.step_index(act)

        active = [gi for gi in active if not engines[gi].over]

    # Telemetry vs teachers inside the rollout itself (free!)
    t_res = {"pdc_w": 0, "pdc_n": 0, "dz_w": 0, "dz_n": 0}
    for i, e in enumerate(engines):
        if opp_type[i] == "self":
            continue
        seat = 0 if learner_role[i] == 0 else 1
        won = int(e.win_target(seat) > 0.5)
        t_res[f"{opp_type[i]}_w"] += won
        t_res[f"{opp_type[i]}_n"] += 1

    stats = {
        "n_pos": float(len(recs)),
        "avg_len": total_moves / max(1, n_games),
        "bomb_rate": bomb_moves / max(1, total_moves),
        "overtake_rate": overtake_cnt / max(1, overtake_opp),
        "pdc_wp": t_res["pdc_w"] / max(1, t_res["pdc_n"]) if t_res["pdc_n"] else -1.0,
        "dz_wp": t_res["dz_w"] / max(1, t_res["dz_n"]) if t_res["dz_n"] else -1.0,
    }
    return {
        "s": np.stack([r[0] for r in recs]),
        "h": np.stack([r[1] for r in recs]),
        "hv": np.stack([r[2] for r in recs]),
        "a": np.stack([r[3] for r in recs]),
        "av": np.stack([r[4] for r in recs]),
        "r": np.stack([r[5] for r in recs]),
        "god": np.stack([r[6] for r in recs]),
        "act": np.array([r[9] for r in recs], dtype=np.int32),
        "logp": np.array([r[10] for r in recs], dtype=np.float32),
        "weight": np.array([r[11] for r in recs], dtype=np.float32),
        "wp": np.array([engines[r[7]].win_target(r[8]) for r in recs], dtype=np.float32),
        "ev": np.array([engines[r[7]].payoff(r[8]) for r in recs], dtype=np.float32),
    }, stats


def _eval_vs_teachers(
    model: MlxDouLoopNet,
    teachers: DualTeacherBundle,
    deals: int,
    max_hist: int,
    loops: int,
    seed0: int = 90000,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for opp_kind, label in (("pdc", "PDC"), ("dz", "DZ")):
        l_wins = p_wins = 0
        l_adp = p_adp = 0.0
        ot_opp = ot_cnt = 0

        def student_act(e: _core.GameEngine) -> int:
            nonlocal ot_opp, ot_cnt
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
            act = int(mx.argmax(logits[0]).item())
            if e.turn != 0 and np.any(a_arr[0, :, 31] > 0.5) and a_arr[0, act, 23] < 0.5:
                ot_opp += 1
                if a_arr[0, act, 31] > 0.5:
                    ot_cnt += 1
            return act

        for d in range(deals):
            seed = seed0 + d
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(student_act(e) if e.turn == 0 else _teacher_act(e, teachers, opp_kind))
            l_wins += int(e.winner == 0)
            l_adp += e.payoff(0)

            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(_teacher_act(e, teachers, opp_kind) if e.turn == 0 else student_act(e))
            p_wins += int(e.winner == 1)
            p_adp += e.payoff(1)

        out[label] = {
            "wp_l": l_wins / deals,
            "wp_p": p_wins / deals,
            "wp": 0.5 * (l_wins + p_wins) / deals,
            "adp_l": l_adp / deals,
            "adp_p": p_adp / deals,
            "adp": 0.5 * (l_adp + p_adp) / deals,
            "overtake": ot_cnt / max(1, ot_opp),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="runs/m1_2_mlx_sweep/DL_d32_K3_mlx.npz")
    p.add_argument("--out-dir", default="runs/m2_2_vgod_mix")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-act", type=int, default=96)
    p.add_argument("--critic-type", choices=["vgod", "blind"], default="vgod", help="Single-variable ablation: full-info V_god vs blind V_actor")
    p.add_argument("--critic-warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--games-per-iter", type=int, default=192)
    p.add_argument("--teacher-frac", type=float, default=0.5, help="Fraction of rollout games vs sharp PDC/DZ")
    p.add_argument("--pdc-share", type=float, default=0.5, help="Share of teacher games against PDC vs DZ")
    p.add_argument("--landlord-weight", type=float, default=1.0, help="PG loss multiplier for Landlord turns")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr-actor", type=float, default=2.5e-5)
    p.add_argument("--lr-critic", type=float, default=1.0e-3)
    p.add_argument("--kl-coef", type=float, default=0.06)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-deals", type=int, default=300)
    p.add_argument("--seed", type=int, default=202622)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cfg = DouLoopConfig(
        static_dim=_core.DL_STATIC_FEATS,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=args.max_hist,
        d_model=args.d_model,
        num_heads=args.heads,
        default_loops=args.loops,
    )
    actor = MlxDouLoopNet(cfg, use_fused_msl=True)
    actor.load_weights(args.init_ckpt)
    ref_actor = MlxDouLoopNet(cfg, use_fused_msl=True)
    ref_actor.load_weights(args.init_ckpt)

    use_vgod = args.critic_type == "vgod"
    critic: MlxGodValueCritic | None = None
    opt_critic: optim.AdamW | None = None
    if use_vgod:
        c_cfg = GodCriticConfig(
            god_static_dim=_core.DL_GOD_STATIC_DIM,
            hist_dim=_core.DL_HIST_DIM,
            act_dim=_core.DL_ACT_DIM,
            rule_dim=_core.DL_RULE_DIM,
            max_hist=args.max_hist,
            d_model=max(64, args.d_model),
            num_heads=4,
        )
        critic = MlxGodValueCritic(c_cfg, use_fused_msl=True)
        opt_critic = optim.AdamW(learning_rate=args.lr_critic, weight_decay=1e-4)

    est_steps = max(8, math.ceil((args.games_per_iter * 26) / max(1, args.batch_size)))
    lr_sched = optim.cosine_decay(args.lr_actor, max(1, args.iters * est_steps), end=args.lr_actor * 0.2)
    opt_actor = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    teachers = DualTeacherBundle()
    spec = BucketSpec(((24, 16), (32, 32), (48, 48), (64, 96)))
    n_p = sum(int(np.prod(v.shape)) for _, v in tree_flatten(actor.parameters()))
    print(
        f"[M2 Ablation critic={args.critic_type}] init={args.init_ckpt} | Actor={n_p:,} | "
        f"warmup={args.critic_warmup if use_vgod else 0} iters={args.iters} games/it={args.games_per_iter} "
        f"t_frac={args.teacher_frac} pdc={args.pdc_share} l_wt={args.landlord_weight} "
        f"lr={args.lr_actor:.1e} kl={args.kl_coef} ent={args.ent_coef} seed={args.seed}",
        flush=True,
    )

    def _critic_loss(m, god_s, h, hv, r, wp, ev_sym):
        vw, ve = m(god_s.astype(mx.bfloat16), h.astype(mx.bfloat16), r.astype(mx.bfloat16), hv)
        vwf = vw.astype(mx.float32)
        vef = ve.astype(mx.float32)
        wp_loss = (mx.maximum(vwf, 0.0) - vwf * wp + mx.log1p(mx.exp(-mx.abs(vwf)))).mean()
        ev_loss = mx.mean((vef - ev_sym) ** 2)
        return wp_loss + 0.5 * ev_loss, (wp_loss, ev_loss)

    def _actor_loss(m, s, h, hv, a, av, r, act_idx, adv, wt, wp, ev_sym, old_lp):
        logits, wp_l, ev_p = m(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=args.loops,
        )
        lf = logits.astype(mx.float32)
        lp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        probs = mx.exp(mx.where(av, lp, -30.0))
        rows = mx.arange(act_idx.shape[0])
        act_lp = lp[rows, act_idx]

        ratio = mx.exp(mx.clip(act_lp - old_lp, -5.0, 5.0))
        surr1 = ratio * adv
        surr2 = mx.clip(ratio, 0.8, 1.2) * adv
        pg_loss = -(wt * mx.minimum(surr1, surr2)).mean()

        ent = -mx.sum(mx.where(av, probs * lp, 0.0), axis=-1).mean()
        wpf = wp_l.astype(mx.float32)
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wp + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        ev_loss = mx.mean((ev_p.astype(mx.float32) - ev_sym) ** 2)

        ref_logits, _, _ = ref_actor(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=args.loops,
        )
        rlf = ref_logits.astype(mx.float32)
        rlp = rlf - mx.logsumexp(rlf, axis=-1, keepdims=True)
        kl = mx.sum(mx.where(av, probs * (lp - rlp), 0.0), axis=-1).mean()

        total = pg_loss + 0.25 * wp_loss + 0.15 * ev_loss + args.kl_coef * kl - args.ent_coef * ent
        return total, (pg_loss, kl, ent)

    t0_all = time.time()
    # Stage 1: Fast pure self-play V_god warmup (NO CrossActionBlock -> super fast!)
    if critic is not None and opt_critic is not None and args.critic_warmup > 0:
        print(f"[V_god Warmup] {args.critic_warmup} iters x {args.games_per_iter} pure self-play games...", flush=True)
        w_rng = np.random.default_rng(args.seed + 777)
        for wit in range(1, args.critic_warmup + 1):
            t_w = time.time()
            wb, _ = _rollout_mixed(
                actor, teachers, args.games_per_iter, 0.0, args.max_hist, args.max_act,
                args.loops, seed0=args.seed + 500_000 + wit * 1000, rng=w_rng, temperature=1.0,
            )
            w_ev = _symlog_np(wb["ev"]).astype(np.float32)
            w_bl = build_bucket_index_lists(np.stack([wb["hv"].sum(axis=1), wb["av"].sum(axis=1)], axis=1), spec)
            c_acc = 0.0
            c_st = 0
            for _bi_id, (hc, _mc), idxs in iter_bucket_batches(w_bl, spec, args.batch_size, rng, drop_last=False):
                if len(idxs) < 16:
                    continue
                (cl, _), grads = nn.value_and_grad(critic, _critic_loss)(
                    critic, mx.array(wb["god"][idxs]), mx.array(wb["h"][idxs, -hc:, :]),
                    mx.array(wb["hv"][idxs, -hc:]), mx.array(wb["r"][idxs]),
                    mx.array(wb["wp"][idxs]), mx.array(w_ev[idxs]),
                )
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt_critic.update(critic, grads)
                mx.eval(critic.state, opt_critic.state, cl)
                c_acc += float(cl.item())
                c_st += 1
            _clear_mlx_cache()
            if wit == 1 or wit % 5 == 0 or wit == args.critic_warmup:
                print(f"  [Warmup {wit:02d}/{args.critic_warmup}] v_loss={c_acc/max(1,c_st):.4f} ({time.time()-t_w:.1f}s)", flush=True)

    best_score = -1e9
    for it in range(1, args.iters + 1):
        t_it = time.time()
        batch, rs = _rollout_mixed(
            actor, teachers, args.games_per_iter, args.teacher_frac, args.max_hist, args.max_act,
            args.loops, seed0=args.seed + it * 1000, rng=rng, temperature=1.0,
            pdc_share=args.pdc_share, landlord_weight=args.landlord_weight,
        )
        t_roll = time.time() - t_it

        n = batch["s"].shape[0]
        ev_sym = _symlog_np(batch["ev"]).astype(np.float32)
        ret_scalar = 0.6 * (2.0 * batch["wp"] - 1.0) + 0.4 * np.tanh(ev_sym / 1.5)
        blists = build_bucket_index_lists(np.stack([batch["hv"].sum(axis=1), batch["av"].sum(axis=1)], axis=1), spec)

        # Compute baseline BEFORE updating critic/actor on this batch (exact paired RNG for fair ablation).
        v_pred = np.zeros(n, dtype=np.float32)
        if critic is not None:
            for _bi_id, (hc, _mc), idxs in iter_bucket_batches(blists, spec, 512, np.random.default_rng(it), drop_last=False):
                vw, ve = critic(
                    mx.array(batch["god"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["h"][idxs, -hc:, :]).astype(mx.bfloat16),
                    mx.array(batch["r"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["hv"][idxs, -hc:]),
                )
                wp_p = np.asarray(mx.sigmoid(vw.astype(mx.float32)))
                ev_p = np.asarray(ve.astype(mx.float32))
                v_pred[idxs] = 0.6 * (2.0 * wp_p - 1.0) + 0.4 * np.tanh(ev_p / 1.5)
        else:
            for _bi_id, (hc, mc), idxs in iter_bucket_batches(blists, spec, 512, np.random.default_rng(it), drop_last=False):
                _, vw, ve = actor(
                    mx.array(batch["s"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["h"][idxs, -hc:, :]).astype(mx.bfloat16),
                    mx.array(batch["a"][idxs, :mc, :]).astype(mx.bfloat16),
                    mx.array(batch["r"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["hv"][idxs, -hc:]),
                    mx.array(batch["av"][idxs, :mc]),
                    num_loops=args.loops,
                )
                wp_p = np.asarray(mx.sigmoid(vw.astype(mx.float32)))
                ev_p = np.asarray(ve.astype(mx.float32))
                v_pred[idxs] = 0.6 * (2.0 * wp_p - 1.0) + 0.4 * np.tanh(ev_p / 1.5)

        raw_adv = ret_scalar - v_pred
        base_mse = float(np.mean(raw_adv ** 2))
        raw_std = float(np.std(raw_adv))
        adv = np.clip((raw_adv - raw_adv.mean()) / (raw_std + 1e-6), -3.0, 3.0).astype(np.float32)

        # Update V_god critic (only in vgod mode)
        c_acc = 0.0
        c_st = 0
        if critic is not None and opt_critic is not None:
            for _bi_id, (hc, _mc), idxs in iter_bucket_batches(blists, spec, args.batch_size, rng, drop_last=False):
                if len(idxs) < 16:
                    continue
                (cl, _), grads = nn.value_and_grad(critic, _critic_loss)(
                    critic, mx.array(batch["god"][idxs]), mx.array(batch["h"][idxs, -hc:, :]),
                    mx.array(batch["hv"][idxs, -hc:]), mx.array(batch["r"][idxs]),
                    mx.array(batch["wp"][idxs]), mx.array(ev_sym[idxs]),
                )
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt_critic.update(critic, grads)
                mx.eval(critic.state, opt_critic.state, cl)
                c_acc += float(cl.item())
                c_st += 1

        # Update Actor (strictly blind!)
        pg_s = kl_s = en_s = 0.0
        a_st = 0
        for _bi_id, (hc, mc), idxs in iter_bucket_batches(blists, spec, args.batch_size, rng, drop_last=False):
            if len(idxs) < 16:
                continue
            (tot_l, aux), grads = nn.value_and_grad(actor, _actor_loss)(
                actor,
                mx.array(batch["s"][idxs]),
                mx.array(batch["h"][idxs, -hc:, :]),
                mx.array(batch["hv"][idxs, -hc:]),
                mx.array(batch["a"][idxs, :mc, :]),
                mx.array(batch["av"][idxs, :mc]),
                mx.array(batch["r"][idxs]),
                mx.array(batch["act"][idxs]),
                mx.array(adv[idxs]),
                mx.array(batch["weight"][idxs]),
                mx.array(batch["wp"][idxs]),
                mx.array(ev_sym[idxs]),
                mx.array(batch["logp"][idxs]),
            )
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt_actor.update(actor, grads)
            mx.eval(actor.state, opt_actor.state, tot_l, *aux)
            pg_s += float(aux[0].item())
            kl_s += float(aux[1].item())
            en_s += float(aux[2].item())
            a_st += 1

        _clear_mlx_cache()

        if it == 1 or it % 5 == 0 or it == args.iters:
            pdc_s = f"{100*rs['pdc_wp']:.1f}%" if rs["pdc_wp"] >= 0 else "-"
            dz_s = f"{100*rs['dz_wp']:.1f}%" if rs["dz_wp"] >= 0 else "-"
            print(
                f"  [It {it:03d}/{args.iters}] roll={t_roll:.1f}s ({int(rs['n_pos'])} pos, pdc={pdc_s}, dz={dz_s}, ot={100*rs['overtake_rate']:.1f}%) | "
                f"bmse={base_mse:.4f} astd={raw_std:.3f} pg={pg_s/max(1,a_st):+.4f} kl={kl_s/max(1,a_st):.4f} ent={en_s/max(1,a_st):.3f} v={c_acc/max(1,c_st):.4f} ({time.time()-t_it:.1f}s)",
                flush=True,
            )

        if args.eval_deals > 0 and (it % args.eval_every == 0 or it == args.iters):
            ev = _eval_vs_teachers(actor, teachers, args.eval_deals, args.max_hist, args.loops)
            avg_wp = 0.5 * (ev["PDC"]["wp"] + ev["DZ"]["wp"])
            print(
                f"  --> [Iter {it:03d} Eval {args.eval_deals*2}g] "
                f"PDC: {100*ev['PDC']['wp']:.1f}% ({ev['PDC']['adp']:+.3f}) [L={100*ev['PDC']['wp_l']:.1f}% P={100*ev['PDC']['wp_p']:.1f}% ot={100*ev['PDC']['overtake']:.1f}%] | "
                f"DZ: {100*ev['DZ']['wp']:.1f}% ({ev['DZ']['adp']:+.3f}) [L={100*ev['DZ']['wp_l']:.1f}% P={100*ev['DZ']['wp_p']:.1f}%] | "
                f"AVG={100*avg_wp:.2f}%",
                flush=True,
            )
            if avg_wp > best_score:
                best_score = avg_wp
                actor.save_weights(str(out_dir / "actor_best.npz"))
                print(f"      * New best AVG={100*avg_wp:.2f}% -> saved actor_best.npz", flush=True)

    actor.save_weights(str(out_dir / "actor_latest.npz"))
    print(f"[M2.2] Done in {time.time()-t0_all:.1f}s -> {out_dir}/actor_latest.npz (best AVG={100*best_score:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
