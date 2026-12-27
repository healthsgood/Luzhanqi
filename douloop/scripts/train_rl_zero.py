"""Next-gen Apple Silicon (M3 Max / M1 Max) pure RL-Zero PPO engine for 3P DouDizhu.

Architecture highlights:
  - Multi-threaded Rust `DouLoopEnvBatch` with zero-copy PyBytes -> np.frombuffer (<0.2ms/step @ B=1024).
  - Automatic forced-move (`m == 1`) skip in Rust (~15-20% fewer GPU calls).
  - 100% MLX GPU batched rollout in BF16 with dynamic bucket caps & dual Metal fused kernels.
  - Exact T=1.0 categorical sampling (Gumbel-max on GPU) avoiding PPO importance-ratio collapse.
  - Per-role centered terminal return baseline (zero-sum Win + ADP, optional Spring x2).
  - Snapshot league (`self` / `recent` / `milestone`, 1 representative opponent/iter for zero batch fragmentation).
  - Optional training-only belief auxiliary head (`--belief-coef`) for implicit Bayesian card reading.
  - Works seamlessly for BOTH pure 0-start RL-Zero AND warm-start from `v2` champion (`--init-npz`).
"""

from __future__ import annotations

import argparse
from collections import deque
from functools import partial
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from douloop import _core
from douloop.mlx_model import MlxDouLoopNet
from douloop.zero_model import DouLoopZeroNet, ZeroConfig, build_zero_config
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


def _ceil_cap(val: int, caps: tuple[int, ...]) -> int:
    for c in caps:
        if val <= c:
            return c
    return caps[-1]


def _param_count(mod: nn.Module) -> int:
    return sum(int(np.prod(v.shape)) for _, v in tree_flatten(mod.parameters()))


def _unpack_obs(raw, b: int, hc: int, mc: int):
    sb, hb, hvb, ab, avb, rb, seatb, bfb, max_h, max_m = raw
    s = np.frombuffer(sb, dtype=np.float32).reshape(b, _core.DL_STATIC_FEATS)
    h = np.frombuffer(hb, dtype=np.float32).reshape(b, hc, _core.DL_HIST_DIM)
    hv = np.frombuffer(hvb, dtype=np.uint8).reshape(b, hc).astype(bool)
    a = np.frombuffer(ab, dtype=np.float32).reshape(b, mc, _core.DL_ACT_DIM)
    av = np.frombuffer(avb, dtype=np.uint8).reshape(b, mc).astype(bool)
    r = np.frombuffer(rb, dtype=np.float32).reshape(b, _core.DL_RULE_DIM)
    seat = np.frombuffer(seatb, dtype=np.uint8).reshape(b)
    bf = np.frombuffer(bfb, dtype=np.float32).reshape(b, _core.DL_BELIEF_DIM)
    return s, h, hv, a, av, r, seat, bf, int(max_h), int(max_m)


def _patch_open_np(s: np.ndarray, r: np.ndarray, od: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constructs training-only all-open state from blind `(s, r)` + `open_delta[B, 30]`."""
    s_o = s.copy()
    r_o = r.copy()
    s_o[:, 45:60] = od[:, 0:15]
    s_o[:, 75:90] = od[:, 15:30]
    s_o[:, 118] = 1.0  # open_mask[next]
    s_o[:, 119] = 1.0  # open_mask[prev]
    r_o[:, 2] = 1.0    # allow_open_cards rule bit
    return s_o, r_o


def _patch_open_mx(s: mx.array, r: mx.array, od: mx.array) -> tuple[mx.array, mx.array]:
    """GPU-side open-state patch for `open_vgod` stop-gradient baseline."""
    ones2 = mx.ones((s.shape[0], 2), dtype=s.dtype)
    s_o = mx.concatenate([s[:, :45], od[:, 0:15].astype(s.dtype), s[:, 60:75], od[:, 15:30].astype(s.dtype), s[:, 90:118], ones2, s[:, 120:]], axis=-1)
    r_o = mx.concatenate([r[:, :2], mx.ones((r.shape[0], 1), dtype=r.dtype), r[:, 3:]], axis=-1)
    return s_o, r_o


def _unpack_step(raw, b: int):
    db, wb, plb, ppb, spb, bmb, epb = raw
    done = np.frombuffer(db, dtype=np.uint8).reshape(b).astype(bool)
    winner = np.frombuffer(wb, dtype=np.int8).reshape(b)
    pay_l = np.frombuffer(plb, dtype=np.float32).reshape(b)
    pay_p = np.frombuffer(ppb, dtype=np.float32).reshape(b)
    spring = np.frombuffer(spb, dtype=np.uint8).reshape(b).astype(bool)
    bombs = np.frombuffer(bmb, dtype=np.uint8).reshape(b)
    ep_steps = np.frombuffer(epb, dtype=np.uint16).reshape(b)
    return done, winner, pay_l, pay_p, spring, bombs, ep_steps


def _eval_vs_teachers(model: MlxDouLoopNet, teachers, deals: int, max_hist: int, loops: int, seed0: int = 90000, raw_only: bool = False):
    import torch

    def s_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
        s_arr = np.asarray(s_v, dtype=np.float32)[None, :].copy()
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(1, max_hist, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=2) > 0
        a_arr = np.asarray(a_v, dtype=np.float32).reshape(1, m, _core.DL_ACT_DIM).copy()
        if raw_only:
            s_arr[:, 121:182] = 0.0
            a_arr[:, :, 24:32] = 0.0
        lg, _, _ = model(
            mx.array(s_arr),
            mx.array(h_arr),
            mx.array(a_arr),
            mx.array(np.asarray(r_v, dtype=np.float32)[None, :]),
            mx.array(h_ok),
            mx.array(np.ones((1, m), dtype=bool)),
            num_loops=loops,
        )
        return int(mx.argmax(lg[0]).item())

    def o_act(opp: str, e: _core.GameEngine) -> int:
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

    wps, adps = [], []
    parts = []
    for opp, name in (("pdc", "PDC"), ("dz", "DZ")):
        lw = pw = 0
        la = pa = 0.0
        for d in range(deals):
            sd = seed0 + d
            e = _core.GameEngine(seed=sd, seat_rot=0)
            while not e.over:
                e.step_index(s_act(e) if e.turn == 0 else o_act(opp, e))
            lw += int(e.winner == 0)
            la += e.payoff(0)
            e = _core.GameEngine(seed=sd, seat_rot=0)
            while not e.over:
                e.step_index(o_act(opp, e) if e.turn == 0 else s_act(e))
            pw += int(e.winner == 1)
            pa += e.payoff(1)
        wpl, wpp = lw / deals, pw / deals
        al, ap = la / deals, pa / deals
        wp, adp = 0.5 * (wpl + wpp), 0.5 * (al + ap)
        wps.append(wp)
        adps.append(adp)
        parts.append(f"{name}={100*wp:.1f}%({adp:+.3f})[L={100*wpl:.1f}%,P={100*wpp:.1f}%]")
    return float(np.mean(wps)), float(np.mean(adps)), " | ".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="m3max_1m", help="d32_lite | d32_champ | d64_fast | m3max_1m | m3max_1m6")
    p.add_argument("--init-npz", default="", help="Empty = pure 0-start RL-Zero; path = warm-start actor weights")
    p.add_argument("--out-dir", default="runs/m3max_rl_zero")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--env-batch", type=int, default=512, help="Parallel Rust games (M3 Max: 1024-2048 recommended)")
    p.add_argument("--threads", type=int, default=8, help="Rust env encode worker threads")
    p.add_argument("--target-games", type=int, default=512, help="Finished games collected per PPO iteration")
    p.add_argument("--train-batch", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-actions", type=int, default=96)
    p.add_argument("--lr", type=float, default=3e-4, help="Peak LR (recommend ~8e-5 for warm-start, 3e-4 for 0-start)")
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ent-coef-start", type=float, default=0.025)
    p.add_argument("--ent-coef-end", type=float, default=0.008)
    p.add_argument("--vf-coef", type=float, default=0.35)
    p.add_argument("--belief-coef", type=float, default=0.0, help=">0 enables training-only belief head (0=off)")
    p.add_argument("--adp-w", type=float, default=0.5, help="Blend between Win (1-adp_w) and clipped ADP/2 (adp_w)")
    p.add_argument("--spring-double", action="store_true", help="Enable x2 Spring/Anti-Spring multiplier")
    p.add_argument("--critic-type", choices=("blind", "open_vgod"), default="blind", help="blind V_actor or unified open-card V_open baseline")
    p.add_argument("--open-prob", type=float, default=0.0, help="Fraction of native open-card games (e.g. 0.20 = 50% all-open, 25% L-open, 25% P-open)")
    p.add_argument("--raw-only", action="store_true", help="Zero out domain features (s[:,121:182] shape+oracle, a[:,:,24:32] oracle+breaks+overtake)")
    p.add_argument("--league-prob", type=float, default=0.30, help="Fraction of iters using a snapshot opponent for 1 side")
    p.add_argument("--snap-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=0, help="0=skip teacher eval; >0 evaluates every N iters")
    p.add_argument("--eval-deals", type=int, default=250, help="Paired deals/opp during periodic eval")
    p.add_argument("--seed", type=int, default=202699)
    p.add_argument("--no-fused-msl", dest="fused_msl", action="store_false")
    p.set_defaults(fused_msl=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zcfg: ZeroConfig = build_zero_config(args.preset, use_belief_head=(args.belief_coef > 0.0))
    model = DouLoopZeroNet(zcfg, use_fused_msl=args.fused_msl)
    if args.init_npz:
        model.load_actor_weights(args.init_npz)
    n_params = _param_count(model.core)
    loops = zcfg.default_loops

    # Separate snapshot opponent net (single representative per iter -> zero batch fragmentation!).
    opp_model = MlxDouLoopNet(zcfg.to_douloop_cfg(), use_fused_msl=args.fused_msl)
    opp_model.update(model.core.parameters())
    recent_pool: deque[str] = deque(maxlen=8)
    milestone_pool: list[str] = []
    init_snap = str(out_dir / "snap_0000.npz")
    model.save_actor_weights(init_snap)
    milestone_pool.append(init_snap)

    use_open_vgod = args.critic_type == "open_vgod"
    env_open_prob = args.open_prob
    env = _core.DouLoopEnvBatch(
        batch_size=args.env_batch,
        max_hist=args.max_hist,
        max_actions=args.max_actions,
        allow_spring_double=args.spring_double,
        open_cards_prob=env_open_prob,
        seed=args.seed,
        num_threads=args.threads,
    )

    teachers = None
    if args.eval_every > 0:
        from douloop.teachers import DualTeacherBundle
        teachers = DualTeacherBundle()

    total_steps_est = max(1, int(args.iters * args.ppo_epochs * max(1, round(args.target_games * 26.0 / args.train_batch))))
    lr_sched = optim.cosine_decay(args.lr, total_steps_est, end=args.min_lr)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    print(
        f"[RL-Zero] preset={args.preset} d={zcfg.d_model} H={zcfg.num_heads} "
        f"arch={zcfg.num_prelude}+{zcfg.num_loop_blocks}x{loops}+{zcfg.num_postlude} "
        f"| Params={n_params:,} (INT8≈{n_params/1024:.0f} KB) | init={'0-start' if not args.init_npz else args.init_npz} "
        f"| envB={args.env_batch} thr={args.threads} critic={args.critic_type} open_p={env_open_prob} belief={args.belief_coef} spring={args.spring_double} raw_only={args.raw_only} "
        f"| MLX={mx.default_device()}",
        flush=True,
    )

    # Compiled inference closures per (h_cap, m_cap) for blazing rollout speed.
    h_caps = (16, 24, 32, 48, args.max_hist)
    m_caps = (16, 24, 32, 48, 64, args.max_actions)
    infer_cache: dict[tuple[bool, int, int], Any] = {}

    def _get_infer(use_opp: bool, hc: int, mc: int):
        key = (use_opp, hc, mc)
        fn = infer_cache.get(key)
        if fn is not None:
            return fn
        net = opp_model if use_opp else model.core

        @partial(mx.compile, inputs=net.state)
        def _fwd(s, h, a, r, hv, av, gumbel):
            lg, wp, ev = net(
                s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
                hv, av, num_loops=loops,
            )
            lf = lg.astype(mx.float32)
            lpr = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            # Exact T=1.0 categorical sample via Gumbel-max trick on GPU!
            act = mx.argmax(lpr + gumbel, axis=-1)
            old_lp = mx.take_along_axis(lpr, act[:, None], axis=-1).squeeze(-1)
            return act, old_lp, mx.sigmoid(wp.astype(mx.float32)), ev.astype(mx.float32)

        infer_cache[key] = _fwd
        return _fwd

    # Compiled PPO train step closures per bucket shape (ent_c passed as runtime scalar -> compile once!).
    train_spec = BucketSpec(((24, 16), (32, 32), (48, 48), (args.max_hist, args.max_actions)))
    train_state = [model.state, opt.state]
    train_cache: dict[tuple[int, int], Any] = {}

    def loss_fn(m: DouLoopZeroNet, s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, belief_t, od_t, ent_c_mx):
        lg, wp_logit, ev_pred, blg = m(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=loops,
        )
        lf = lg.astype(mx.float32)
        lpr = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        new_lp = mx.take_along_axis(lpr, act[:, None], axis=-1).squeeze(-1)
        ratio = mx.exp(mx.clip(new_lp - old_lp, -10.0, 10.0))
        s1 = ratio * adv
        s2 = mx.clip(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
        pol_loss = -mx.minimum(s1, s2).mean()
        pi = mx.exp(lpr)
        ent = -mx.sum(mx.where(av, pi * lpr, 0.0), axis=-1).mean()
        # Value loss predicts combined return R (ev_pred scaled to R range)
        vf_loss = mx.mean((ev_pred.astype(mx.float32) - ret) ** 2)
        if use_open_vgod and od_t is not None:
            s_o, r_o = _patch_open_mx(s.astype(mx.bfloat16), r.astype(mx.bfloat16), od_t.astype(mx.bfloat16))
            v_open = m.value_only(s_o, h.astype(mx.bfloat16), r_o, hv, num_loops=loops).astype(mx.float32)
            vf_loss = vf_loss + 0.5 * mx.mean((v_open - ret) ** 2)
        # Exact binary win-probability auxiliary head target (0.0 or 1.0)
        wpf = wp_logit.astype(mx.float32)
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wpt + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        kl = mx.mean((old_lp - new_lp))
        clip_frac = mx.mean((mx.abs(ratio - 1.0) > args.clip_eps).astype(mx.float32))
        total = pol_loss + args.vf_coef * vf_loss + 0.15 * wp_loss - ent_c_mx * ent
        if m.use_belief_head and blg is not None:
            bf = blg.astype(mx.float32)
            b_loss = (mx.maximum(bf, 0.0) - bf * belief_t + mx.log1p(mx.exp(-mx.abs(bf)))).mean()
            total = total + args.belief_coef * b_loss
        else:
            b_loss = mx.array(0.0, dtype=mx.float32)
        return total, (pol_loss, vf_loss, ent, kl, clip_frac, b_loss)

    def _get_train_step(hc: int, mc: int):
        key = (hc, mc)
        fn = train_cache.get(key)
        if fn is not None:
            return fn

        @partial(mx.compile, inputs=train_state, outputs=train_state)
        def _step(s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx):
            (_, aux), grads = nn.value_and_grad(model, loss_fn)(model, s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            return aux

        train_cache[key] = _step
        return _step

    # Active per-slot trajectory buffers (store fp16 obs on CPU until slot terminates!)
    b = args.env_batch
    slot_traj: list[list[tuple]] = [[] for _ in range(b)]
    rng = np.random.default_rng(args.seed + 7)
    total_games = 0
    t_global = time.time()

    for it in range(1, args.iters + 1):
        frac = (it - 1) / max(1, args.iters - 1)
        ent_c = args.ent_coef_start + (args.ent_coef_end - args.ent_coef_start) * frac
        ent_c_mx = mx.array(ent_c, dtype=mx.float32)

        # Choose single representative league opponent for this iter (zero GPU batch fragmentation!)
        use_league = (len(recent_pool) + len(milestone_pool) > 0) and (rng.random() < args.league_prob)
        opp_side = int(rng.integers(0, 2)) if use_league else -1  # 0=Landlord, 1=Peasant
        if use_league:
            pick_pool = list(recent_pool) if (recent_pool and rng.random() < 0.6) else milestone_pool
            opp_path = pick_pool[int(rng.integers(0, len(pick_pool)))]
            opp_model.load_weights(opp_path)

        t_roll = time.time()
        fin_s, fin_h, fin_hv, fin_a, fin_av, fin_r = [], [], [], [], [], []
        fin_act, fin_lp, fin_ret, fin_win, fin_val, fin_seat, fin_bf, fin_od = [], [], [], [], [], [], [], []
        games_it = 0
        l_wins = spring_cnt = bomb_sum = 0
        roll_steps = 0

        while games_it < args.target_games:
            s, h, hv, a, av, r, seat, bf, max_h, max_m = _unpack_obs(env.encode_batch(), b, args.max_hist, args.max_actions)
            if args.raw_only:
                # Copy-free safe mask (zeroes domain shape/oracle/break/overtake features; preserves raw counts & move descriptors!)
                s = s.copy()
                a = a.copy()
                s[:, 121:182] = 0.0
                a[:, :, 24:32] = 0.0
            hc = _ceil_cap(max_h, h_caps)
            mc = _ceil_cap(max_m, m_caps)
            h_sl = h[:, -hc:, :]
            hv_sl = hv[:, -hc:]
            a_sl = a[:, :mc, :]
            av_sl = av[:, :mc]

            # Gumbel(0,1) noise on CPU/GPU for exact T=1.0 categorical sampling
            u = rng.uniform(1e-6, 1.0 - 1e-6, size=(b, mc)).astype(np.float32)
            gumbel = mx.array(-np.log(-np.log(u)))
            s_mx = mx.array(s)
            h_mx = mx.array(h_sl)
            a_mx = mx.array(a_sl)
            r_mx = mx.array(r)
            hv_mx = mx.array(hv_sl)
            av_mx = mx.array(av_sl)

            act_mx, lp_mx, _, ev_mx = _get_infer(False, hc, mc)(s_mx, h_mx, a_mx, r_mx, hv_mx, av_mx, gumbel)
            act_np = np.asarray(act_mx, dtype=np.int32)
            lp_np = np.asarray(lp_mx, dtype=np.float32)
            od_np = np.frombuffer(env.last_open_delta(), dtype=np.float32).reshape(b, _core.DL_OPEN_DELTA_DIM) if use_open_vgod else None
            if use_open_vgod:
                s_o_mx, r_o_mx = _patch_open_mx(s_mx, r_mx, mx.array(od_np))
                v_open_mx = mx.stop_gradient(model.value_only(s_o_mx.astype(mx.bfloat16), h_mx.astype(mx.bfloat16), r_o_mx.astype(mx.bfloat16), hv_mx, num_loops=loops))
                ev_np = np.asarray(v_open_mx.astype(mx.float32), dtype=np.float32)
            else:
                ev_np = np.asarray(ev_mx, dtype=np.float32)

            if use_league:
                o_act_mx, _, _, _ = _get_infer(True, hc, mc)(s_mx, h_mx, a_mx, r_mx, hv_mx, av_mx, gumbel)
                o_act_np = np.asarray(o_act_mx, dtype=np.int32)
                is_opp = (seat == 0) if opp_side == 0 else (seat != 0)
                exec_act = np.where(is_opp, o_act_np, act_np)
            else:
                is_opp = np.zeros(b, dtype=bool)
                exec_act = act_np

            # Record only learner's moves (compact fp16 on CPU!)
            for i in range(b):
                if not is_opp[i]:
                    slot_traj[i].append((
                        s[i].astype(np.float16).copy(),
                        h[i].astype(np.float16).copy(),
                        hv[i].copy(),
                        a[i].astype(np.float16).copy(),
                        av[i].copy(),
                        r[i].astype(np.float16).copy(),
                        int(act_np[i]),
                        float(lp_np[i]),
                        float(ev_np[i]),
                        int(seat[i]),
                        bf[i].astype(np.float16).copy(),
                        od_np[i].astype(np.float16).copy() if use_open_vgod else None,
                    ))

            done, winner, pay_l, pay_p, spring, bombs, _ = _unpack_step(env.step_batch(exec_act.tolist()), b)
            roll_steps += 1
            if done.any():
                for i in np.nonzero(done)[0]:
                    games_it += 1
                    l_wins += int(winner[i] == 0)
                    spring_cnt += int(spring[i])
                    bomb_sum += int(bombs[i])
                    win_l = 1.0 if winner[i] == 0 else -1.0
                    win_p = -win_l
                    r_l = (1.0 - args.adp_w) * win_l + args.adp_w * float(np.clip(pay_l[i] / 2.0, -3.0, 3.0))
                    r_p = (1.0 - args.adp_w) * win_p + args.adp_w * float(np.clip(pay_p[i] / 2.0, -3.0, 3.0))
                    w_l_bin = 1.0 if winner[i] == 0 else 0.0
                    w_p_bin = 1.0 - w_l_bin
                    for tr in slot_traj[i]:
                        s_, h_, hv_, a_, av_, r_, ac_, lp_, ev_, st_, bf_, od_ = tr
                        ret = r_l if st_ == 0 else r_p
                        wbin = w_l_bin if st_ == 0 else w_p_bin
                        fin_s.append(s_)
                        fin_h.append(h_)
                        fin_hv.append(hv_)
                        fin_a.append(a_)
                        fin_av.append(av_)
                        fin_r.append(r_)
                        fin_act.append(ac_)
                        fin_lp.append(lp_)
                        fin_ret.append(ret)
                        fin_win.append(wbin)
                        fin_val.append(ev_)
                        fin_seat.append(st_)
                        fin_bf.append(bf_)
                        if use_open_vgod:
                            fin_od.append(od_)
                    slot_traj[i].clear()

        dt_roll = time.time() - t_roll
        total_games += games_it
        n_pos = len(fin_s)
        if n_pos < 64:
            continue

        # Convert collected trajectories -> numpy arrays -> role-centered standardized advantages
        s_np = np.stack(fin_s, axis=0)
        h_np = np.stack(fin_h, axis=0)
        hv_np = np.stack(fin_hv, axis=0)
        a_np = np.stack(fin_a, axis=0)
        av_np = np.stack(fin_av, axis=0)
        r_np = np.stack(fin_r, axis=0)
        act_np = np.asarray(fin_act, dtype=np.int32)
        lp_np = np.asarray(fin_lp, dtype=np.float32)
        ret_np = np.asarray(fin_ret, dtype=np.float32)
        win_np = np.asarray(fin_win, dtype=np.float32)
        val_np = np.asarray(fin_val, dtype=np.float32)
        seat_np = np.asarray(fin_seat, dtype=np.int8)
        bf_np = np.stack(fin_bf, axis=0).astype(np.float32)
        od_all_np = np.stack(fin_od, axis=0) if use_open_vgod else None

        adv_np = ret_np - val_np
        # Per-role centering & standardization (prevents L/P variance asymmetry!)
        for is_l in (True, False):
            mask = (seat_np == 0) if is_l else (seat_np != 0)
            if mask.sum() >= 8:
                m_a = float(adv_np[mask].mean())
                s_a = float(adv_np[mask].std()) + 1e-6
                adv_np[mask] = np.clip((adv_np[mask] - m_a) / s_a, -4.0, 4.0)

        t_tr = time.time()
        rel_lists = build_bucket_index_lists(
            np.stack([hv_np.sum(axis=1), av_np.sum(axis=1)], axis=1),
            train_spec,
        )
        pl_s = vf_s = ent_s = kl_s = cf_s = bf_s = 0.0
        n_steps = 0
        for _ep in range(args.ppo_epochs):
            for _bid, (hc, mc), bi_np in iter_bucket_batches(rel_lists, train_spec, args.train_batch, rng, drop_last=False):
                if len(bi_np) < 32:
                    continue
                step_fn = _get_train_step(hc, mc)
                aux = step_fn(
                    mx.array(s_np[bi_np]),
                    mx.array(h_np[bi_np, -hc:, :]),
                    mx.array(hv_np[bi_np, -hc:]),
                    mx.array(a_np[bi_np, :mc, :]),
                    mx.array(av_np[bi_np, :mc]),
                    mx.array(r_np[bi_np]),
                    mx.array(act_np[bi_np]),
                    mx.array(lp_np[bi_np]),
                    mx.array(ret_np[bi_np]),
                    mx.array(win_np[bi_np]),
                    mx.array(adv_np[bi_np]),
                    mx.array(bf_np[bi_np]),
                    mx.array(od_all_np[bi_np]) if use_open_vgod else mx.zeros((len(bi_np), _core.DL_OPEN_DELTA_DIM), dtype=mx.float16),
                    ent_c_mx,
                )
                mx.eval(train_state, aux)
                pl_s += float(aux[0].item())
                vf_s += float(aux[1].item())
                ent_s += float(aux[2].item())
                kl_s += float(aux[3].item())
                cf_s += float(aux[4].item())
                bf_s += float(aux[5].item())
                n_steps += 1
        dt_tr = time.time() - t_tr
        g_per_h = total_games / max(1e-6, time.time() - t_global) * 3600.0
        it_gh = games_it / max(1e-6, dt_roll + dt_tr) * 3600.0

        if it == 1 or it % 5 == 0 or it == args.iters:
            b_str = f" bel={bf_s/max(1,n_steps):.3f}" if zcfg.use_belief_head else ""
            lg_str = f" lg={'L' if opp_side==0 else 'P'}" if use_league else ""
            print(
                f"[RL0 {it:04d}/{args.iters}] roll={dt_roll:.2f}s ({games_it}g/{n_pos}p/{roll_steps}st, L={100*l_wins/games_it:.1f}%, sp={spring_cnt}, bm={bomb_sum/games_it:.2f}{lg_str}) "
                f"| tr={dt_tr:.2f}s ({n_steps}st) | pol={pl_s/max(1,n_steps):+.4f} vf={vf_s/max(1,n_steps):.4f} "
                f"ent={ent_s/max(1,n_steps):.3f} kl={kl_s/max(1,n_steps):+.4f} clip={cf_s/max(1,n_steps):.2f}{b_str} "
                f"| {it_gh:,.0f} g/h (avg {g_per_h:,.0f})",
                flush=True,
            )

        if it % args.snap_every == 0:
            sp = str(out_dir / f"snap_{it:04d}.npz")
            model.save_actor_weights(sp)
            recent_pool.append(sp)
            if it % (args.snap_every * 5) == 0:
                milestone_pool.append(sp)
        if it % args.save_every == 0 or it == args.iters:
            model.save_actor_weights(str(out_dir / "latest_mlx.npz"))
            if it % args.save_every == 0:
                model.save_actor_weights(str(out_dir / f"ckpt_{it:04d}.npz"))
        if teachers is not None and (it % args.eval_every == 0 or it == args.iters):
            awp, aadp, det = _eval_vs_teachers(model.core, teachers, args.eval_deals, args.max_hist, loops, raw_only=args.raw_only)
            print(f"  --> [Eval {args.eval_deals*2}g/opp] AVG={100*awp:.2f}% ({aadp:+.3f}) | {det}", flush=True)
        mx.clear_cache()

    print(f"\n[RL-Zero] Finished {args.iters} iters, {total_games:,} games in {(time.time()-t_global)/60:.1f}m.", flush=True)


if __name__ == "__main__":
    main()
