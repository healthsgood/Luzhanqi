"""M2 CTDE Trainer: PTIE God Critic + Turn-Based top-k Counterfactual Baseline (E0–E4 Ablations).

Modes (matching douloop/DESIGN.md §2.3):
  - e0: Pure blind self-play PG (Actor's own WP+EV baseline, NO God Critic)
  - e1: God-distillation control (distills Q_god greedy/softmax -> blind Actor; measures imitation trap)
  - e2: e0 + annealed hidden-state alignment MSE(actor_state, sg(god_state_emb))
  - e3: Main CTDE scheme (God Critic + turn-based top-k counterfactual baseline A_cf)
  - e4: e3 + historical snapshot opponent pool (GWFP/PFSP anti-collapse)

Strictly saves ACTOR-ONLY weights (*.npz). God Critic weights are never mixed into Actor checkpoints.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import torch

from douloop import _core
from douloop.mlx_critic import GodCriticConfig, MlxGodCritic, compute_cf_advantage_np
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


def _symlog_np(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _bucket_cap(h_len: int, m_len: int) -> tuple[int, int]:
    for hc, mc in ((24, 16), (32, 32), (48, 48), (64, 96), (64, 192)):
        if h_len <= hc and m_len <= mc:
            return hc, mc
    return 64, max(192, m_len)


def _forward_actor_with_state(
    model: MlxDouLoopNet,
    s_vec: mx.array,
    h_vec: mx.array,
    a_vec: mx.array,
    r_vec: mx.array,
    h_valid: mx.array,
    a_valid: mx.array,
    num_loops: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Mirrors MlxDouLoopNet.__call__ while also returning ``state_out (B, D)`` for E2 alignment."""
    bsz, h_len, _ = h_vec.shape
    cond = model.rule_enc1(nn.silu(model.rule_enc0(r_vec)))
    s_tok = model.static_enc1(nn.silu(model.static_enc0(s_vec)))[:, None, :]
    h_tok = model.hist_enc(h_vec) + model.hist_pos[:, -h_len:, :].astype(h_vec.dtype)
    x = mx.concatenate([s_tok, h_tok], axis=1)

    ctx_valid = mx.concatenate([mx.ones((bsz, 1), dtype=mx.bool_), h_valid], axis=1)
    from nano_ml.mlx_fused_kernels import fused_msl_enabled

    use_fused = fused_msl_enabled(model.use_fused_msl)
    ctx_bias = None if use_fused else mx.where(ctx_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))
    a_bias = None if use_fused else mx.where(a_valid[:, None, None, :], mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))

    for blk in model.pre_blocks:
        x = blk(x, cond, ctx_bias, ctx_valid)
    x0 = x
    for k in range(num_loops):
        step = model.loop_step_emb[min(k, model.cfg.max_loops - 1)][None, None, :].astype(x.dtype)
        x = x + model.cfg.loop_inject_scale * x0 + step
        for blk in model.loop_blocks:
            x = blk(x, cond, ctx_bias, ctx_valid)
    for blk in model.post_blocks:
        x = blk(x, cond, ctx_bias, ctx_valid)

    ctx = mx.fast.rms_norm(x, model.out_norm_w, 1e-6)
    state_out = ctx[:, 0, :]

    a_tok = model.act_enc1(nn.silu(model.act_enc0(a_vec)))
    for cblk in model.cross_blocks:
        a_tok = cblk(a_tok, ctx, cond, ctx_bias, a_bias, ctx_valid, a_valid)

    a_out = mx.fast.rms_norm(a_tok, model.act_norm_w, 1e-6)
    logits = mx.where(a_valid, model.score_head(a_out).squeeze(-1), mx.array(-1e4, dtype=x.dtype))
    wp_logit = model.wp_head(state_out).squeeze(-1)
    ev_pred = model.ev_head(state_out).squeeze(-1)
    return logits, wp_logit, ev_pred, state_out


def _rollout_batch(
    actor: MlxDouLoopNet,
    pool_models: list[MlxDouLoopNet],
    n_games: int,
    max_hist: int,
    max_act: int,
    loops: int,
    seed0: int,
    rng: np.random.Generator,
    use_pool: bool,
    temperature: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Run ``n_games`` parallel self-play games in Rust with batched MLX GPU forward passes."""
    engines = [_core.GameEngine(seed=seed0 + i, seat_rot=i % 3) for i in range(n_games)]
    # Assign each game either pure self-play or 1/2 seats against a historical snapshot (E4).
    game_opp_model: list[int] = []
    game_learner_role: list[int] = []
    for i in range(n_games):
        if use_pool and len(pool_models) > 0 and rng.random() < 0.5:
            game_opp_model.append(int(rng.integers(0, len(pool_models))))
            game_learner_role.append(int(i % 2))  # 0=landlord learner, 1=peasant team learner
        else:
            game_opp_model.append(-1)
            game_learner_role.append(-1)

    recs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, int, int, int, np.ndarray, bool]] = []
    # (s, h, hv, a, av, r, god, game_i, seat, m_taken, logp_old, pass_flag, pi_vec, is_learner)
    overtake_opp = 0
    overtake_cnt = 0
    bomb_moves = 0
    total_moves = 0

    active = list(range(n_games))
    while active:
        # Group active engines by which model acts on this turn.
        by_model: dict[int, list[int]] = {}
        for gi in active:
            e = engines[gi]
            opp_m = game_opp_model[gi]
            if opp_m < 0:
                mid = -1
            else:
                learner_is_l = game_learner_role[gi] == 0
                is_l_turn = e.turn == 0
                mid = -1 if (learner_is_l == is_l_turn) else opp_m
            by_model.setdefault(mid, []).append(gi)

        for mid, gids in by_model.items():
            net = actor if mid == -1 else pool_models[mid]
            m_list = [engines[gi].num_legal() for gi in gids]
            max_m = max(m_list)
            h_cap, m_cap = _bucket_cap(max_hist, max_m)
            # Clip rare extreme opening hands (>max_act) cleanly during rollout sampling.
            b = len(gids)
            s_arr = np.zeros((b, _core.DL_STATIC_FEATS), dtype=np.float32)
            h_arr = np.zeros((b, h_cap, _core.DL_HIST_DIM), dtype=np.float32)
            hv_arr = np.zeros((b, h_cap), dtype=bool)
            a_arr = np.zeros((b, m_cap, _core.DL_ACT_DIM), dtype=np.float32)
            av_arr = np.zeros((b, m_cap), dtype=bool)
            r_arr = np.zeros((b, _core.DL_RULE_DIM), dtype=np.float32)
            god_arr = np.zeros((b, _core.DL_GOD_STATIC_DIM), dtype=np.float32)

            for bi, gi in enumerate(gids):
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
                if mid == -1:
                    god_arr[bi] = e.encode_god()

            logits, _, _ = net(
                mx.array(s_arr).astype(mx.bfloat16),
                mx.array(h_arr).astype(mx.bfloat16),
                mx.array(a_arr).astype(mx.bfloat16),
                mx.array(r_arr).astype(mx.bfloat16),
                mx.array(hv_arr),
                mx.array(av_arr),
                num_loops=loops,
            )
            lf = np.asarray(logits.astype(mx.float32))
            for bi, gi in enumerate(gids):
                e = engines[gi]
                m = min(m_list[bi], m_cap)
                row_l = lf[bi, :m] / max(1e-3, temperature)
                row_l = row_l - row_l.max()
                p = np.exp(row_l)
                p /= p.sum()
                act = int(rng.choice(m, p=p))
                total_moves += 1
                if a_arr[bi, act, 20] > 0.5:
                    bomb_moves += 1
                # Synergy diagnostic: peasant overtaking teammate when not immediately winning
                has_overtake = np.any(a_arr[bi, :m, 31] > 0.5)
                if has_overtake and a_arr[bi, act, 23] < 0.5:
                    overtake_opp += 1
                    if a_arr[bi, act, 31] > 0.5:
                        overtake_cnt += 1

                if mid == -1 and m <= max_act:
                    # Store padded up to max_act for uniform numpy arrays; bucketing trims it back at train time!
                    a_pad = np.zeros((max_act, _core.DL_ACT_DIM), dtype=np.float16)
                    av_pad = np.zeros((max_act,), dtype=bool)
                    pi_pad = np.zeros((max_act,), dtype=np.float16)
                    pass_pad = np.zeros((max_act,), dtype=bool)
                    a_pad[:m] = a_arr[bi, :m].astype(np.float16)
                    av_pad[:m] = True
                    pi_pad[:m] = p.astype(np.float16)
                    pass_pad[:m] = a_arr[bi, :m, 19] > 0.5
                    # Pad right-aligned history to max_hist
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
                        float(e.turn),
                        act,
                        float(np.log(max(p[act], 1e-8))),
                        int(e.turn),
                        pi_pad,
                        pass_pad,
                    ))
                e.step_index(act)

        active = [gi for gi in active if not engines[gi].over]

    # Attach exact game outcomes
    n = len(recs)
    s_out = np.stack([r[0] for r in recs])
    h_out = np.stack([r[1] for r in recs])
    hv_out = np.stack([r[2] for r in recs])
    a_out = np.stack([r[3] for r in recs])
    av_out = np.stack([r[4] for r in recs])
    r_out = np.stack([r[5] for r in recs])
    g_out = np.stack([r[6] for r in recs])
    act_out = np.array([r[9] for r in recs], dtype=np.int32)
    logp_out = np.array([r[10] for r in recs], dtype=np.float32)
    seat_out = np.array([r[11] for r in recs], dtype=np.int8)
    pi_out = np.stack([r[12] for r in recs])
    pass_out = np.stack([r[13] for r in recs])
    wp_out = np.array([engines[r[7]].win_target(r[11]) for r in recs], dtype=np.float32)
    ev_out = np.array([engines[r[7]].payoff(r[11]) for r in recs], dtype=np.float32)

    springs = sum(1 for e in engines if e.is_spring())
    stats = {
        "n_pos": float(n),
        "avg_len": total_moves / max(1, n_games),
        "bomb_rate": bomb_moves / max(1, total_moves),
        "overtake_rate": overtake_cnt / max(1, overtake_opp),
        "spring_rate": springs / max(1, n_games),
        "l_wp": sum(1 for e in engines if e.winner == 0) / max(1, n_games),
    }
    return {
        "s": s_out, "h": h_out, "hv": hv_out, "a": a_out, "av": av_out,
        "r": r_out, "god": g_out, "act": act_out, "logp": logp_out,
        "seat": seat_out, "pi": pi_out, "is_pass": pass_out,
        "wp": wp_out, "ev": ev_out,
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
    p.add_argument("--mode", choices=["e0", "e1", "e2", "e3", "e4"], required=True)
    p.add_argument("--init-ckpt", default="runs/m1_2_mlx_sweep/DL_d32_K3_mlx.npz")
    p.add_argument("--out-dir", default="")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--max-act", type=int, default=96)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--games-per-iter", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--cf-weight", type=float, default=0.5, help="Blend weight for CF adv vs MC residual (1.0=pure CF)")
    p.add_argument("--critic-warmup", type=int, default=0, help="Critic-only warmup iters before Actor updates")
    p.add_argument("--critic-epochs", type=int, default=2, help="Critic passes per warmup/train iter")
    p.add_argument("--critic-save", default="", help="Optional path to save warmed-up God Critic")
    p.add_argument("--critic-load", default="", help="Optional path to load pre-warmed God Critic")
    p.add_argument("--lr-actor", type=float, default=2.0e-5)
    p.add_argument("--lr-critic", type=float, default=8e-4)
    p.add_argument("--beta-align", type=float, default=0.15)
    p.add_argument("--kl-coef", type=float, default=0.08)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-deals", type=int, default=300)
    p.add_argument("--skip-init-eval", action="store_true")
    p.add_argument("--seed", type=int, default=202602)
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"runs/m2_{args.mode}_d{args.d_model}")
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

    use_god = args.mode in ("e1", "e2", "e3", "e4")
    use_pool = args.mode == "e4"
    critic: MlxGodCritic | None = None
    opt_critic: optim.AdamW | None = None
    if use_god:
        c_cfg = GodCriticConfig(
            god_static_dim=_core.DL_GOD_STATIC_DIM,
            hist_dim=_core.DL_HIST_DIM,
            act_dim=_core.DL_ACT_DIM,
            rule_dim=_core.DL_RULE_DIM,
            max_hist=args.max_hist,
            d_model=max(64, args.d_model),
            num_heads=4,
            actor_embed_dim=args.d_model,
        )
        critic = MlxGodCritic(c_cfg, use_fused_msl=True)
        if args.critic_load:
            critic.load_weights(args.critic_load)
            print(f"[M2 {args.mode.upper()}] Loaded pre-warmed God Critic <- {args.critic_load}", flush=True)
        opt_critic = optim.AdamW(learning_rate=args.lr_critic, weight_decay=1e-4)

    est_steps_per_iter = max(8, math.ceil((args.games_per_iter * 34) / max(1, args.batch_size)))
    lr_sched = optim.cosine_decay(args.lr_actor, max(1, args.iters * est_steps_per_iter), end=args.lr_actor * 0.2)
    opt_actor = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    # Historical snapshot pool for E4 (stores actor-only copies).
    pool_models: list[MlxDouLoopNet] = []
    if use_pool:
        snap = MlxDouLoopNet(cfg, use_fused_msl=True)
        snap.load_weights(args.init_ckpt)
        pool_models.append(snap)

    teachers = DualTeacherBundle()
    spec = BucketSpec(((24, 16), (32, 32), (48, 48), (64, 96)))
    n_actor_params = sum(int(np.prod(v.shape)) for _, v in tree_flatten(actor.parameters()))
    print(
        f"[M2 {args.mode.upper()}] init={args.init_ckpt} | Actor={n_actor_params:,} (God={'ON' if use_god else 'OFF'}, Pool={'ON' if use_pool else 'OFF'}) "
        f"| iters={args.iters} warmup={args.critic_warmup} games/it={args.games_per_iter} B={args.batch_size} "
        f"lr={args.lr_actor:.1e} kl={args.kl_coef} ent={args.ent_coef} cf_w={args.cf_weight} top_k={args.top_k}",
        flush=True,
    )

    if args.eval_deals > 0 and not args.skip_init_eval:
        ev0 = _eval_vs_teachers(actor, teachers, args.eval_deals, args.max_hist, args.loops)
        print(
            f"  [Iter 000 Eval {args.eval_deals*2}g] "
            f"PDC: {100*ev0['PDC']['wp']:.1f}% ({ev0['PDC']['adp']:+.3f}) [L={100*ev0['PDC']['wp_l']:.1f}% P={100*ev0['PDC']['wp_p']:.1f}% ot={100*ev0['PDC']['overtake']:.1f}%] | "
            f"DZ: {100*ev0['DZ']['wp']:.1f}% ({ev0['DZ']['adp']:+.3f}) [L={100*ev0['DZ']['wp_l']:.1f}% P={100*ev0['DZ']['wp_p']:.1f}%]",
            flush=True,
        )

    def _critic_loss(m, god_s, h, hv, a, av, r, act_idx, wp, ev_sym):
        q_wp, q_ev, _ = m(god_s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16), hv, av)
        rows = mx.arange(act_idx.shape[0])
        qw = q_wp.astype(mx.float32)[rows, act_idx]
        qe = q_ev.astype(mx.float32)[rows, act_idx]
        wp_loss = (mx.maximum(qw, 0.0) - qw * wp + mx.log1p(mx.exp(-mx.abs(qw)))).mean()
        ev_loss = mx.mean((qe - ev_sym) ** 2)
        return wp_loss + 0.5 * ev_loss, (wp_loss, ev_loss)

    def _actor_loss(m, s, h, hv, a, av, r, act_idx, adv, wp, ev_sym, old_lp, god_q_prob, god_emb, beta_align):
        logits, wp_l, ev_p, st_out = _forward_actor_with_state(
            m, s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, args.loops,
        )
        lf = logits.astype(mx.float32)
        lse = mx.logsumexp(lf, axis=-1, keepdims=True)
        lp = lf - lse
        probs = mx.exp(mx.where(av, lp, -30.0))
        rows = mx.arange(act_idx.shape[0])
        act_lp = lp[rows, act_idx]

        # Clipped PPO surrogate
        ratio = mx.exp(mx.clip(act_lp - old_lp, -5.0, 5.0))
        surr1 = ratio * adv
        surr2 = mx.clip(ratio, 0.8, 1.2) * adv
        pg_loss = -mx.minimum(surr1, surr2).mean()

        if args.mode == "e1":
            # Pure God-policy distillation (tests imitation trap)
            pol_loss = -mx.sum(mx.where(av, god_q_prob * lp, 0.0), axis=-1).mean()
        else:
            pol_loss = pg_loss

        ent = -mx.sum(mx.where(av, probs * lp, 0.0), axis=-1).mean()
        wpf = wp_l.astype(mx.float32)
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wp + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        ev_loss = mx.mean((ev_p.astype(mx.float32) - ev_sym) ** 2)

        # Gentle KL anchor to M1.2 start to avoid wild collapse in short runs
        ref_logits, _, _ = ref_actor(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=args.loops,
        )
        rlf = ref_logits.astype(mx.float32)
        rlp = rlf - mx.logsumexp(rlf, axis=-1, keepdims=True)
        kl = mx.sum(mx.where(av, probs * (lp - rlp), 0.0), axis=-1).mean()

        align_loss = mx.array(0.0, dtype=mx.float32)
        if args.mode == "e2" and beta_align > 0.0:
            align_loss = mx.mean((st_out.astype(mx.float32) - mx.stop_gradient(god_emb.astype(mx.float32))) ** 2)

        total = pol_loss + 0.25 * wp_loss + 0.15 * ev_loss + args.kl_coef * kl - args.ent_coef * ent + beta_align * align_loss
        return total, (pol_loss, wp_loss, kl, ent, align_loss)

    t0_all = time.time()

    # Optional Stage 1: Critic-only warmup (Actor frozen so zero noise poisons Actor!)
    if critic is not None and opt_critic is not None and args.critic_warmup > 0:
        print(f"[M2 Warmup] Running {args.critic_warmup} critic-only iters ({args.critic_warmup * args.games_per_iter:,} games)...", flush=True)
        for wit in range(1, args.critic_warmup + 1):
            t_w = time.time()
            wb, wrs = _rollout_batch(
                actor, [], args.games_per_iter, args.max_hist, args.max_act,
                args.loops, seed0=args.seed + 500_000 + wit * 1000, rng=rng, use_pool=False, temperature=1.0,
            )
            w_ev_sym = _symlog_np(wb["ev"]).astype(np.float32)
            w_blists = build_bucket_index_lists(np.stack([wb["hv"].sum(axis=1), wb["av"].sum(axis=1)], axis=1), spec)
            wc_acc = 0.0
            wc_steps = 0
            for _ce in range(max(1, args.critic_epochs)):
                for _bi_id, (hc, mc), idxs in iter_bucket_batches(w_blists, spec, args.batch_size, rng, drop_last=False):
                    if len(idxs) < 16:
                        continue
                    (cl, _), grads = nn.value_and_grad(critic, _critic_loss)(
                        critic,
                        mx.array(wb["god"][idxs]),
                        mx.array(wb["h"][idxs, -hc:, :]),
                        mx.array(wb["hv"][idxs, -hc:]),
                        mx.array(wb["a"][idxs, :mc, :]),
                        mx.array(wb["av"][idxs, :mc]),
                        mx.array(wb["r"][idxs]),
                        mx.array(wb["act"][idxs]),
                        mx.array(wb["wp"][idxs]),
                        mx.array(w_ev_sym[idxs]),
                    )
                    grads, _ = optim.clip_grad_norm(grads, 1.0)
                    opt_critic.update(critic, grads)
                    mx.eval(critic.state, opt_critic.state, cl)
                    wc_acc += float(cl.item())
                    wc_steps += 1
            if wit == 1 or wit % 5 == 0 or wit == args.critic_warmup:
                print(
                    f"  [Warmup {wit:02d}/{args.critic_warmup}] c_loss={wc_acc/max(1,wc_steps):.4f} "
                    f"({int(wrs['n_pos'])} pos, {time.time()-t_w:.1f}s)",
                    flush=True,
                )
        if args.critic_save:
            Path(args.critic_save).parent.mkdir(parents=True, exist_ok=True)
            critic.save_weights(args.critic_save)
            print(f"[M2 Warmup] Saved warmed God Critic -> {args.critic_save}", flush=True)

    if args.iters <= 0:
        print(f"[M2 {args.mode.upper()}] iters=0 (warmup-only finished in {time.time()-t0_all:.1f}s)", flush=True)
        return

    for it in range(1, args.iters + 1):
        t_it = time.time()
        batch, rstats = _rollout_batch(
            actor, pool_models, args.games_per_iter, args.max_hist, args.max_act,
            args.loops, seed0=args.seed + it * 1000, rng=rng, use_pool=use_pool, temperature=1.0,
        )
        t_roll = time.time() - t_it

        n = batch["s"].shape[0]
        ev_sym = _symlog_np(batch["ev"]).astype(np.float32)
        # Scalar game return aligned with symlog scale for E0/E2
        ret_scalar = 0.6 * (2.0 * batch["wp"] - 1.0) + 0.4 * np.tanh(ev_sym / 1.5)

        h_lens = batch["hv"].sum(axis=1)
        m_lens = batch["av"].sum(axis=1)
        bucket_lists = build_bucket_index_lists(np.stack([h_lens, m_lens], axis=1), spec)

        # 1) Update God Critic (if enabled)
        c_loss_acc = 0.0
        c_steps = 0
        if critic is not None and opt_critic is not None:
            for _ce in range(max(1, args.critic_epochs)):
                for _bi_id, (hc, mc), idxs in iter_bucket_batches(bucket_lists, spec, args.batch_size, rng, drop_last=False):
                    if len(idxs) < 16:
                        continue
                    g_s = mx.array(batch["god"][idxs])
                    h_s = mx.array(batch["h"][idxs, -hc:, :])
                    hv_s = mx.array(batch["hv"][idxs, -hc:])
                    a_s = mx.array(batch["a"][idxs, :mc, :])
                    av_s = mx.array(batch["av"][idxs, :mc])
                    r_s = mx.array(batch["r"][idxs])
                    act_s = mx.array(batch["act"][idxs])
                    wp_s = mx.array(batch["wp"][idxs])
                    ev_s = mx.array(ev_sym[idxs])
                    (cl, _), grads = nn.value_and_grad(critic, _critic_loss)(critic, g_s, h_s, hv_s, a_s, av_s, r_s, act_s, wp_s, ev_s)
                    grads, _ = optim.clip_grad_norm(grads, 1.0)
                    opt_critic.update(critic, grads)
                    mx.eval(critic.state, opt_critic.state, cl)
                    c_loss_acc += float(cl.item())
                    c_steps += 1

        # 2) Compute advantages (and optional E1 Q_god targets / E2 embeddings)
        adv_all = np.zeros(n, dtype=np.float32)
        god_q_prob_all = np.zeros((n, args.max_act), dtype=np.float32)
        god_emb_all = np.zeros((n, args.d_model), dtype=np.float32)

        if args.mode in ("e0", "e2"):
            # Blind baseline from actor's own WP+EV heads
            for st in range(0, n, 512):
                ed = min(n, st + 512)
                _, wp_l, ev_p = actor(
                    mx.array(batch["s"][st:ed]).astype(mx.bfloat16),
                    mx.array(batch["h"][st:ed]).astype(mx.bfloat16),
                    mx.array(batch["a"][st:ed]).astype(mx.bfloat16),
                    mx.array(batch["r"][st:ed]).astype(mx.bfloat16),
                    mx.array(batch["hv"][st:ed]),
                    mx.array(batch["av"][st:ed]),
                    num_loops=args.loops,
                )
                wp_pr = np.asarray(mx.sigmoid(wp_l.astype(mx.float32)))
                ev_pr = np.asarray(ev_p.astype(mx.float32))
                v_base = 0.6 * (2.0 * wp_pr - 1.0) + 0.4 * np.tanh(ev_pr / 1.5)
                adv_all[st:ed] = ret_scalar[st:ed] - v_base

        if critic is not None and args.mode in ("e1", "e2", "e3", "e4"):
            for _bi_id, (hc, mc), idxs in iter_bucket_batches(bucket_lists, spec, 512, np.random.default_rng(it), drop_last=False):
                q_wp, q_ev, st_emb = critic(
                    mx.array(batch["god"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["h"][idxs, -hc:, :]).astype(mx.bfloat16),
                    mx.array(batch["a"][idxs, :mc, :]).astype(mx.bfloat16),
                    mx.array(batch["r"][idxs]).astype(mx.bfloat16),
                    mx.array(batch["hv"][idxs, -hc:]),
                    mx.array(batch["av"][idxs, :mc]),
                )
                qw_np = np.asarray(mx.sigmoid(q_wp.astype(mx.float32)))
                qe_np = np.asarray(q_ev.astype(mx.float32))
                q_sc = 0.6 * (2.0 * qw_np - 1.0) + 0.4 * np.tanh(qe_np / 1.5)
                if args.mode == "e2":
                    god_emb_all[idxs] = np.asarray(st_emb.astype(mx.float32))
                elif args.mode == "e1":
                    av_m = batch["av"][idxs, :mc]
                    ql = np.where(av_m, q_sc / 0.15, -1e9)
                    ql = ql - ql.max(axis=1, keepdims=True)
                    qp = np.where(av_m, np.exp(ql), 0.0)
                    qp /= np.maximum(qp.sum(axis=1, keepdims=True), 1e-8)
                    god_q_prob_all[idxs, :mc] = qp
                else:
                    # E3 / E4: Turn-based top-k counterfactual advantage + Monte-Carlo blend
                    cf_adv, cf_base = compute_cf_advantage_np(
                        q_sc,
                        batch["pi"][idxs, :mc].astype(np.float32),
                        batch["av"][idxs, :mc],
                        batch["act"][idxs],
                        batch["is_pass"][idxs, :mc],
                        top_k=args.top_k,
                    )
                    # Blend CF advantage with action-independent baseline-subtracted MC return residual
                    adv_all[idxs] = args.cf_weight * cf_adv + (1.0 - args.cf_weight) * (ret_scalar[idxs] - cf_base)

        # Normalize advantage across the rollout
        if args.mode != "e1":
            adv_all = np.clip((adv_all - adv_all.mean()) / (adv_all.std() + 1e-6), -3.0, 3.0).astype(np.float32)

        # Anneal E2 alignment weight to zero by end of training
        beta_now = args.beta_align * max(0.0, 1.0 - it / max(1, args.iters)) if args.mode == "e2" else 0.0

        # 3) Update Actor
        pl_s = kl_s = en_s = al_s = 0.0
        a_steps = 0
        for _bi_id, (hc, mc), idxs in iter_bucket_batches(bucket_lists, spec, args.batch_size, rng, drop_last=False):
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
                mx.array(adv_all[idxs]),
                mx.array(batch["wp"][idxs]),
                mx.array(ev_sym[idxs]),
                mx.array(batch["logp"][idxs]),
                mx.array(god_q_prob_all[idxs, :mc]),
                mx.array(god_emb_all[idxs]),
                beta_now,
            )
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt_actor.update(actor, grads)
            mx.eval(actor.state, opt_actor.state, tot_l, *aux)
            pl_s += float(aux[0].item())
            kl_s += float(aux[2].item())
            en_s += float(aux[3].item())
            al_s += float(aux[4].item())
            a_steps += 1

        if use_pool and it % 10 == 0:
            snap_path = out_dir / f"_pool_{it:03d}.npz"
            actor.save_weights(str(snap_path))
            snap = MlxDouLoopNet(cfg, use_fused_msl=True)
            snap.load_weights(str(snap_path))
            pool_models.append(snap)
            if len(pool_models) > 5:
                pool_models.pop(0)

        if it == 1 or it % 5 == 0 or it == args.iters:
            print(
                f"  [It {it:03d}/{args.iters}] roll={t_roll:.1f}s ({int(rstats['n_pos'])} pos, avg={rstats['avg_len']:.1f}, "
                f"bomb={100*rstats['bomb_rate']:.1f}%, ot={100*rstats['overtake_rate']:.1f}%) | "
                f"pol={pl_s/max(1,a_steps):+.4f} kl={kl_s/max(1,a_steps):.4f} ent={en_s/max(1,a_steps):.3f} "
                f"c={c_loss_acc/max(1,c_steps):.4f} ({time.time()-t_it:.1f}s)",
                flush=True,
            )

        if args.eval_deals > 0 and (it % args.eval_every == 0 or it == args.iters):
            ev = _eval_vs_teachers(actor, teachers, args.eval_deals, args.max_hist, args.loops)
            print(
                f"  --> [Iter {it:03d} Eval {args.eval_deals*2}g] "
                f"PDC: {100*ev['PDC']['wp']:.1f}% ({ev['PDC']['adp']:+.3f}) [L={100*ev['PDC']['wp_l']:.1f}% P={100*ev['PDC']['wp_p']:.1f}% ot={100*ev['PDC']['overtake']:.1f}%] | "
                f"DZ: {100*ev['DZ']['wp']:.1f}% ({ev['DZ']['adp']:+.3f}) [L={100*ev['DZ']['wp_l']:.1f}% P={100*ev['DZ']['wp_p']:.1f}%]",
                flush=True,
            )

    # STRICT ISOLATION: save ACTOR-ONLY checkpoint.
    actor_ckpt = out_dir / f"actor_{args.mode}_latest.npz"
    actor.save_weights(str(actor_ckpt))
    print(f"[M2 {args.mode.upper()}] Saved ACTOR-ONLY checkpoint -> {actor_ckpt} (total {time.time()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
