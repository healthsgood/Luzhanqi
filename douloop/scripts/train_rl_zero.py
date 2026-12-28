"""Next-gen Apple Silicon (M3 Max / M1 Max) pure RL-Zero PPO engine for 3P DouDizhu.

Supports both:
  - `feat_ver=2` (`182/32`, backward-compatible with all existing v2 runs & checkpoints)
  - `feat_ver=3` (`479/80`, `4x15` thermometer, PDC-grade structure, `full30` 5-class belief CE
    strictly masked to both-opponents-hidden states, `weak-tm-prob` ad-hoc peasant cooperation,
    default `max_actions=128`, unified `open_vgod` baseline)

Architecture highlights:
  - Multi-threaded Rust `DouLoopEnvBatch` / `DouLoopV3EnvBatch` with zero-copy PyBytes -> np.frombuffer.
  - Automatic forced-move (`m == 1`) skip in Rust (~15-20% fewer GPU calls).
  - 100% MLX GPU batched rollout in BF16 with dynamic bucket caps & dual Metal fused kernels.
  - Exact T=1.0 categorical sampling (Gumbel-max on GPU) avoiding PPO importance-ratio collapse.
  - Coarsely bucketed gather for league opponents (eliminates 2x full-batch waste without recompile thrashing).
  - Optional training-only belief auxiliary head (`--belief-coef`) strictly stripped on save.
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
from mlx.utils import tree_flatten, tree_map
import numpy as np

from douloop import _core
from douloop.zero_model import DouLoopZeroNet, ZeroConfig, build_actor_core, build_zero_config
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


def _ceil_cap(val: int, caps: tuple[int, ...]) -> int:
    for c in caps:
        if val <= c:
            return c
    return caps[-1]


def _make_caps(base: tuple[int, ...], top: int) -> tuple[int, ...]:
    vals = sorted({c for c in base if c < top} | {top})
    return tuple(vals)


def _param_count(mod: nn.Module) -> int:
    return sum(int(np.prod(v.shape)) for _, v in tree_flatten(mod.parameters()))


def _to_bf16(x):
    return x.astype(mx.bfloat16) if isinstance(x, mx.array) and x.dtype == mx.float32 else x


def _sync_bf16(dst: nn.Module, src: nn.Module) -> None:
    dst.update(tree_map(_to_bf16, src.parameters()))
    mx.eval(dst.state)


def _unpack_obs_v2(raw, b: int, hc: int, mc: int):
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


def _unpack_obs_v3(raw, env, b: int, hc: int, mc: int, belief_mode: str):
    sb, hb, hvb, ab, avb, rb, seatb, bf_u8, max_h, max_m = raw
    s = np.frombuffer(sb, dtype=np.float32).reshape(b, _core.DL3_STATIC_DIM)
    h = np.frombuffer(hb, dtype=np.float32).reshape(b, hc, _core.DL_HIST_DIM)
    hv = np.frombuffer(hvb, dtype=np.uint8).reshape(b, hc).astype(bool)
    a = np.frombuffer(ab, dtype=np.float32).reshape(b, mc, _core.DL3_ACT_DIM)
    av = np.frombuffer(avb, dtype=np.uint8).reshape(b, mc).astype(bool)
    r = np.frombuffer(rb, dtype=np.float32).reshape(b, _core.DL_RULE_DIM)
    seat = np.frombuffer(seatb, dtype=np.uint8).reshape(b)
    if belief_mode == "full30":
        bf = np.frombuffer(bf_u8, dtype=np.uint8).reshape(b, _core.DL3_BELIEF_FULL_DIM)
    else:
        bf = np.frombuffer(env.last_belief_basic(), dtype=np.float32).reshape(b, _core.DL3_BELIEF_BASIC_DIM)
    return s, h, hv, a, av, r, seat, bf, int(max_h), int(max_m)


def _patch_open_v2_mx(s: mx.array, r: mx.array, od: mx.array) -> tuple[mx.array, mx.array]:
    """GPU-side open-state patch for v2 `open_vgod` baseline (`od: [B, 30]`)."""
    ones2 = mx.ones((s.shape[0], 2), dtype=s.dtype)
    s_o = mx.concatenate(
        [s[:, :45], od[:, 0:15].astype(s.dtype), s[:, 60:75], od[:, 15:30].astype(s.dtype), s[:, 90:118], ones2, s[:, 120:]],
        axis=-1,
    )
    r_o = mx.concatenate([r[:, :2], mx.ones((r.shape[0], 1), dtype=r.dtype), r[:, 3:]], axis=-1)
    return s_o, r_o


def _patch_open_v3_mx(s: mx.array, r: mx.array, od: mx.array) -> tuple[mx.array, mx.array]:
    """GPU-side open-state patch for v3 `open_vgod` baseline (`od: [B, 120]`)."""
    ones2 = mx.ones((s.shape[0], 2), dtype=s.dtype)
    s_o = mx.concatenate(
        [s[:, :305], od[:, 0:120].astype(s.dtype), s[:, 425:476], ones2, s[:, 478:]],
        axis=-1,
    )
    r_o = mx.concatenate([r[:, :2], mx.ones((r.shape[0], 1), dtype=r.dtype), r[:, 3:]], axis=-1)
    return s_o, r_o


def _compute_belief_loss_mx(
    blg: mx.array,
    belief_t: mx.array,
    s: mx.array,
    feat_ver: int,
    belief_mode: str,
) -> tuple[mx.array, mx.array]:
    """Strictly masked belief loss: ZERO gradient on any state with a revealed opponent.

    In 3P DouDizhu, knowing even 1 opponent's hand determines the other via `others - revealed`,
    so we mask strictly to `(open_next == 0) & (open_prev == 0)`.
    For `full30`, we additionally mask out impossible ranks where `others[r] == 0`.
    """
    if feat_ver == 3:
        blind_mask = (s[:, 476] < 0.5) & (s[:, 477] < 0.5)
    else:
        blind_mask = (s[:, 118] < 0.5) & (s[:, 119] < 0.5)
    blind_f = blind_mask.astype(mx.float32)
    blind_frac = mx.mean(blind_f)

    if belief_mode == "full30":
        # v3 `tok_pool` starts at offset 122; first 15 dims are `others[r] >= 1`.
        others_pos = (s[:, 122:137] > 0.5).astype(mx.float32)
        rank_mask = mx.concatenate([others_pos, others_pos], axis=-1)  # (B, 30)
        cell_mask = blind_f[:, None] * rank_mask
        blf = blg.astype(mx.float32)
        lsm = blf - mx.logsumexp(blf, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(lsm, belief_t.astype(mx.int32)[:, :, None], axis=-1).squeeze(-1)
        b_loss = mx.sum(nll * cell_mask) / mx.maximum(mx.sum(cell_mask), 1.0)
        return b_loss, blind_frac

    bf = blg.astype(mx.float32)
    bce = mx.maximum(bf, 0.0) - bf * belief_t.astype(mx.float32) + mx.log1p(mx.exp(-mx.abs(bf)))
    cell_mask = blind_f[:, None] * mx.ones_like(bce)
    b_loss = mx.sum(bce * cell_mask) / mx.maximum(mx.sum(cell_mask), 1.0)
    return b_loss, blind_frac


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


def _select_league_assignment(
    rng: np.random.Generator,
    recent_pool: deque[str],
    milestone_pool: list[str],
    league_prob: float,
    weak_tm_prob: float,
) -> tuple[str, str]:
    """Returns `(lg_mode, opp_path)` where `lg_mode` is one of `''`, `'L'`, `'P'`, `'P1'`, `'P2'`.

    - `'P1'` / `'P2'` replace only ONE Peasant seat with an earlier weak snapshot (Ad-hoc coop!).
    - `'L'` / `'P'` replace the full Landlord or Peasant side with a league snapshot.
    """
    if not recent_pool and not milestone_pool:
        return "", ""
    u = float(rng.random())
    if u < weak_tm_prob:
        lg_mode = "P1" if rng.random() < 0.5 else "P2"
        # Pick strictly from the earlier half of snapshots so teammate is genuinely weaker/earlier.
        # Avoid locking 100% of weak-tm games onto random `snap_0000` during it=100..299.
        if len(milestone_pool) in (2, 3) and rng.random() < 0.85:
            return lg_mode, milestone_pool[1]
        if len(milestone_pool) >= 2:
            early = milestone_pool[: max(1, len(milestone_pool) // 2)]
        elif milestone_pool:
            early = milestone_pool
        else:
            rlist = list(recent_pool)
            early = rlist[: max(1, len(rlist) // 2)]
        return lg_mode, early[int(rng.integers(0, len(early)))]
    if u < weak_tm_prob + league_prob:
        lg_mode = "L" if rng.random() < 0.5 else "P"
        pick_pool = list(recent_pool) if (recent_pool and rng.random() < 0.6) else milestone_pool
        return lg_mode, pick_pool[int(rng.integers(0, len(pick_pool)))]
    return "", ""


def _league_opp_mask(seat: np.ndarray, lg_mode: str) -> np.ndarray:
    if lg_mode == "L":
        return seat == 0
    if lg_mode == "P":
        return seat != 0
    if lg_mode == "P1":
        return seat == 1
    if lg_mode == "P2":
        return seat == 2
    return np.zeros(seat.shape[0], dtype=bool)


def _eval_vs_teachers(
    model,
    teachers,
    deals: int,
    max_hist: int,
    loops: int,
    seed0: int = 90000,
    raw_only: bool = False,
    feat_ver: int = 2,
):
    import torch

    act_dim = _core.DL3_ACT_DIM if feat_ver == 3 else _core.DL_ACT_DIM

    def s_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        if feat_ver == 3:
            s_v, h_v, a_v, r_v = e.encode_douloop_v3(max_hist)
        else:
            s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
        s_arr = np.asarray(s_v, dtype=np.float32)[None, :].copy()
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(1, max_hist, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=2) > 0
        a_arr = np.asarray(a_v, dtype=np.float32).reshape(1, m, act_dim).copy()
        if raw_only and feat_ver == 2:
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
    p.add_argument("--feat-ver", type=int, choices=(2, 3), default=2, help="Feature/encoder version: 2 (legacy 182/32) or 3 (479/80 thermometer)")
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
    p.add_argument("--max-actions", type=int, default=0, help="0=auto (96 for v2, 128 for v3)")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak LR (recommend ~8e-5 for warm-start, 3e-4 for 0-start)")
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ent-coef-start", type=float, default=0.025)
    p.add_argument("--ent-coef-end", type=float, default=0.008)
    p.add_argument("--vf-coef", type=float, default=0.35)
    p.add_argument("--kl-ref-coef", type=float, default=0.0, help=">0 adds frozen KL(pi || pi_ref) anchor to --init-npz (recommended 0.02-0.05 for RL-from-distill)")
    p.add_argument("--belief-coef", type=float, default=0.0, help=">0 enables training-only belief head (0=off)")
    p.add_argument("--belief-mode", choices=("auto", "basic6", "full30"), default="auto", help="auto: full30 for v3, basic6 for v2")
    p.add_argument("--adp-w", type=float, default=0.5, help="Blend between Win (1-adp_w) and clipped ADP/2 (adp_w)")
    p.add_argument("--spring-double", action="store_true", help="Enable x2 Spring/Anti-Spring multiplier")
    p.add_argument("--critic-type", choices=("blind", "open_vgod"), default="blind", help="blind V_actor or unified open-card V_open baseline")
    p.add_argument("--open-prob", type=float, default=0.0, help="Fraction of native open-card games (0.20 = 50% all-open, 25% L-open, 25% P-open)")
    p.add_argument("--raw-only", action="store_true", help="[v2 only] Zero out domain features")
    p.add_argument("--league-prob", type=float, default=0.30, help="Fraction of iters using a snapshot opponent for 1 side (L or P)")
    p.add_argument("--weak-tm-prob", type=float, default=-1.0, help="Fraction of iters replacing 1 Peasant seat with an earlier weak snapshot (-1=auto: 0.12 for v3, 0 for v2)")
    p.add_argument("--snap-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=0, help="0=skip teacher eval; >0 evaluates every N iters")
    p.add_argument("--eval-deals", type=int, default=250, help="Paired deals/opp during periodic eval")
    p.add_argument("--seed", type=int, default=202699)
    p.add_argument("--amp-bf16", action="store_true", help="True mixed-precision AMP: FP32 master weights + BF16 compute (100% fused Metal kernels incl. 128x128)")
    p.add_argument("--no-fused-msl", dest="fused_msl", action="store_false")
    p.set_defaults(fused_msl=True)
    args = p.parse_args()

    feat_ver = args.feat_ver
    if args.raw_only and feat_ver != 2:
        raise ValueError("--raw-only is only supported for --feat-ver 2; DouLoop v3 always uses domain features.")
    belief_mode = ("full30" if feat_ver == 3 else "basic6") if args.belief_mode == "auto" else args.belief_mode
    if belief_mode == "full30" and feat_ver != 3:
        raise ValueError("--belief-mode full30 requires --feat-ver 3.")
    max_actions = args.max_actions if args.max_actions > 0 else (128 if feat_ver == 3 else 96)
    weak_tm_prob = args.weak_tm_prob if args.weak_tm_prob >= 0.0 else (0.12 if feat_ver == 3 else 0.0)
    od_dim = _core.DL3_OPEN_DELTA_DIM if feat_ver == 3 else _core.DL_OPEN_DELTA_DIM
    patch_open_mx = _patch_open_v3_mx if feat_ver == 3 else _patch_open_v2_mx

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zcfg: ZeroConfig = build_zero_config(
        args.preset,
        use_belief_head=(args.belief_coef > 0.0),
        feat_ver=feat_ver,
        belief_mode=belief_mode,
    )
    model = DouLoopZeroNet(zcfg, use_fused_msl=args.fused_msl)
    if args.init_npz:
        model.load_actor_weights(args.init_npz)
    n_params = _param_count(model.core)
    loops = zcfg.default_loops

    # True AMP: FP32 master weights + AdamW states, dedicated BF16 compute mirrors for zero upcasting.
    use_amp = bool(args.amp_bf16)
    amp_shell = DouLoopZeroNet(zcfg, use_fused_msl=args.fused_msl) if use_amp else model
    roll_actor = build_actor_core(zcfg, use_fused_msl=args.fused_msl) if use_amp else model.core
    if use_amp:
        _sync_bf16(amp_shell, model)
        _sync_bf16(roll_actor, model.core)

    # Separate frozen reference actor for optional KL-anchored PPO (RLHF / RL-from-distill).
    use_kl_ref = args.kl_ref_coef > 0.0
    if use_kl_ref and not args.init_npz:
        raise ValueError("--kl-ref-coef > 0 requires --init-npz as reference policy.")
    ref_actor = build_actor_core(zcfg, use_fused_msl=args.fused_msl) if use_kl_ref else None
    if ref_actor is not None:
        if use_amp:
            _sync_bf16(ref_actor, model.core)
        else:
            ref_actor.update(model.core.parameters())
            mx.eval(ref_actor.state)

    # Separate snapshot opponent net (single representative per iter -> zero batch fragmentation!).
    opp_model = build_actor_core(zcfg, use_fused_msl=args.fused_msl)
    if use_amp:
        _sync_bf16(opp_model, model.core)
    else:
        opp_model.update(model.core.parameters())
    recent_pool: deque[str] = deque(maxlen=8)
    milestone_pool: list[str] = []
    init_snap = str(out_dir / "snap_0000.npz")
    model.save_actor_weights(init_snap)
    milestone_pool.append(init_snap)

    use_open_vgod = args.critic_type == "open_vgod"
    env_open_prob = args.open_prob
    env_cls = _core.DouLoopV3EnvBatch if feat_ver == 3 else _core.DouLoopEnvBatch
    env = env_cls(
        batch_size=args.env_batch,
        max_hist=args.max_hist,
        max_actions=max_actions,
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
        f"[RL-Zero v{feat_ver}] preset={args.preset} d={zcfg.d_model} H={zcfg.num_heads} "
        f"arch={zcfg.num_prelude}+{zcfg.num_loop_blocks}x{loops}+{zcfg.num_postlude} "
        f"| Params={n_params:,} (INT8≈{n_params/1024:.0f} KB) | init={'0-start' if not args.init_npz else args.init_npz} "
        f"| envB={args.env_batch} thr={args.threads} maxA={max_actions} amp={'bf16' if use_amp else 'fp32'} critic={args.critic_type} open_p={env_open_prob} "
        f"belief={args.belief_coef}({belief_mode}) kl_ref={args.kl_ref_coef:.3f} adp_w={args.adp_w:.2f} lg={args.league_prob:.2f} wtm={weak_tm_prob:.2f} spring={args.spring_double} "
        f"raw_only={args.raw_only} | MLX={mx.default_device()}",
        flush=True,
    )

    # Compiled inference closures per (use_opp, hc, mc) for blazing rollout speed.
    h_caps = _make_caps((16, 24, 32, 48), args.max_hist)
    m_caps = _make_caps((16, 24, 32, 48, 64, 96), max_actions)
    b = args.env_batch
    opp_b_caps = _make_caps((128, 256, 384, 512, 768), b)
    infer_cache: dict[tuple[bool, int, int, int], Any] = {}
    vopen_cache: dict[tuple[int, int], Any] = {}

    def _get_vopen(bc: int, hc: int):
        key = (bc, hc)
        fn = vopen_cache.get(key)
        if fn is not None:
            return fn

        @partial(mx.compile, inputs=roll_actor.state)
        def _vfwd(s_o, h_i, r_o, hv_i):
            _, state_out, _, _ = roll_actor._encode_trunk(
                s_o.astype(mx.bfloat16), h_i.astype(mx.bfloat16), r_o.astype(mx.bfloat16), hv_i, num_loops=loops
            )
            return mx.stop_gradient(roll_actor.ev_head(state_out).squeeze(-1).astype(mx.float32))

        vopen_cache[key] = _vfwd
        return _vfwd

    def _run_gathered_vopen(idx: np.ndarray, s_np, h_sl, r_np, hv_sl, od_np, hc: int) -> np.ndarray:
        n = len(idx)
        bc = _ceil_cap(n, opp_b_caps)
        if bc == b and n == b:
            s_o_mx, r_o_mx = patch_open_mx(mx.array(s_np), mx.array(r_np), mx.array(od_np))
            return np.asarray(_get_vopen(b, hc)(s_o_mx, mx.array(h_sl), r_o_mx, mx.array(hv_sl)), dtype=np.float32)
        pidx = np.pad(idx, (0, bc - n), mode="edge")
        s_o_mx, r_o_mx = patch_open_mx(mx.array(s_np[pidx]), mx.array(r_np[pidx]), mx.array(od_np[pidx]))
        out = _get_vopen(bc, hc)(s_o_mx, mx.array(h_sl[pidx]), r_o_mx, mx.array(hv_sl[pidx]))
        return np.asarray(out[:n], dtype=np.float32)

    def _get_infer(use_opp: bool, bc: int, hc: int, mc: int):
        key = (use_opp, bc, hc, mc)
        fn = infer_cache.get(key)
        if fn is not None:
            return fn
        net = opp_model if use_opp else roll_actor

        @partial(mx.compile, inputs=net.state)
        def _fwd(s, h, a, r, hv, av, gumbel):
            lg, wp, ev = net(
                s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
                hv, av, num_loops=loops,
            )
            lf = lg.astype(mx.float32)
            lpr = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            act = mx.argmax(lpr + gumbel, axis=-1)
            old_lp = mx.take_along_axis(lpr, act[:, None], axis=-1).squeeze(-1)
            return act, old_lp, mx.sigmoid(wp.astype(mx.float32)), ev.astype(mx.float32)

        infer_cache[key] = _fwd
        return _fwd

    def _run_gathered_infer(use_opp: bool, idx: np.ndarray, s_np, h_sl, a_sl, r_np, hv_sl, av_sl, gumbel_np, hc: int, mc: int):
        n = len(idx)
        bc = _ceil_cap(n, opp_b_caps)
        if bc == b and n == b:
            return _get_infer(use_opp, b, hc, mc)(
                mx.array(s_np), mx.array(h_sl), mx.array(a_sl), mx.array(r_np),
                mx.array(hv_sl), mx.array(av_sl), mx.array(gumbel_np),
            )
        pidx = np.pad(idx, (0, bc - n), mode="edge")
        out = _get_infer(use_opp, bc, hc, mc)(
            mx.array(s_np[pidx]), mx.array(h_sl[pidx]), mx.array(a_sl[pidx]), mx.array(r_np[pidx]),
            mx.array(hv_sl[pidx]), mx.array(av_sl[pidx]), mx.array(gumbel_np[pidx]),
        )
        return tuple(o[:n] for o in out)

    # Compiled PPO train step closures per bucket shape (ent_c passed as runtime scalar -> compile once!).
    train_spec = BucketSpec(((24, 16), (32, 32), (48, 48), (args.max_hist, max_actions)))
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
        vf_loss = mx.mean((ev_pred.astype(mx.float32) - ret) ** 2)
        if use_open_vgod and od_t is not None:
            s_o, r_o = patch_open_mx(s.astype(mx.bfloat16), r.astype(mx.bfloat16), od_t.astype(mx.bfloat16))
            v_open = m.value_only(s_o, h.astype(mx.bfloat16), r_o, hv, num_loops=loops).astype(mx.float32)
            vf_loss = vf_loss + 0.5 * mx.mean((v_open - ret) ** 2)
        wpf = wp_logit.astype(mx.float32)
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wpt + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        kl = mx.mean(old_lp - new_lp)
        clip_frac = mx.mean((mx.abs(ratio - 1.0) > args.clip_eps).astype(mx.float32))
        total = pol_loss + args.vf_coef * vf_loss + 0.15 * wp_loss - ent_c_mx * ent
        if ref_actor is not None:
            ref_lg, _, _ = ref_actor(
                s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
                hv, av, num_loops=loops,
            )
            rlf = mx.stop_gradient(ref_lg.astype(mx.float32))
            ref_lpr = rlf - mx.logsumexp(rlf, axis=-1, keepdims=True)
            kl_ref = mx.sum(mx.where(av, pi * (lpr - ref_lpr), 0.0), axis=-1).mean()
            total = total + args.kl_ref_coef * kl_ref
        else:
            kl_ref = mx.array(0.0, dtype=mx.float32)
        if m.use_belief_head and blg is not None:
            b_loss, blind_frac = _compute_belief_loss_mx(blg, belief_t, s, feat_ver, belief_mode)
            total = total + args.belief_coef * b_loss
        else:
            b_loss = mx.array(0.0, dtype=mx.float32)
            blind_frac = mx.array(0.0, dtype=mx.float32)
        return total, (pol_loss, vf_loss, ent, kl, clip_frac, b_loss, blind_frac, kl_ref)

    def amp_loss_fn(params_fp32, s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, belief_t, od_t, ent_c_mx):
        amp_shell.update(tree_map(_to_bf16, params_fp32))
        return loss_fn(amp_shell, s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, belief_t, od_t, ent_c_mx)

    def _get_train_step(hc: int, mc: int):
        key = (hc, mc)
        fn = train_cache.get(key)
        if fn is not None:
            return fn

        if use_amp:
            @partial(mx.compile, inputs=train_state, outputs=train_state)
            def _step(s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx):
                (_, aux), grads = mx.value_and_grad(amp_loss_fn)(
                    model.trainable_parameters(), s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx
                )
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                return aux
        else:
            @partial(mx.compile, inputs=train_state, outputs=train_state)
            def _step(s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx):
                (_, aux), grads = nn.value_and_grad(model, loss_fn)(model, s, h, hv, a, av, r, act, old_lp, ret, wpt, adv, bt, od, ent_c_mx)
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                return aux

        train_cache[key] = _step
        return _step

    # Active per-slot trajectory buffers (store fp16 obs on CPU until slot terminates!)
    slot_traj: list[list[tuple]] = [[] for _ in range(b)]
    rng = np.random.default_rng(args.seed + 7)
    total_games = 0
    t_global = time.time()

    for it in range(1, args.iters + 1):
        frac = (it - 1) / max(1, args.iters - 1)
        ent_c = args.ent_coef_start + (args.ent_coef_end - args.ent_coef_start) * frac
        ent_c_mx = mx.array(ent_c, dtype=mx.float32)

        lg_mode, opp_path = _select_league_assignment(rng, recent_pool, milestone_pool, args.league_prob, weak_tm_prob)
        use_league = bool(lg_mode)
        if use_league:
            opp_model.load_weights(opp_path)
            if use_amp:
                _sync_bf16(opp_model, opp_model)

        t_roll = time.time()
        fin_s, fin_h, fin_hv, fin_a, fin_av, fin_r = [], [], [], [], [], []
        fin_act, fin_lp, fin_ret, fin_win, fin_val, fin_seat, fin_bf, fin_od = [], [], [], [], [], [], [], []
        games_it = 0
        l_wins = spring_cnt = bomb_sum = 0
        roll_steps = 0

        while games_it < args.target_games:
            raw = env.encode_batch()
            if feat_ver == 3:
                s, h, hv, a, av, r, seat, bf, max_h, max_m = _unpack_obs_v3(raw, env, b, args.max_hist, max_actions, belief_mode)
            else:
                s, h, hv, a, av, r, seat, bf, max_h, max_m = _unpack_obs_v2(raw, b, args.max_hist, max_actions)
                if args.raw_only:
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

            u = rng.uniform(1e-6, 1.0 - 1e-6, size=(b, mc)).astype(np.float32)
            gumbel_np = -np.log(-np.log(u))
            is_opp = _league_opp_mask(seat, lg_mode) if use_league else np.zeros(b, dtype=bool)
            opp_idx = np.nonzero(is_opp)[0]
            learn_idx = np.nonzero(~is_opp)[0]
            od_np = np.frombuffer(env.last_open_delta(), dtype=np.float32).reshape(b, od_dim) if use_open_vgod else None

            exec_act = np.zeros(b, dtype=np.int32)
            act_full = np.zeros(b, dtype=np.int32)
            lp_full = np.zeros(b, dtype=np.float32)
            ev_full = np.zeros(b, dtype=np.float32)

            if len(learn_idx) > 0:
                act_mx, lp_mx, _, ev_mx = _run_gathered_infer(False, learn_idx, s, h_sl, a_sl, r, hv_sl, av_sl, gumbel_np, hc, mc)
                act_l = np.asarray(act_mx, dtype=np.int32)
                lp_l = np.asarray(lp_mx, dtype=np.float32)
                act_full[learn_idx] = act_l
                lp_full[learn_idx] = lp_l
                exec_act[learn_idx] = act_l
                if use_open_vgod:
                    ev_full[learn_idx] = _run_gathered_vopen(learn_idx, s, h_sl, r, hv_sl, od_np, hc)
                else:
                    ev_full[learn_idx] = np.asarray(ev_mx, dtype=np.float32)

            if len(opp_idx) > 0:
                o_act_mx, _, _, _ = _run_gathered_infer(True, opp_idx, s, h_sl, a_sl, r, hv_sl, av_sl, gumbel_np, hc, mc)
                exec_act[opp_idx] = np.asarray(o_act_mx, dtype=np.int32)

            # Record only learner's moves (vectorized fp16 cast once per step, then slice copy!)
            bf_is_u8 = belief_mode == "full30"
            if len(learn_idx) > 0:
                if len(learn_idx) == b:
                    s_l = s.astype(np.float16)
                    h_l = h.astype(np.float16)
                    hv_l = hv
                    a_l = a.astype(np.float16)
                    av_l = av
                    r_l_arr = r.astype(np.float16)
                    bf_l = bf if bf_is_u8 else bf.astype(np.float16)
                    od_l = od_np.astype(np.float16) if use_open_vgod else None
                else:
                    s_l = s[learn_idx].astype(np.float16)
                    h_l = h[learn_idx].astype(np.float16)
                    hv_l = hv[learn_idx]
                    a_l = a[learn_idx].astype(np.float16)
                    av_l = av[learn_idx]
                    r_l_arr = r[learn_idx].astype(np.float16)
                    bf_l = bf[learn_idx] if bf_is_u8 else bf[learn_idx].astype(np.float16)
                    od_l = od_np[learn_idx].astype(np.float16) if use_open_vgod else None
                for k, i in enumerate(learn_idx):
                    slot_traj[i].append((
                        s_l[k].copy(),
                        h_l[k].copy(),
                        hv_l[k].copy(),
                        a_l[k].copy(),
                        av_l[k].copy(),
                        r_l_arr[k].copy(),
                        int(act_full[i]),
                        float(lp_full[i]),
                        float(ev_full[i]),
                        int(seat[i]),
                        bf_l[k].copy(),
                        od_l[k].copy() if use_open_vgod else None,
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
        bf_np = np.stack(fin_bf, axis=0) if belief_mode == "full30" else np.stack(fin_bf, axis=0).astype(np.float32)
        od_all_np = np.stack(fin_od, axis=0) if use_open_vgod else None

        adv_np = ret_np - val_np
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
        pl_s = vf_s = ent_s = kl_s = cf_s = bf_s = bl_s = kr_s = 0.0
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
                    mx.array(od_all_np[bi_np]) if use_open_vgod else mx.zeros((len(bi_np), od_dim), dtype=mx.float16),
                    ent_c_mx,
                )
                mx.eval(train_state, aux)
                pl_s += float(aux[0].item())
                vf_s += float(aux[1].item())
                ent_s += float(aux[2].item())
                kl_s += float(aux[3].item())
                cf_s += float(aux[4].item())
                bf_s += float(aux[5].item())
                bl_s += float(aux[6].item())
                kr_s += float(aux[7].item())
                n_steps += 1
        dt_tr = time.time() - t_tr
        if use_amp and n_steps > 0:
            _sync_bf16(roll_actor, model.core)
        g_per_h = total_games / max(1e-6, time.time() - t_global) * 3600.0
        it_gh = games_it / max(1e-6, dt_roll + dt_tr) * 3600.0

        if it == 1 or it % 5 == 0 or it == args.iters:
            b_str = f" bel={bf_s/max(1,n_steps):.3f}({100*bl_s/max(1,n_steps):.0f}%bl)" if zcfg.use_belief_head else ""
            kr_str = f" kr={kr_s/max(1,n_steps):.4f}" if use_kl_ref else ""
            lg_str = f" lg={lg_mode}" if use_league else ""
            print(
                f"[RL0 {it:04d}/{args.iters}] roll={dt_roll:.2f}s ({games_it}g/{n_pos}p/{roll_steps}st, L={100*l_wins/games_it:.1f}%, sp={spring_cnt}, bm={bomb_sum/games_it:.2f}{lg_str}) "
                f"| tr={dt_tr:.2f}s ({n_steps}st) | pol={pl_s/max(1,n_steps):+.4f} vf={vf_s/max(1,n_steps):.4f} "
                f"ent={ent_s/max(1,n_steps):.3f} kl={kl_s/max(1,n_steps):+.4f} clip={cf_s/max(1,n_steps):.2f}{b_str}{kr_str} "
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
            awp, aadp, det = _eval_vs_teachers(
                model.core, teachers, args.eval_deals, args.max_hist, loops, raw_only=args.raw_only, feat_ver=feat_ver
            )
            print(f"  --> [Eval {args.eval_deals*2}g/opp] AVG={100*awp:.2f}% ({aadp:+.3f}) | {det}", flush=True)
        mx.clear_cache()

    print(f"\n[RL-Zero v{feat_ver}] Finished {args.iters} iters, {total_games:,} games in {(time.time()-t_global)/60:.1f}m.", flush=True)


if __name__ == "__main__":
    main()
