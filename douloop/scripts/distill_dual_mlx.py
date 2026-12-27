"""Ultra-fast native Apple MLX M1.1 trainer + 3-size sweep (d=48 / d=64 / d=96) on cached data."""

from __future__ import annotations

import argparse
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
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


def _resolve_heads(d_model: int, heads_arg: int) -> int:
    if heads_arg > 0:
        return heads_arg
    # Default to 4 heads (1000g eval showed d=32 H=4 beat H=2 by +1.75% / +0.110 ADP; d=64 H=4 also gives hd=16).
    return 4 if d_model % 4 == 0 else max(1, d_model // 8)


def _parse_buckets(raw: str) -> BucketSpec:
    caps = []
    for part in raw.split(","):
        h_s, m_s = part.strip().lower().split("x")
        caps.append((int(h_s), int(m_s)))
    return BucketSpec(tuple(caps))


def _param_count(model: MlxDouLoopNet) -> int:
    return sum(int(np.prod(v.shape)) for _, v in tree_flatten(model.parameters()))


def _eval_vs_teacher_mlx(
    model: MlxDouLoopNet,
    teachers: DualTeacherBundle,
    opp_kind: str,
    deals: int,
    max_hist: int,
    loops: int,
    seed0: int = 90000,
    eval_mode: str = "both",
) -> dict[str, float]:
    l_wins = p_wins = 0
    l_adp = p_adp = 0.0
    do_l = eval_mode in ("both", "landlord")
    do_p = eval_mode in ("both", "peasant")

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
        if do_l:
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(student_act(e) if e.turn == 0 else opp_act(e))
            l_wins += int(e.winner == 0)
            l_adp += e.payoff(0)

        if do_p:
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(opp_act(e) if e.turn == 0 else student_act(e))
            p_wins += int(e.winner == 1)
            p_adp += e.payoff(1)

    wp_l = l_wins / deals if do_l else float("nan")
    wp_p = p_wins / deals if do_p else float("nan")
    adp_l = l_adp / deals if do_l else float("nan")
    adp_p = p_adp / deals if do_p else float("nan")
    if do_l and do_p:
        wp, adp = 0.5 * (wp_l + wp_p), 0.5 * (adp_l + adp_p)
    elif do_l:
        wp, adp = wp_l, adp_l
    else:
        wp, adp = wp_p, adp_p
    return {"wp_l": wp_l, "wp_p": wp_p, "wp": wp, "adp_l": adp_l, "adp_p": adp_p, "adp": adp}


def _train_one(
    tag: str,
    d_model: int,
    num_heads: int,
    loops: int,
    data: dict[str, np.ndarray],
    teachers: DualTeacherBundle,
    args: argparse.Namespace,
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
        num_loop_blocks=args.loop_blocks,
        role_in_adaln=args.role_in_adaln,
        cond_dim=args.cond_dim,
        semantic_tokens=args.semantic_tokens,
        act_loops=args.act_loops,
    )
    model = MlxDouLoopNet(cfg, use_fused_msl=args.fused_msl)
    n_params = _param_count(model)
    mode_str = f"bucketed={args.buckets}" if args.bucketed else f"fixed={args.max_hist}x{data['a'].shape[1]}"
    print(
        f"\n=== [{tag} MLX] d={d_model} H={num_heads} (hd={d_model//num_heads}) arch=1+{args.loop_blocks}x{loops}+1 "
        f"| {mode_str} B={args.batch_size} fused={args.fused_msl} role_adaln={args.role_in_adaln} "
        f"cd={args.cond_dim or d_model} sem5={args.semantic_tokens} K_act={args.act_loops} "
        f"| Params={n_params:,} (INT8≈{n_params/1024:.0f} KB) ===",
        flush=True,
    )

    n = data["s"].shape[0]
    rng = np.random.default_rng(args.seed + d_model)
    perm = rng.permutation(n)
    n_val = max(512, int(0.05 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    n_tr = len(tr_idx)

    s_all = mx.array(data["s"])
    h_all = mx.array(data["h"])
    hv_all = mx.array(data["hv"])
    a_all = mx.array(data["a"])
    av_all = mx.array(data["av"])
    r_all = mx.array(data["r"])
    p_all = mx.array(data["p"])
    wp_all = mx.array(data["wp"])
    ev_all = symlog_mx(mx.array(data["ev"]))
    use_regret = args.regret_weight > 0.0
    if use_regret:
        if "dz_q" not in data:
            raise ValueError("Dataset does not contain 'dz_q' array required by --regret-weight")
        dq_np = data["dz_q"].astype(np.float32)
        av_np = data["av"]
        has_reg_np = data["has_regret"] if "has_regret" in data else np.ones(n, dtype=bool)
        q_max = np.where(av_np, dq_np, -1e9).max(axis=1, keepdims=True)
        reg_np = np.where(av_np & has_reg_np[:, None], np.clip(q_max - dq_np, 0.0, float(args.regret_clip)), 0.0).astype(np.float16)
        reg_all = mx.array(reg_np)
        has_reg_all = mx.array(has_reg_np)
        n_reg_states = int(has_reg_np.sum())
        n_reg_acts = int((av_np & has_reg_np[:, None]).sum())
        mean_r = float(reg_np.sum(dtype=np.float64) / max(1, n_reg_acts))
        print(
            f"  [Regret] lambda={args.regret_weight:.3f} clip={args.regret_clip:.2f} | "
            f"active={n_reg_states:,}/{n:,} ({100*n_reg_states/n:.1f}%) | mean_action_regret={mean_r:.3f}",
            flush=True,
        )
        del dq_np, reg_np
    else:
        reg_all = None
        has_reg_all = None
    use_sw = abs(args.landlord_weight - 1.0) > 1e-6
    if use_sw:
        if "seat" not in data:
            raise ValueError("Dataset does not contain 'seat' array required by --landlord-weight")
        sw_np = np.where(data["seat"] == 0, float(args.landlord_weight), 1.0).astype(np.float32)
        l_share = float(sw_np[data["seat"] == 0].sum() / sw_np.sum())
        sw_np /= float(sw_np.mean())
        sw_all = mx.array(sw_np)
        print(f"  [RoleWeight] w_L={args.landlord_weight:.2f} (norm mean=1.0) -> effective L={100*l_share:.1f}% / P={100*(1-l_share):.1f}%", flush=True)
    else:
        sw_all = None

    spec = _parse_buckets(args.buckets) if args.bucketed else None
    bucket_lists = None
    if spec is not None:
        h_lens = data["hv"][tr_idx].sum(axis=1)
        m_lens = data["av"][tr_idx].sum(axis=1)
        rel_lists = build_bucket_index_lists(np.stack([h_lens, m_lens], axis=1), spec)
        bucket_lists = [tr_idx[rl] for rl in rel_lists]
        dist_str = ", ".join(f"{c[0]}x{c[1]}:{len(bl):,}" for c, bl in zip(spec.caps, bucket_lists))
        print(f"  [Buckets] {dist_str}", flush=True)
        total_steps = args.epochs * sum(len(bl) // args.batch_size for bl in bucket_lists)
    else:
        total_steps = args.epochs * (n_tr // args.batch_size)
    max_act_cap = int(a_all.shape[1])
    # Drop large numpy buffers once copied to MLX unified memory.
    for _k in ("s", "h", "a", "r", "p", "dz_q", "has_regret"):
        data.pop(_k, None)

    lr0 = args.lr * (64.0 / d_model) ** 0.25
    lr_sched = optim.cosine_decay(lr0, max(1, total_steps), end=lr0 * 0.05)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    def loss_fn(m: MlxDouLoopNet, s, h, hv, a, av, r, p, wp, ev, sw, reg, hreg):
        logits, wp_logit, ev_pred = m(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=loops,
        )
        lf = logits.astype(mx.float32)
        lp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        pf = p.astype(mx.float32)
        pol_per = -mx.sum(mx.where(av, pf * lp, 0.0), axis=-1)
        if reg is not None:
            pi = mx.exp(lp)
            reg_per = mx.sum(mx.where(av, pi * reg.astype(mx.float32), 0.0), axis=-1)
            if hreg is not None:
                reg_per = reg_per * hreg.astype(mx.float32)
            pol_per = pol_per + float(args.regret_weight) * reg_per
        wpf = wp_logit.astype(mx.float32)
        # Stable BCE with logits
        wp_per = mx.maximum(wpf, 0.0) - wpf * wp + mx.log1p(mx.exp(-mx.abs(wpf)))
        ev_per = (ev_pred.astype(mx.float32) - ev) ** 2
        if sw is not None:
            w = sw.astype(mx.float32)
            pol_loss = (pol_per * w).mean()
            wp_loss = (wp_per * w).mean()
            ev_loss = (ev_per * w).mean()
        else:
            pol_loss = pol_per.mean()
            wp_loss = wp_per.mean()
            ev_loss = ev_per.mean()
        return pol_loss + 0.30 * wp_loss + 0.20 * ev_loss, (pol_loss, wp_loss, ev_loss)

    from functools import partial

    state = [model.state, opt.state]
    compiled_steps: dict[tuple[int, int], Any] = {}

    def _get_step_fn(h_cap: int, m_cap: int):
        fn = compiled_steps.get((h_cap, m_cap))
        if fn is not None:
            return fn

        @partial(mx.compile, inputs=state, outputs=state)
        def _step(bi):
            # History tokens are right-aligned (most recent tokens sit at the tail).
            h_sl = h_all[bi, -h_cap:, :]
            hv_sl = hv_all[bi, -h_cap:]
            a_sl = a_all[bi, :m_cap, :]
            av_sl = av_all[bi, :m_cap]
            p_sl = p_all[bi, :m_cap]
            sw_sl = sw_all[bi] if sw_all is not None else None
            reg_sl = reg_all[bi, :m_cap] if reg_all is not None else None
            hreg_sl = has_reg_all[bi] if has_reg_all is not None else None
            (loss, aux), grads = nn.value_and_grad(model, loss_fn)(
                model, s_all[bi], h_sl, hv_sl, a_sl, av_sl,
                r_all[bi], p_sl, wp_all[bi], ev_all[bi], sw_sl, reg_sl, hreg_sl,
            )
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            return aux[0], aux[1], aux[2]

        compiled_steps[(h_cap, m_cap)] = _step
        return _step

    full_cap = (args.max_hist, max_act_cap)
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        pol_s = wp_s = ev_s = 0.0
        steps = 0
        if spec is not None and bucket_lists is not None:
            batch_iter = iter_bucket_batches(bucket_lists, spec, args.batch_size, rng, drop_last=True)
            for _bi_id, (h_cap, m_cap), bi_np in batch_iter:
                bi = mx.array(bi_np)
                pl, wl, el = _get_step_fn(h_cap, m_cap)(bi)
                mx.eval(state, pl, wl, el)
                pol_s += float(pl.item())
                wp_s += float(wl.item())
                ev_s += float(el.item())
                steps += 1
        else:
            rng.shuffle(tr_idx)
            step_fn = _get_step_fn(*full_cap)
            for st in range(0, n_tr, args.batch_size):
                bi_np = tr_idx[st : st + args.batch_size]
                if len(bi_np) < args.batch_size:
                    continue
                bi = mx.array(bi_np)
                pl, wl, el = step_fn(bi)
                mx.eval(state, pl, wl, el)
                pol_s += float(pl.item())
                wp_s += float(wl.item())
                ev_s += float(el.item())
                steps += 1
        ep_s = time.time() - t_ep

        if ep in (1, 2, args.epochs // 2, args.epochs):
            vp = vt = 0.0
            vs = 0
            for st in range(0, len(val_idx), args.batch_size):
                bi = mx.array(val_idx[st : st + args.batch_size])
                logits, _, _ = model(
                    s_all[bi].astype(mx.float32), h_all[bi].astype(mx.float32), a_all[bi].astype(mx.float32),
                    r_all[bi].astype(mx.float32), hv_all[bi], av_all[bi], num_loops=loops,
                )
                lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                pf = p_all[bi].astype(mx.float32)
                vp += float((-mx.sum(mx.where(av_all[bi], pf * lp, 0.0), axis=-1).mean()).item())
                vt += float((mx.argmax(logits, axis=-1) == mx.argmax(pf, axis=-1)).mean().item())
                vs += 1
            print(
                f"  [Ep {ep:02d}/{args.epochs}] tr_pol={pol_s/steps:.4f} val_pol={vp/vs:.4f} "
                f"val_top1={100*vt/vs:.1f}% wp={wp_s/steps:.4f} ev={ev_s/steps:.4f} "
                f"ep={ep_s:.1f}s (total={time.time()-t_start:.1f}s)",
                flush=True,
            )

    if args.eval_deals <= 0:
        return
    # Save weights as npz
    out_npz = out_dir / f"{tag}_mlx.npz"
    model.save_weights(str(out_npz))

    eval_mode = "landlord" if args.seat_filter == 0 else ("peasant" if args.seat_filter in (1, 2, 12) else "both")
    for opp, label in (("pdc", "PDC u600k"), ("dz", "DouZero-ADP")):
        res = _eval_vs_teacher_mlx(model, teachers, opp, args.eval_deals, args.max_hist, loops, eval_mode=eval_mode)
        if eval_mode == "landlord":
            print(
                f"  [Eval {args.eval_deals}g L-only vs {label}] "
                f"L: {100*res['wp_l']:.1f}% ({res['adp_l']:+.3f})",
                flush=True,
            )
        elif eval_mode == "peasant":
            print(
                f"  [Eval {args.eval_deals}g P-only vs {label}] "
                f"P: {100*res['wp_p']:.1f}% ({res['adp_p']:+.3f})",
                flush=True,
            )
        else:
            print(
                f"  [Eval {args.eval_deals*2}g vs {label}] "
                f"L: {100*res['wp_l']:.1f}% ({res['adp_l']:+.3f}) | "
                f"P: {100*res['wp_p']:.1f}% ({res['adp_p']:+.3f}) | "
                f"All: {100*res['wp']:.1f}% ({res['adp']:+.3f})",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/m1_1_data/dual_6k.npz")
    p.add_argument("--out-dir", default="runs/m1_1_mlx_sweep")
    p.add_argument("--sizes", default="48,64,96")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--heads", type=int, default=0, help="0 = auto (default 4 heads)")
    p.add_argument("--buckets", default="24x16,32x32,48x48,64x96")
    p.add_argument("--no-bucket", dest="bucketed", action="store_false")
    p.set_defaults(bucketed=True)
    p.add_argument("--no-fused-msl", dest="fused_msl", action="store_false")
    p.set_defaults(fused_msl=True)
    p.add_argument("--role-in-adaln", action="store_true", help="Feed 3-dim role one-hot (s[:,113:116]) into AdaLN-Zero")
    p.add_argument("--loop-blocks", type=int, default=2, help="Number of shared blocks inside the looped core")
    p.add_argument("--loops", type=int, default=3, help="Number of shared-core loop iterations")
    p.add_argument("--tag", default="", help="Optional custom output tag prefix (single size only)")
    p.add_argument("--seat-filter", type=int, default=-1, help="-1=all seats, 0=landlord only, 12=peasant only")
    p.add_argument("--landlord-weight", type=float, default=1.0, help="Relative loss weight for seat==0 (normalized to mean 1.0)")
    p.add_argument("--regret-weight", type=float, default=0.0, help="Weight on E_pi[clip(max(dz_q)-dz_q, 0, clip)] cardinal regret loss")
    p.add_argument("--regret-clip", type=float, default=3.0, help="Max ADP regret clip per action")
    p.add_argument("--cond-dim", type=int, default=0, help="AdaLN condition bottleneck dim (0 = d_model)")
    p.add_argument("--semantic-tokens", action="store_true", help="Split 182-dim s_vec into 5 semantic tokens")
    p.add_argument("--act-loops", type=int, default=1, help="Shared-weight loop count inside CrossActionBlock")
    p.add_argument("--lr", type=float, default=1.6e-3)
    p.add_argument("--eval-deals", type=int, default=120)
    p.add_argument("--seed", type=int, default=20261)
    args = p.parse_args()

    # Pre-allocated memory-safe float16 cast for large merged datasets (cuts 120K RAM from ~55GB -> ~15GB!)
    cast_f16 = {"s", "h", "a", "r", "p", "dz_q"}
    drop_keys = {"pdc_logits", "mode"} if args.regret_weight > 0.0 else {"pdc_logits", "dz_q", "mode"}
    t0 = time.time()
    cache_paths = [s.strip() for s in args.cache.split(",") if s.strip()]
    if len(cache_paths) == 1:
        z = np.load(cache_paths[0])
        data = {}
        for k in z.files:
            if k in drop_keys:
                continue
            arr = z[k]
            if k in cast_f16 and arr.dtype != np.float16:
                arr = arr.astype(np.float16)
            data[k] = arr
    else:
        # First pass: inspect shapes without holding all raw fp32 parts in memory at once.
        counts = []
        meta = {}
        common_keys = None
        any_has_dz = False
        for cp in cache_paths:
            z = np.load(cp, mmap_mode="r")
            has_dz = "dz_q" in z.files
            any_has_dz = any_has_dz or has_dz
            keys = [k for k in z.files if k not in drop_keys and k != "dz_q"]
            common_keys = keys if common_keys is None else [k for k in common_keys if k in keys]
            counts.append(int(z["s"].shape[0]))
            for k in keys:
                if k not in meta:
                    dt = np.float16 if k in cast_f16 else z[k].dtype
                    meta[k] = (dt, z[k].shape[1:])
            if args.regret_weight > 0.0 and has_dz and "dz_q" not in meta:
                meta["dz_q"] = (np.float16, z["dz_q"].shape[1:])
        total_n = sum(counts)
        data = {k: np.empty((total_n, *meta[k][1]), dtype=meta[k][0]) for k in common_keys}
        if args.regret_weight > 0.0 and any_has_dz:
            data["dz_q"] = np.zeros((total_n, *meta["dz_q"][1]), dtype=np.float16)
            data["has_regret"] = np.zeros((total_n,), dtype=bool)
        cur = 0
        for cp, cnt in zip(cache_paths, counts):
            z = np.load(cp)
            for k in common_keys:
                arr = z[k]
                if k in cast_f16 and arr.dtype != np.float16:
                    data[k][cur : cur + cnt] = arr.astype(np.float16)
                else:
                    data[k][cur : cur + cnt] = arr
            if args.regret_weight > 0.0 and any_has_dz and "dz_q" in z.files:
                data["dz_q"][cur : cur + cnt] = z["dz_q"].astype(np.float16)
                data["has_regret"][cur : cur + cnt] = True
            del z
            cur += cnt
            print(f"[Cache] Loaded part {cp}: {cnt:,} states (fp16-safe)", flush=True)
    if args.seat_filter >= 0:
        if "seat" not in data:
            raise ValueError("Dataset does not contain 'seat' array required by --seat-filter")
        seat = data["seat"]
        mask = (seat != 0) if args.seat_filter == 12 else (seat == args.seat_filter)
        n_before = int(mask.shape[0])
        data = {k: v[mask] for k, v in data.items()}
        print(f"[Filter] seat_filter={args.seat_filter}: kept {data['s'].shape[0]:,}/{n_before:,} states ({100*data['s'].shape[0]/n_before:.1f}%)", flush=True)
    print(f"[Cache] Ready ({len(cache_paths)} file(s)): {data['s'].shape[0]:,} states in {time.time()-t0:.1f}s (MLX {mx.default_device()})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teachers = DualTeacherBundle() if args.eval_deals > 0 else None

    sizes = [int(ds.strip()) for ds in args.sizes.split(",")]
    for d in sizes:
        nh = _resolve_heads(d, args.heads)
        if args.tag and len(sizes) == 1:
            tag = args.tag
        elif args.loop_blocks == 2:
            tag = f"DL_d{d}_K{args.loops}"
        else:
            tag = f"DL_d{d}_1+{args.loop_blocks}x{args.loops}+1"
        _train_one(tag, d, nh, args.loops, data, teachers, args, out_dir)


if __name__ == "__main__":
    main()
