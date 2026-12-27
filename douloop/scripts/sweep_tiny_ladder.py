"""Extreme compression-cliff ladder sweep for DouLoop v2 (from ~2K params / ~2KB INT4 upward).

Loads 54K (fp16-safe) once, trains rungs strictly smallest -> largest, and evaluates BOTH:
  - FP32 policy strength vs PDC u600k & DouZero-ADP
  - REAL per-row symmetric INT4 quantized strength + top1 agreement vs FP32
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
import torch

from douloop import _core
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches


# (tag, d_model, num_heads, pre, loop_blocks, post, loops, cond_dim, ffn_mult)
DEFAULT_RUNGS: list[tuple[str, int, int, int, int, int, int, int, float]] = [
    ("T0_d4_2K",   4, 1, 0, 1, 0, 4,  4, 2.0),
    ("T1_d8_5K",   8, 2, 0, 1, 0, 4,  4, 2.0),
    ("T2_d16_13K", 16, 2, 0, 1, 0, 6,  8, 1.5),
    ("T3_d24_26K", 24, 3, 0, 1, 0, 8, 12, 2.0),
    ("T4_d32_45K", 32, 4, 0, 1, 0, 8, 16, 2.5),
]


def _quantize_int4_stats_and_clone(model: MlxDouLoopNet, cfg: DouLoopConfig) -> tuple[MlxDouLoopNet, int, int, int]:
    """Returns (dequantized_int4_model, n_params, real_int4_full_bytes, real_int4_pol_bytes)."""
    q_model = MlxDouLoopNet(cfg, use_fused_msl=True)
    flat = tree_flatten(model.parameters())
    n_tot = 0
    b_full = 0
    b_pol = 0
    new_flat = []
    for k, v in flat:
        arr = np.asarray(v, dtype=np.float32)
        numel = int(arr.size)
        n_tot += numel
        is_val = k.startswith("wp_head") or k.startswith("ev_head")
        if arr.ndim >= 2 and numel >= 32 and (not k.endswith("_pos")) and (not k.endswith("_emb")):
            # Symmetric per-row INT4 in [-7, +7] with FP16 row scales.
            mx_row = np.max(np.abs(arr), axis=1, keepdims=True)
            scale = np.maximum(mx_row / 7.0, 1e-8).astype(np.float16).astype(np.float32)
            q = np.clip(np.round(arr / scale), -7, 7)
            dq = (q * scale).astype(np.float32)
            nb = (numel + 1) // 2 + arr.shape[0] * 2
            new_flat.append((k, mx.array(dq)))
        else:
            nb = numel * 2
            new_flat.append((k, mx.array(arr.astype(np.float16).astype(np.float32))))
        b_full += nb
        if not is_val:
            b_pol += nb
    q_model.update(tree_unflatten(new_flat))
    return q_model, n_tot, b_full, b_pol


def _eval_pair(
    model: MlxDouLoopNet,
    teachers: DualTeacherBundle,
    deals: int,
    max_hist: int,
    loops: int,
    seed0: int = 90000,
) -> dict[str, dict[str, float]]:
    def s_act(e: _core.GameEngine) -> int:
        m = e.num_legal()
        s_v, h_v, a_v, r_v = e.encode_douloop(max_hist)
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(1, max_hist, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=2) > 0
        a_arr = np.asarray(a_v, dtype=np.float32).reshape(1, m, _core.DL_ACT_DIM)
        logits, _, _ = model(
            mx.array(np.asarray(s_v, dtype=np.float32)[None, :]),
            mx.array(h_arr),
            mx.array(a_arr),
            mx.array(np.asarray(r_v, dtype=np.float32)[None, :]),
            mx.array(h_ok),
            mx.array(np.ones((1, m), dtype=bool)),
            num_loops=loops,
        )
        return int(mx.argmax(logits[0]).item())

    def o_act(opp_kind: str, e: _core.GameEngine) -> int:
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

    out: dict[str, dict[str, float]] = {}
    for opp in ("pdc", "dz"):
        lw = pw = 0
        la = pa = 0.0
        for d in range(deals):
            seed = seed0 + d
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(s_act(e) if e.turn == 0 else o_act(opp, e))
            lw += int(e.winner == 0)
            la += e.payoff(0)
            e = _core.GameEngine(seed=seed, seat_rot=0)
            while not e.over:
                e.step_index(o_act(opp, e) if e.turn == 0 else s_act(e))
            pw += int(e.winner == 1)
            pa += e.payoff(1)
        wpl, wpp = lw / deals, pw / deals
        al, ap = la / deals, pa / deals
        out[opp] = {"l": wpl, "p": wpp, "all": 0.5 * (wpl + wpp), "al": al, "ap": ap, "adp": 0.5 * (al + ap)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/m1_2_data/dual_18k_cal.npz,runs/m1_3_data/dual_36k_cal.npz")
    p.add_argument("--out-dir", default="runs/m1_9_tiny_ladder")
    p.add_argument("--rungs", default="", help="Optional comma-separated rung tags (default: all T0..T4)")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--eval-deals", type=int, default=300, help="Paired deals per opp (2*deals games/opp)")
    p.add_argument("--seed", type=int, default=202661)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {x.strip() for x in args.rungs.split(",") if x.strip()}
    rungs = [r for r in DEFAULT_RUNGS if not want or r[0] in want]

    # Memory-safe fp16 load once for all rungs.
    t0 = time.time()
    cache_paths = [s.strip() for s in args.cache.split(",") if s.strip()]
    cast_f16 = {"s", "h", "a", "r", "p"}
    drop_keys = {"pdc_logits", "dz_q", "mode", "seat"}
    counts, meta = [], {}
    common_keys = None
    for cp in cache_paths:
        z = np.load(cp, mmap_mode="r")
        keys = [k for k in z.files if k not in drop_keys]
        common_keys = keys if common_keys is None else [k for k in common_keys if k in keys]
        counts.append(int(z["s"].shape[0]))
        for k in keys:
            if k not in meta:
                meta[k] = (np.float16 if k in cast_f16 else z[k].dtype, z[k].shape[1:])
    total_n = sum(counts)
    data = {k: np.empty((total_n, *meta[k][1]), dtype=meta[k][0]) for k in common_keys}
    cur = 0
    for cp, cnt in zip(cache_paths, counts):
        z = np.load(cp)
        for k in common_keys:
            arr = z[k]
            data[k][cur : cur + cnt] = arr.astype(np.float16) if (k in cast_f16 and arr.dtype != np.float16) else arr
        del z
        cur += cnt

    rng_split = np.random.default_rng(args.seed)
    perm = rng_split.permutation(total_n)
    n_val = max(512, int(0.05 * total_n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    spec = BucketSpec(((24, 16), (32, 32), (48, 48), (64, 96)))
    rel_lists = build_bucket_index_lists(
        np.stack([data["hv"][tr_idx].sum(axis=1), data["av"][tr_idx].sum(axis=1)], axis=1),
        spec,
    )
    bucket_lists = [tr_idx[rl] for rl in rel_lists]

    s_all = mx.array(data["s"])
    h_all = mx.array(data["h"])
    hv_all = mx.array(data["hv"])
    a_all = mx.array(data["a"])
    av_all = mx.array(data["av"])
    r_all = mx.array(data["r"])
    p_all = mx.array(data["p"])
    wp_all = mx.array(data["wp"])
    ev_all = symlog_mx(mx.array(data["ev"]))
    del data
    print(f"[Ladder] Loaded {total_n:,} states (fp16) in {time.time()-t0:.1f}s | {len(rungs)} rungs | ep={args.epochs}", flush=True)

    teachers = DualTeacherBundle()
    summary = []
    for tag, d, nh, pre, lb, post, lp, cd, ffn_m in rungs:
        cfg = DouLoopConfig(
            static_dim=_core.DL_STATIC_FEATS, hist_dim=_core.DL_HIST_DIM,
            act_dim=_core.DL_ACT_DIM, rule_dim=_core.DL_RULE_DIM,
            max_hist=args.max_hist, d_model=d, num_heads=nh, ffn_mult=ffn_m,
            num_prelude=pre, num_loop_blocks=lb, num_postlude=post, default_loops=lp,
            role_in_adaln=True, cond_dim=cd, semantic_tokens=True, act_loops=2,
        )
        model = MlxDouLoopNet(cfg, use_fused_msl=True)
        n_params = sum(int(np.prod(v.shape)) for _, v in tree_flatten(model.parameters()))
        lr0 = min(4.0e-3, 1.6e-3 * (64.0 / d) ** 0.28)
        total_steps = args.epochs * sum(len(bl) // args.batch_size for bl in bucket_lists)
        opt = optim.AdamW(learning_rate=optim.cosine_decay(lr0, max(1, total_steps), end=lr0 * 0.05), weight_decay=1e-4)
        print(
            f"\n=== [{tag}] d={d} H={nh}(hd={d//nh}) arch={pre}+{lb}x{lp}+{post} cd={cd} ffn={ffn_m} "
            f"| Params={n_params:,} | lr0={lr0:.2e} ===",
            flush=True,
        )

        def loss_fn(m: MlxDouLoopNet, s, h, hv, a, av, r, p_t, wp_t, ev_t):
            logits, wp_logit, ev_pred = m(
                s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
                hv, av, num_loops=lp,
            )
            lf = logits.astype(mx.float32)
            lpr = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            pf = p_t.astype(mx.float32)
            pol_loss = -mx.sum(mx.where(av, pf * lpr, 0.0), axis=-1).mean()
            wpf = wp_logit.astype(mx.float32)
            wp_loss = (mx.maximum(wpf, 0.0) - wpf * wp_t + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
            ev_loss = mx.mean((ev_pred.astype(mx.float32) - ev_t) ** 2)
            return pol_loss + 0.30 * wp_loss + 0.20 * ev_loss, pol_loss

        state = [model.state, opt.state]
        compiled_steps: dict[tuple[int, int], Any] = {}

        def _get_step(h_cap: int, m_cap: int):
            fn = compiled_steps.get((h_cap, m_cap))
            if fn is not None:
                return fn

            @partial(mx.compile, inputs=state, outputs=state)
            def _step(bi):
                (_, pl), grads = nn.value_and_grad(model, loss_fn)(
                    model, s_all[bi], h_all[bi, -h_cap:, :], hv_all[bi, -h_cap:],
                    a_all[bi, :m_cap, :], av_all[bi, :m_cap], r_all[bi],
                    p_all[bi, :m_cap], wp_all[bi], ev_all[bi],
                )
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                return pl

            compiled_steps[(h_cap, m_cap)] = _step
            return _step

        rng = np.random.default_rng(args.seed + d * 31)
        ts = time.time()
        for ep in range(1, args.epochs + 1):
            te = time.time()
            ps = 0.0
            steps = 0
            for _bid, (hc, mc), bi_np in iter_bucket_batches(bucket_lists, spec, args.batch_size, rng, drop_last=True):
                pl = _get_step(hc, mc)(mx.array(bi_np))
                mx.eval(state, pl)
                ps += float(pl.item())
                steps += 1
            if ep in (1, args.epochs):
                vp = vt = 0.0
                vs = 0
                for st in range(0, len(val_idx), args.batch_size):
                    bi = mx.array(val_idx[st : st + args.batch_size])
                    lg, _, _ = model(
                        s_all[bi].astype(mx.float32), h_all[bi].astype(mx.float32), a_all[bi].astype(mx.float32),
                        r_all[bi].astype(mx.float32), hv_all[bi], av_all[bi], num_loops=lp,
                    )
                    lpr = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                    pf = p_all[bi].astype(mx.float32)
                    vp += float((-mx.sum(mx.where(av_all[bi], pf * lpr, 0.0), axis=-1).mean()).item())
                    vt += float((mx.argmax(lg, axis=-1) == mx.argmax(pf, axis=-1)).mean().item())
                    vs += 1
                print(
                    f"  [Ep {ep:02d}/{args.epochs}] tr_pol={ps/steps:.4f} val_pol={vp/vs:.4f} "
                    f"val_top1={100*vt/vs:.1f}% ep={time.time()-te:.1f}s (total={time.time()-ts:.1f}s)",
                    flush=True,
                )

        val_pol_final = vp / vs
        val_top1_final = 100 * vt / vs
        model.save_weights(str(out_dir / f"{tag}_mlx.npz"))

        # Real symmetric per-row INT4 check + top1 agreement on 2,048 val states
        q_model, _, b_full, b_pol = _quantize_int4_stats_and_clone(model, cfg)
        vi = mx.array(val_idx[:2048])
        lf_fp, _, _ = model(
            s_all[vi].astype(mx.float32), h_all[vi].astype(mx.float32), a_all[vi].astype(mx.float32),
            r_all[vi].astype(mx.float32), hv_all[vi], av_all[vi], num_loops=lp,
        )
        lf_q4, _, _ = q_model(
            s_all[vi].astype(mx.float32), h_all[vi].astype(mx.float32), a_all[vi].astype(mx.float32),
            r_all[vi].astype(mx.float32), hv_all[vi], av_all[vi], num_loops=lp,
        )
        agree_q4 = float((mx.argmax(lf_fp, axis=-1) == mx.argmax(lf_q4, axis=-1)).mean().item()) * 100.0

        r_fp = _eval_pair(model, teachers, args.eval_deals, args.max_hist, lp)
        r_q4 = _eval_pair(q_model, teachers, args.eval_deals, args.max_hist, lp)
        fp_avg = 0.5 * (r_fp["pdc"]["all"] + r_fp["dz"]["all"])
        fp_adp = 0.5 * (r_fp["pdc"]["adp"] + r_fp["dz"]["adp"])
        q4_avg = 0.5 * (r_q4["pdc"]["all"] + r_q4["dz"]["all"])
        q4_adp = 0.5 * (r_q4["pdc"]["adp"] + r_q4["dz"]["adp"])
        print(
            f"  [Size] params={n_params:,} | real_INT4={b_pol/1024:.2f}KB (pol-only) / {b_full/1024:.2f}KB (full) | "
            f"INT4_top1_agree={agree_q4:.1f}%",
            flush=True,
        )
        print(
            f"  [FP32 {args.eval_deals*2}g/opp] PDC={100*r_fp['pdc']['all']:.1f}%({r_fp['pdc']['adp']:+.3f}) "
            f"DZ={100*r_fp['dz']['all']:.1f}%({r_fp['dz']['adp']:+.3f}) | AVG={100*fp_avg:.2f}%({fp_adp:+.3f})",
            flush=True,
        )
        print(
            f"  [INT4 {args.eval_deals*2}g/opp] PDC={100*r_q4['pdc']['all']:.1f}%({r_q4['pdc']['adp']:+.3f}) "
            f"DZ={100*r_q4['dz']['all']:.1f}%({r_q4['dz']['adp']:+.3f}) | AVG={100*q4_avg:.2f}%({q4_adp:+.3f})",
            flush=True,
        )
        summary.append((tag, n_params, b_pol / 1024.0, val_pol_final, val_top1_final, agree_q4, fp_avg, fp_adp, q4_avg, q4_adp))
        mx.clear_cache()

    print("\n=== TINY LADDER SUMMARY (smallest -> largest) ===", flush=True)
    for row in summary:
        tag, np_, kb4, vp_, vt_, ag, fa, fadp, qa, qadp = row
        print(
            f"{tag:12s} | {np_:7,}p | INT4={kb4:5.2f}KB | val_pol={vp_:.4f} top1={vt_:4.1f}% | "
            f"FP32={100*fa:5.2f}%({fadp:+.3f}) | INT4={100*qa:5.2f}%({qadp:+.3f}) [agree={ag:4.1f}%]",
            flush=True,
        )


if __name__ == "__main__":
    main()
