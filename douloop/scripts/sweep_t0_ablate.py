"""Controlled K-depth (4/6/8/10) and head-count (H=1/2/4) ablation on T0_d4_2K (~2,047 params)."""

from __future__ import annotations

import argparse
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
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig
from sweep_tiny_ladder import _eval_pair
from douloop.teachers import DualTeacherBundle
from nano_ml.bucketing import BucketSpec, build_bucket_index_lists, iter_bucket_batches

ARMS = [
    ("T0_H1_K4",  1,  4),
    ("T0_H1_K6",  1,  6),
    ("T0_H1_K8",  1,  8),
    ("T0_H1_K10", 1, 10),
    ("T0_H2_K4",  2,  4),
    ("T0_H4_K4",  4,  4),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/m1_2_data/dual_18k_cal.npz,runs/m1_3_data/dual_36k_cal.npz")
    p.add_argument("--out-dir", default="runs/m1_9_t0_ablate")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-deals", type=int, default=500)
    p.add_argument("--seed", type=int, default=202661)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    print(f"[T0 Ablate] Loaded {total_n:,} states (fp16) in {time.time()-t0:.1f}s | {len(ARMS)} arms | {args.eval_deals*2}g/opp", flush=True)

    teachers = DualTeacherBundle()
    rows = []
    for tag, nh, lp in ARMS:
        cfg = DouLoopConfig(
            static_dim=_core.DL_STATIC_FEATS, hist_dim=_core.DL_HIST_DIM,
            act_dim=_core.DL_ACT_DIM, rule_dim=_core.DL_RULE_DIM,
            max_hist=64, d_model=4, num_heads=nh, ffn_mult=2.0,
            num_prelude=0, num_loop_blocks=1, num_postlude=0,
            max_loops=max(6, lp), default_loops=lp,
            role_in_adaln=True, cond_dim=4, semantic_tokens=True, act_loops=2,
        )
        model = MlxDouLoopNet(cfg, use_fused_msl=True)
        n_params = sum(int(np.prod(v.shape)) for _, v in tree_flatten(model.parameters()))
        lr0 = 3.48e-3
        total_steps = args.epochs * sum(len(bl) // args.batch_size for bl in bucket_lists)
        opt = optim.AdamW(learning_rate=optim.cosine_decay(lr0, max(1, total_steps), end=lr0 * 0.05), weight_decay=1e-4)
        print(f"\n=== [{tag}] d=4 H={nh}(hd={4//nh}) 0+1x{lp}+0 | Params={n_params:,} ===", flush=True)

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

        rng = np.random.default_rng(args.seed + 4 * 31)
        ts = time.time()
        for ep in range(1, args.epochs + 1):
            ps = 0.0
            steps = 0
            for _bid, (hc, mc), bi_np in iter_bucket_batches(bucket_lists, spec, args.batch_size, rng, drop_last=True):
                pl = _get_step(hc, mc)(mx.array(bi_np))
                mx.eval(state, pl)
                ps += float(pl.item())
                steps += 1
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
        tr_t = time.time() - ts
        vp_f, vt_f = vp / vs, 100 * vt / vs
        model.save_weights(str(out_dir / f"{tag}_mlx.npz"))

        res = _eval_pair(model, teachers, args.eval_deals, 64, lp)
        avg_wp = 0.5 * (res["pdc"]["all"] + res["dz"]["all"])
        avg_adp = 0.5 * (res["pdc"]["adp"] + res["dz"]["adp"])
        print(
            f"  [Ep {args.epochs:02d}] tr_pol={ps/steps:.4f} val_pol={vp_f:.4f} top1={vt_f:.1f}% ({tr_t:.1f}s) | "
            f"PDC={100*res['pdc']['all']:.1f}%({res['pdc']['adp']:+.3f}) "
            f"DZ={100*res['dz']['all']:.1f}%({res['dz']['adp']:+.3f}) | AVG={100*avg_wp:.2f}%({avg_adp:+.3f})",
            flush=True,
        )
        rows.append((tag, n_params, nh, lp, vp_f, vt_f, res["pdc"]["all"], res["dz"]["all"], avg_wp, avg_adp, tr_t))
        mx.clear_cache()

    print("\n=== T0_d4_2K ABLATION SUMMARY (1000g/opp, AVG 1σ ≈ 1.12%) ===", flush=True)
    for tag, np_, nh, lp, vp_, vt_, pdc_w, dz_w, awp, aadp, tt in rows:
        print(
            f"{tag:10s} | {np_:5,}p | H={nh}(hd={4//nh}) K={lp:2d} | val_pol={vp_:.4f} top1={vt_:4.1f}% | "
            f"PDC={100*pdc_w:4.1f}% DZ={100*dz_w:4.1f}% | AVG={100*awp:5.2f}% ({aadp:+.3f}) | {tt:5.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
