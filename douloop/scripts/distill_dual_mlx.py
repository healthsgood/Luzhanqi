"""Ultra-fast native Apple MLX M1.1 trainer + 3-size sweep (d=48 / d=64 / d=96) on cached data."""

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
from douloop.mlx_model import MlxDouLoopNet, symlog_mx
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle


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
) -> dict[str, float]:
    l_wins = p_wins = 0
    l_adp = p_adp = 0.0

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
    )
    model = MlxDouLoopNet(cfg)
    n_params = _param_count(model)
    print(f"\n=== [{tag} MLX] d={d_model} H={num_heads} K={loops} | Params={n_params:,} (INT8≈{n_params/1024:.0f} KB) ===", flush=True)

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

    lr0 = args.lr * (64.0 / d_model) ** 0.25
    total_steps = args.epochs * math.ceil(n_tr / args.batch_size)
    lr_sched = optim.cosine_decay(lr0, max(1, total_steps), end=lr0 * 0.05)
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)

    def loss_fn(m: MlxDouLoopNet, s, h, hv, a, av, r, p, wp, ev):
        logits, wp_logit, ev_pred = m(
            s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16),
            hv, av, num_loops=loops,
        )
        lf = logits.astype(mx.float32)
        lp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
        pf = p.astype(mx.float32)
        pol_loss = -mx.sum(mx.where(av, pf * lp, 0.0), axis=-1).mean()
        wpf = wp_logit.astype(mx.float32)
        # Stable BCE with logits
        wp_loss = (mx.maximum(wpf, 0.0) - wpf * wp + mx.log1p(mx.exp(-mx.abs(wpf)))).mean()
        ev_loss = mx.mean((ev_pred.astype(mx.float32) - ev) ** 2)
        return pol_loss + 0.30 * wp_loss + 0.20 * ev_loss, (pol_loss, wp_loss, ev_loss)

    from functools import partial

    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(bi):
        (loss, aux), grads = nn.value_and_grad(model, loss_fn)(
            model, s_all[bi], h_all[bi], hv_all[bi], a_all[bi], av_all[bi],
            r_all[bi], p_all[bi], wp_all[bi], ev_all[bi],
        )
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return aux[0], aux[1], aux[2]

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(tr_idx)
        pol_s = wp_s = ev_s = 0.0
        steps = 0
        for st in range(0, n_tr, args.batch_size):
            bi_np = tr_idx[st : st + args.batch_size]
            if len(bi_np) < args.batch_size:
                continue
            bi = mx.array(bi_np)
            pl, wl, el = train_step(bi)
            mx.eval(state, pl, wl, el)
            pol_s += float(pl.item())
            wp_s += float(wl.item())
            ev_s += float(el.item())
            steps += 1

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
                f"val_top1={100*vt/vs:.1f}% wp={wp_s/steps:.4f} ev={ev_s/steps:.4f} ({time.time()-t_start:.1f}s)",
                flush=True,
            )

    # Save weights as npz
    out_npz = out_dir / f"{tag}_mlx.npz"
    model.save_weights(str(out_npz))

    for opp, label in (("pdc", "PDC u600k"), ("dz", "DouZero-ADP")):
        res = _eval_vs_teacher_mlx(model, teachers, opp, args.eval_deals, args.max_hist, loops)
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
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-hist", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.6e-3)
    p.add_argument("--eval-deals", type=int, default=120)
    p.add_argument("--seed", type=int, default=20261)
    args = p.parse_args()

    t0 = time.time()
    z = np.load(args.cache)
    data = {k: z[k] for k in z.files}
    print(f"[Cache] Loaded {args.cache}: {data['s'].shape[0]:,} states in {time.time()-t0:.1f}s (MLX {mx.default_device()})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teachers = DualTeacherBundle()

    for ds in args.sizes.split(","):
        d = int(ds.strip())
        _train_one(f"DL_d{d}_K3", d, 4, 3, data, teachers, args, out_dir)


if __name__ == "__main__":
    main()
