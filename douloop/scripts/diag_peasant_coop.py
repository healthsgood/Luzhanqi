"""Paired Peasant cooperation diagnostic (exact same metrics & seed as M1.3 baseline).

Evaluates any mix of teachers ('pdc', 'dz') and DouLoop v2 MLX checkpoints against the
EXACT same Landlord ('pdc' or 'dz') on paired deals.
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np
import torch

from douloop import _core
from douloop.mlx_model import MlxDouLoopNet
from douloop.model import DouLoopConfig
from douloop.teachers import DualTeacherBundle


def _load_mlx(path: str, d_model: int, loop_blocks: int, loops: int, v2: bool) -> MlxDouLoopNet:
    cfg = DouLoopConfig(
        static_dim=_core.DL_STATIC_FEATS,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=64,
        d_model=d_model,
        num_heads=4,
        num_loop_blocks=loop_blocks,
        default_loops=loops,
        role_in_adaln=v2,
        cond_dim=16 if v2 else 0,
        semantic_tokens=v2,
        act_loops=2 if v2 else 1,
    )
    m = MlxDouLoopNet(cfg, use_fused_msl=True)
    m.load_weights(path)
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deals", type=int, default=300)
    p.add_argument("--seed0", type=int, default=90000)
    args = p.parse_args()

    teachers = DualTeacherBundle()
    models: dict[str, tuple[MlxDouLoopNet, int]] = {
        "v2_d32": (_load_mlx("runs/m1_5_v2_54k/DL_d32_K3_mlx.npz", 32, 2, 3, True), 3),
        "v2_thick": (_load_mlx("runs/m1_5_v2_ablate/DL_v2_d32_1+4x2+1_mlx.npz", 32, 4, 2, True), 2),
        "v2_d64": (_load_mlx("runs/m1_5_v2_ablate/DL_v2_d64_1+2x3+1_mlx.npz", 64, 2, 3, True), 3),
    }

    def act_fn(kind: str, e: _core.GameEngine) -> int:
        m = e.num_legal()
        if kind == "pdc":
            xi, sq, _, af = e.encode_pdc()
            sc = teachers.pdc[e.turn].score_single(
                torch.tensor(xi, dtype=torch.float32),
                torch.tensor(sq, dtype=torch.float32).view(10, 540),
                torch.tensor(af, dtype=torch.float32).view(m, 186),
            )
            return int(sc.argmax().item())
        if kind == "dz":
            z, xb, xd = e.encode_douzero()
            sc = teachers.dz[e.turn].score_single(
                torch.tensor(z, dtype=torch.float32).view(5, 162),
                torch.tensor(xb, dtype=torch.float32).view(m, xd),
            )
            return int(sc.argmax().item())
        net, loops = models[kind]
        s_v, h_v, a_v, r_v = e.encode_douloop(64)
        h_arr = np.asarray(h_v, dtype=np.float32).reshape(1, 64, _core.DL_HIST_DIM)
        h_ok = np.abs(h_arr).sum(axis=2) > 0
        a_arr = np.asarray(a_v, dtype=np.float32).reshape(1, m, _core.DL_ACT_DIM)
        a_ok = np.ones((1, m), dtype=bool)
        logits, _, _ = net(
            mx.array(np.asarray(s_v, dtype=np.float32)[None, :]),
            mx.array(h_arr),
            mx.array(a_arr),
            mx.array(np.asarray(r_v, dtype=np.float32)[None, :]),
            mx.array(h_ok),
            mx.array(a_ok),
            num_loops=loops,
        )
        return int(mx.argmax(logits[0]).item())

    def diag(p_kind: str, l_kind: str) -> None:
        t0 = time.time()
        wins = 0
        adp = 0.0
        ot_opp = ot_cnt = 0
        tm_d_opp = tm_d_ot = 0
        ll_d_opp = ll_d_pass = 0
        bomb_tm_cnt = 0
        for d in range(args.deals):
            e = _core.GameEngine(seed=args.seed0 + d, seat_rot=0)
            while not e.over:
                seat = e.turn
                m = e.num_legal()
                if seat == 0:
                    act = act_fn(l_kind, e)
                else:
                    _, _, a_v, _ = e.encode_douloop(1)
                    a_arr = np.asarray(a_v, dtype=np.float32).reshape(m, _core.DL_ACT_DIM)
                    tm = 2 if seat == 1 else 1
                    tm_left = sum(e.hand_counts(tm))
                    ll_left = sum(e.hand_counts(0))
                    act = act_fn(p_kind, e)
                    is_win_move = a_arr[act, 23] > 0.5
                    is_pass = a_arr[act, 19] > 0.5
                    is_bomb = a_arr[act, 20] > 0.5
                    overtake_tm = np.any(a_arr[:, 31] > 0.5)
                    did_overtake = a_arr[act, 31] > 0.5
                    if overtake_tm and not is_win_move:
                        ot_opp += 1
                        if did_overtake:
                            ot_cnt += 1
                        if is_bomb:
                            bomb_tm_cnt += 1
                        if tm_left <= 2:
                            tm_d_opp += 1
                            if did_overtake:
                                tm_d_ot += 1
                    if (not overtake_tm) and ll_left <= 2 and m > 1 and np.any(a_arr[:, 19] > 0.5):
                        ll_d_opp += 1
                        if is_pass:
                            ll_d_pass += 1
                e.step_index(act)
            wins += int(e.winner == 1)
            adp += e.payoff(1)
        print(
            f"P={p_kind:8s} vs L={l_kind:3s} ({args.deals}g, {time.time()-t0:4.1f}s) | "
            f"P_WP={100*wins/args.deals:5.1f}% ({adp/args.deals:+.3f}) | "
            f"ot={100*ot_cnt/max(1,ot_opp):5.1f}% ({ot_cnt}/{ot_opp}) | "
            f"队友报单误压={100*tm_d_ot/max(1,tm_d_opp):5.1f}% ({tm_d_ot}/{tm_d_opp}) | "
            f"地主报单放水={100*ll_d_pass/max(1,ll_d_opp):5.1f}% ({ll_d_pass}/{ll_d_opp}) | "
            f"炸队友={bomb_tm_cnt}",
            flush=True,
        )

    for l_kind, title in (("pdc", "PDC"), ("dz", "DouZero-ADP")):
        print(f"=== v2 Peasant Teams vs SAME Landlord ({title}) ===", flush=True)
        for pk in ("v2_d32", "v2_thick", "v2_d64"):
            diag(pk, l_kind)


if __name__ == "__main__":
    main()
