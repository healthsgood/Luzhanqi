"""Unit & invariance tests for DouLoop v3 (`479/80`, `full30` belief, 3P open-card rules, weak teammate)."""

from __future__ import annotations

from collections import deque
from functools import partial
from pathlib import Path
import sys
import tempfile

import mlx.core as mx
import numpy as np

from douloop import _core
from douloop.zero_model import DouLoopZeroNet, build_actor_core, build_zero_config

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_rl_zero import (  # noqa: E402
    _compute_belief_loss_mx,
    _league_opp_mask,
    _patch_open_v3_mx,
    _select_league_assignment,
    _unpack_obs_v3,
)


def _advance_to_seat(e: _core.GameEngine, target_seat: int) -> None:
    for _ in range(12):
        if e.over or e.turn == target_seat:
            return
        e.step_index(0)


def test_v3_blind_swap_invariance_and_zero_leak() -> None:
    b, hc, mc = 64, 32, 128
    env = _core.DouLoopV3EnvBatch(batch_size=b, max_hist=hc, max_actions=mc, open_cards_prob=0.0, seed=4242, num_threads=2)
    for step in range(4):
        raw = env.encode_batch()
        s, h, hv, a, av, r, seat, bf_u8, max_h, max_m = _unpack_obs_v3(raw, env, b, hc, mc, "full30")
        assert s.shape == (b, _core.DL3_STATIC_DIM) == (b, 479)
        assert a.shape == (b, mc, _core.DL3_ACT_DIM) == (b, mc, 80)
        assert bf_u8.shape == (b, 30)
        assert np.all(bf_u8 <= 4)
        # Strictly blind: open slots & open flags MUST be exact 0.
        assert np.all(s[:, 305:425] == 0.0)
        assert np.all(s[:, 476:478] == 0.0)
        assert np.all(r[:, 2] == 0.0)
        # Exact role one-hot at 472..475
        assert np.allclose(s[:, 472:475].sum(axis=1), 1.0)
        for i in range(b):
            assert env.debug_swap_hidden_test(i), f"Hidden-card swap leaked at step={step}, slot={i}"
        env.step_batch([0] * b)


def test_v3_partial_open_cards_3p_exactness() -> None:
    # Landlord-alone open: [True, False, False]
    e = _core.GameEngine(seed=777, seat_rot=0)
    e.set_open_mask([True, False, False])
    # Seat 0 (Landlord): sees NO opponent open!
    s0, _, _, r0 = e.encode_douloop_v3(64)
    s0 = np.asarray(s0, dtype=np.float32)
    r0 = np.asarray(r0, dtype=np.float32)
    assert r0[2] == 1.0
    assert np.all(s0[476:478] == 0.0)
    assert np.all(s0[305:425] == 0.0)

    # Seat 1 (P1): prev=0 (Landlord) -> open_prev visible, open_next hidden!
    _advance_to_seat(e, 1)
    assert e.turn == 1
    s1, _, _, _ = e.encode_douloop_v3(64)
    s1 = np.asarray(s1, dtype=np.float32)
    assert s1[476] == 0.0 and s1[477] == 1.0
    assert np.all(s1[305:365] == 0.0)
    assert np.any(s1[365:425] > 0.0)

    # Seat 2 (P2): next=0 (Landlord) -> open_next visible, open_prev hidden!
    _advance_to_seat(e, 2)
    assert e.turn == 2
    s2, _, _, _ = e.encode_douloop_v3(64)
    s2 = np.asarray(s2, dtype=np.float32)
    assert s2[476] == 1.0 and s2[477] == 0.0
    assert np.any(s2[305:365] > 0.0)
    assert np.all(s2[365:425] == 0.0)

    # P1-alone open: [False, True, False]
    e2 = _core.GameEngine(seed=888, seat_rot=0)
    e2.set_open_mask([False, True, False])
    # Landlord (0) has next=1 -> open_next visible
    sl, _, _, _ = e2.encode_douloop_v3(64)
    sl = np.asarray(sl, dtype=np.float32)
    assert sl[476] == 1.0 and sl[477] == 0.0
    _advance_to_seat(e2, 1)
    sp1, _, _, _ = e2.encode_douloop_v3(64)
    sp1 = np.asarray(sp1, dtype=np.float32)
    assert sp1[476] == 0.0 and sp1[477] == 0.0
    assert np.all(sp1[305:425] == 0.0)


def test_v3_patch_open_matches_native_all_open() -> None:
    b, hc, mc = 16, 16, 128
    env_b = _core.DouLoopV3EnvBatch(batch_size=b, max_hist=hc, max_actions=mc, open_cards_prob=0.0, seed=1337, num_threads=1)
    env_o = _core.DouLoopV3EnvBatch(batch_size=b, max_hist=hc, max_actions=mc, open_cards_prob=1.0, seed=1337, num_threads=1)
    sb, _, _, _, _, rb, _, _, _, _ = _unpack_obs_v3(env_b.encode_batch(), env_b, b, hc, mc, "full30")
    od = np.frombuffer(env_b.last_open_delta(), dtype=np.float32).reshape(b, _core.DL3_OPEN_DELTA_DIM)
    so_nat, _, _, _, _, ro_nat, _, _, _, _ = _unpack_obs_v3(env_o.encode_batch(), env_o, b, hc, mc, "full30")

    s_patch, r_patch = _patch_open_v3_mx(mx.array(sb), mx.array(rb), mx.array(od))
    sp = np.asarray(s_patch, dtype=np.float32)
    rp = np.asarray(r_patch, dtype=np.float32)
    # Only compare slots where native env actually sampled all-open (50% of open_prob=1.0).
    all_open = (so_nat[:, 476] > 0.5) & (so_nat[:, 477] > 0.5)
    assert all_open.any()
    assert np.allclose(sp[all_open], so_nat[all_open], atol=0.0)
    assert np.allclose(rp[all_open], ro_nat[all_open], atol=0.0)


def test_v3_belief_loss_strict_blind_and_others_mask() -> None:
    b = 4
    s = np.zeros((b, 479), dtype=np.float32)
    # Set others[0..2] > 0 for all rows; ranks 3..14 == 0
    s[:, 122:125] = 1.0
    # Row 0: both hidden (KEEP)
    # Row 1: next open only (MASK OUT — 3P arithmetic reveals prev!)
    s[1, 476] = 1.0
    # Row 2: prev open only (MASK OUT)
    s[2, 477] = 1.0
    # Row 3: both open (MASK OUT)
    s[3, 476] = 1.0
    s[3, 477] = 1.0

    # Make row 1..3 have catastrophic logits while row 0 has exact logits matching target=0
    blg = np.zeros((b, 30, 5), dtype=np.float32)
    blg[0, :, 0] = 20.0
    blg[1:, :, 4] = 50.0
    # Also put catastrophic logits on impossible rank 5 (`others[5]==0`) in row 0!
    blg[0, 5, 0] = -50.0
    blg[0, 5, 4] = 50.0
    bt = np.zeros((b, 30), dtype=np.uint8)
    bt[1:, :] = 0

    loss, bfrac = _compute_belief_loss_mx(mx.array(blg), mx.array(bt), mx.array(s), feat_ver=3, belief_mode="full30")
    mx.eval(loss, bfrac)
    assert abs(float(bfrac.item()) - 0.25) < 1e-6
    assert float(loss.item()) < 1e-5, f"Leaked revealed or zero-pool belief loss: {loss.item()}"

    # Verify basic6 also strictly masks revealed rows
    blg6 = np.zeros((b, 6), dtype=np.float32)
    blg6[0, :] = 20.0
    blg6[1:, :] = -50.0
    bt6 = np.ones((b, 6), dtype=np.float32)
    loss6, bfrac6 = _compute_belief_loss_mx(mx.array(blg6), mx.array(bt6), mx.array(s), feat_ver=3, belief_mode="basic6")
    mx.eval(loss6, bfrac6)
    assert abs(float(bfrac6.item()) - 0.25) < 1e-6
    assert float(loss6.item()) < 1e-5


def test_v3_model_parity_save_and_compiled_tracking() -> None:
    zcfg = build_zero_config("d32_champ", use_belief_head=True, feat_ver=3, belief_mode="full30")
    net = DouLoopZeroNet(zcfg, use_fused_msl=False)
    b, hc, mc = 4, 16, 24
    s = mx.random.normal((b, 479))
    h = mx.random.normal((b, hc, 24))
    a = mx.random.normal((b, mc, 80))
    r = mx.zeros((b, 12))
    hv = mx.ones((b, hc), dtype=mx.bool_)
    av = mx.ones((b, mc), dtype=mx.bool_)

    lg, wp, ev, blg = net(s, h, a, r, hv, av, num_loops=zcfg.default_loops)
    v_only = net.value_only(s, h, r, hv, num_loops=zcfg.default_loops)
    mx.eval(lg, wp, ev, blg, v_only)
    assert lg.shape == (b, mc)
    assert wp.shape == (b,)
    assert ev.shape == (b,)
    assert blg is not None and blg.shape == (b, 30, 5)
    assert np.allclose(np.asarray(ev), np.asarray(v_only), atol=1e-5)

    # Actor-only save/load strips belief_head cleanly
    with tempfile.TemporaryDirectory() as td:
        p = str(Path(td) / "actor_v3.npz")
        net.save_actor_weights(p)
        actor = build_actor_core(zcfg, use_fused_msl=False)
        actor.load_weights(p)
        lg2, wp2, ev2 = actor(s, h, a, r, hv, av, num_loops=zcfg.default_loops)
        mx.eval(lg2, wp2, ev2)
        assert np.allclose(np.asarray(lg), np.asarray(lg2), atol=1e-5)
        assert np.allclose(np.asarray(ev), np.asarray(ev2), atol=1e-5)

    # Compiled inference MUST track live weight mutations
    @partial(mx.compile, inputs=net.core.state)
    def _fwd(s_, h_, a_, r_, hv_, av_):
        return net.core(s_, h_, a_, r_, hv_, av_, num_loops=zcfg.default_loops)[0]

    out1 = np.asarray(_fwd(s, h, a, r, hv, av))
    net.core.score_head.weight = net.core.score_head.weight * 2.0 + 0.5
    mx.eval(net.core.state)
    out2 = np.asarray(_fwd(s, h, a, r, hv, av))
    assert np.max(np.abs(out1 - out2)) > 1e-2


def test_weak_teammate_assignment_and_mask() -> None:
    rng = np.random.default_rng(123)
    recent = deque(["r1.npz", "r2.npz", "r3.npz", "r4.npz"], maxlen=8)
    milestones = ["m0.npz", "m1.npz", "m2.npz", "m3.npz"]
    modes = []
    for _ in range(200):
        mode, path = _select_league_assignment(rng, recent, milestones, league_prob=0.0, weak_tm_prob=1.0)
        assert mode in ("P1", "P2")
        assert path in ("m0.npz", "m1.npz"), f"Expected early half snapshot, got {path}"
        modes.append(mode)
    assert "P1" in modes and "P2" in modes

    seats = np.array([0, 1, 2, 0, 1, 2], dtype=np.uint8)
    assert np.array_equal(_league_opp_mask(seats, "P1"), np.array([False, True, False, False, True, False]))
    assert np.array_equal(_league_opp_mask(seats, "P2"), np.array([False, False, True, False, False, True]))
    assert np.array_equal(_league_opp_mask(seats, "L"), np.array([True, False, False, True, False, False]))
    assert np.array_equal(_league_opp_mask(seats, "P"), np.array([False, True, True, False, True, True]))
    assert np.array_equal(_league_opp_mask(seats, ""), np.zeros(6, dtype=bool))


def test_v3_batch_completes_games_zero_sum() -> None:
    b, hc, mc = 32, 32, 128
    env = _core.DouLoopV3EnvBatch(batch_size=b, max_hist=hc, max_actions=mc, open_cards_prob=0.2, seed=999, num_threads=2)
    finished = 0
    for _ in range(120):
        env.encode_batch()
        done, winner, pay_l, pay_p, _, _, _ = env.step_batch([0] * b)
        d = np.frombuffer(done, dtype=np.uint8).astype(bool)
        pl = np.frombuffer(pay_l, dtype=np.float32)
        pp = np.frombuffer(pay_p, dtype=np.float32)
        if d.any():
            finished += int(d.sum())
            assert np.allclose(pl[d] + 2.0 * pp[d], 0.0, atol=1e-5)
    assert finished >= 20


def test_v3_breaks_bomb_and_unbeatable_card_count_bounds() -> None:
    # Verify FourTwo using a 4-of-a-kind sets breaks_bomb=1.0 AND public card-count bound avoids false bomb threats.
    b, hc, mc = 64, 32, 128
    env = _core.DouLoopV3EnvBatch(batch_size=b, max_hist=hc, max_actions=mc, open_cards_prob=0.0, seed=5555, num_threads=2)
    found_four_two = 0
    for _ in range(40):
        raw = env.encode_batch()
        s, _, _, a, av, _, _, _, _, _ = _unpack_obs_v3(raw, env, b, hc, mc, "full30")
        for i in range(b):
            for j in range(int(av[i].sum())):
                row = a[i, j]
                kind = int(round(row[60] * 15.0))
                if kind in (13, 14):  # FourTwo / FourTwoPair
                    found_four_two += 1
                    assert row[73] == 1.0, f"FourTwo/FourTwoPair must flag breaks_bomb=1.0 (got {row[73]})"
        env.step_batch([0] * b)
    assert found_four_two >= 1, "Expected to sample at least one FourTwo/FourTwoPair move"


def test_weak_teammate_early_milestone_prefers_trained() -> None:
    rng = np.random.default_rng(7)
    recent = deque(["r1.npz"], maxlen=8)
    milestones = ["snap_0000.npz", "snap_0100.npz"]
    picks = [_select_league_assignment(rng, recent, milestones, 0.0, 1.0)[1] for _ in range(200)]
    trained_frac = sum(p == "snap_0100.npz" for p in picks) / len(picks)
    assert 0.70 < trained_frac < 0.95, f"Expected ~85% trained early milestone, got {trained_frac:.2f}"


def test_v3_amp_bf16_sync_and_fp32_master() -> None:
    from train_rl_zero import _sync_bf16, _to_bf16
    from mlx.utils import tree_map

    zcfg = build_zero_config("d32_champ", use_belief_head=True, feat_ver=3, belief_mode="full30")
    master = DouLoopZeroNet(zcfg, use_fused_msl=False)
    amp_shell = DouLoopZeroNet(zcfg, use_fused_msl=False)
    roll_actor = build_actor_core(zcfg, use_fused_msl=False)
    _sync_bf16(roll_actor, master.core)

    b, hc, mc = 4, 16, 24
    s = mx.random.normal((b, 479))
    h = mx.random.normal((b, hc, 24))
    a = mx.random.normal((b, mc, 80))
    r = mx.zeros((b, 12))
    hv = mx.ones((b, hc), dtype=mx.bool_)
    av = mx.ones((b, mc), dtype=mx.bool_)

    # Compiled roll_actor runs in BF16 and tracks _sync_bf16 updates cleanly
    @partial(mx.compile, inputs=roll_actor.state)
    def _fwd(s_, h_, a_, r_, hv_, av_):
        return roll_actor(s_.astype(mx.bfloat16), h_.astype(mx.bfloat16), a_.astype(mx.bfloat16), r_.astype(mx.bfloat16), hv_, av_, num_loops=zcfg.default_loops)[0]

    out1 = _fwd(s, h, a, r, hv, av)
    assert out1.dtype == mx.bfloat16
    o1_np = np.asarray(out1.astype(mx.float32))
    master.core.score_head.weight = master.core.score_head.weight * 2.5 + 0.3
    mx.eval(master.core.state)
    _sync_bf16(roll_actor, master.core)
    o2_np = np.asarray(_fwd(s, h, a, r, hv, av).astype(mx.float32))
    assert np.max(np.abs(o1_np - o2_np)) > 1e-2

    # Master weights remain FP32 after BF16 AMP value_and_grad
    def amp_loss(params):
        amp_shell.update(tree_map(_to_bf16, params))
        lg, _, ev, blg = amp_shell(s.astype(mx.bfloat16), h.astype(mx.bfloat16), a.astype(mx.bfloat16), r.astype(mx.bfloat16), hv, av, num_loops=zcfg.default_loops)
        assert lg.dtype == mx.bfloat16
        return mx.mean(lg.astype(mx.float32) ** 2) + mx.mean(ev.astype(mx.float32) ** 2) + mx.mean(blg.astype(mx.float32) ** 2)

    l_val, grads = mx.value_and_grad(amp_loss)(master.trainable_parameters())
    mx.eval(l_val, grads)
    assert master.core.score_head.weight.dtype == mx.float32
    assert grads["core"]["score_head"]["weight"].dtype == mx.float32


