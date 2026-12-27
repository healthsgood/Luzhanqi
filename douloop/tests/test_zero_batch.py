"""Unit tests for Rust DouLoopEnvBatch and DouLoopZeroNet (parity, zero-sum, belief head, no leakage)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from douloop import _core
from douloop.zero_model import DouLoopZeroNet, build_zero_config


def test_env_batch_bitwise_parity_and_step():
    env = _core.DouLoopEnvBatch(batch_size=16, max_hist=64, max_actions=96, allow_spring_double=True, seed=1234, num_threads=4)
    sb, hb, hvb, ab, avb, rb, seatb, bfb, max_h, max_m = env.encode_batch()
    s = np.frombuffer(sb, dtype=np.float32).reshape(16, _core.DL_STATIC_FEATS)
    h = np.frombuffer(hb, dtype=np.float32).reshape(16, 64, _core.DL_HIST_DIM)
    hv = np.frombuffer(hvb, dtype=np.uint8).reshape(16, 64).astype(bool)
    a = np.frombuffer(ab, dtype=np.float32).reshape(16, 96, _core.DL_ACT_DIM)
    av = np.frombuffer(avb, dtype=np.uint8).reshape(16, 96).astype(bool)
    r = np.frombuffer(rb, dtype=np.float32).reshape(16, _core.DL_RULE_DIM)
    bf = np.frombuffer(bfb, dtype=np.float32).reshape(16, _core.DL_BELIEF_DIM)
    assert max_h >= 0 and max_m >= 2
    assert r[:, 5].min() == 1.0  # allow_spring_double flag enabled
    assert bf.min() >= 0.0 and bf.max() <= 1.0

    # Bitwise parity vs reference `encode_douloop_obs` on slots whose legal <= 96
    checked = 0
    for i in range(16):
        _, m_cand, over = env.debug_slot_turn(i)
        assert not over and m_cand >= 2  # forced m==1 moves must be auto-skipped!
        rs, rh, ra, rr = env.debug_slot_encode(i)
        rs_np = np.asarray(rs, dtype=np.float32)
        rh_np = np.asarray(rh, dtype=np.float32).reshape(64, _core.DL_HIST_DIM)
        rr_np = np.asarray(rr, dtype=np.float32)
        assert np.array_equal(s[i], rs_np)
        assert np.array_equal(h[i], rh_np)
        assert np.array_equal(hv[i], np.abs(rh_np).sum(axis=1) > 0)
        assert np.array_equal(r[i], rr_np)
        ra_np = np.asarray(ra, dtype=np.float32).reshape(-1, _core.DL_ACT_DIM)
        if ra_np.shape[0] <= 96:
            assert int(av[i].sum()) == ra_np.shape[0]
            assert np.array_equal(a[i, : ra_np.shape[0]], ra_np)
            checked += 1
    assert checked > 0

    # Run enough steps to finish multiple games and confirm exact zero-sum payoffs + auto-reset!
    rng = np.random.default_rng(7)
    finished = 0
    for _ in range(120):
        _, _, _, _, avb, _, _, _, _, _ = env.encode_batch()
        av = np.frombuffer(avb, dtype=np.uint8).reshape(16, 96).astype(bool)
        acts = [int(rng.integers(0, int(av[i].sum()))) for i in range(16)]
        db, wb, plb, ppb, _, _, epb = env.step_batch(acts)
        done = np.frombuffer(db, dtype=np.uint8).astype(bool)
        pay_l = np.frombuffer(plb, dtype=np.float32)
        pay_p = np.frombuffer(ppb, dtype=np.float32)
        ep = np.frombuffer(epb, dtype=np.uint16)
        winner = np.frombuffer(wb, dtype=np.int8)
        for i in np.nonzero(done)[0]:
            finished += 1
            assert winner[i] in (0, 1)
            assert abs(float(pay_l[i] + 2.0 * pay_p[i])) < 1e-5  # exact zero-sum!
            assert ep[i] > 0
    assert finished >= 4


def test_zero_model_belief_head_and_actor_export(tmp_path):
    zcfg = build_zero_config("d32_champ", use_belief_head=True)
    net = DouLoopZeroNet(zcfg, use_fused_msl=True)
    bsz, hh, mm = 4, 24, 16
    s = mx.random.normal((bsz, _core.DL_STATIC_FEATS))
    h = mx.random.normal((bsz, hh, _core.DL_HIST_DIM))
    a = mx.random.normal((bsz, mm, _core.DL_ACT_DIM))
    r = mx.random.normal((bsz, _core.DL_RULE_DIM))
    hv = mx.ones((bsz, hh), dtype=mx.bool_)
    av = mx.ones((bsz, mm), dtype=mx.bool_)
    bt = mx.zeros((bsz, _core.DL_BELIEF_DIM))

    lg, wp, ev, bl = net(s, h, a, r, hv, av)
    mx.eval(lg, wp, ev, bl)
    assert lg.shape == (bsz, mm)
    assert bl.shape == (bsz, _core.DL_BELIEF_DIM)

    # Grad flow through belief head + trunk
    def lfn(m):
        l, w, e, b = m(s, h, a, r, hv, av)
        return mx.mean(l) + mx.mean(w) + mx.mean(e) + mx.mean((b - bt) ** 2)

    loss, grads = nn.value_and_grad(net, lfn)(net)
    mx.eval(loss, grads)
    assert not bool(mx.isnan(loss).item())

    # Actor weights export cleanly without belief head and match core output
    out = str(tmp_path / "actor.npz")
    net.save_actor_weights(out)
    pure = DouLoopZeroNet(build_zero_config("d32_champ", use_belief_head=False), use_fused_msl=True)
    pure.load_actor_weights(out)
    lg2, wp2, ev2, bl2 = pure(s, h, a, r, hv, av)
    mx.eval(lg2, wp2, ev2)
    assert bl2 is None
    assert float(mx.max(mx.abs(lg - lg2)).item()) < 1e-5


def test_open_cards_mode_and_zero_leakage():
    # open_cards_prob=0.0 => strictly bitwise zero open slots!
    env_b = _core.DouLoopEnvBatch(batch_size=8, max_hist=64, max_actions=96, open_cards_prob=0.0, seed=42, num_threads=2)
    sb, *_ = env_b.encode_batch()
    s_b = np.frombuffer(sb, dtype=np.float32).reshape(8, _core.DL_STATIC_FEATS)
    assert np.all(s_b[:, 45:90] == 0.0)
    assert np.all(s_b[:, 118:120] == 0.0)

    # open_cards_prob=1.0 => every slot has allow_open_cards=1.0; when it's an opponent's turn to be revealed,
    # s_o[:, 118:120] shows them and matches open_delta (when Landlord alone is open and Landlord acts, both are 0!).
    env_o = _core.DouLoopEnvBatch(batch_size=16, max_hist=64, max_actions=96, open_cards_prob=1.0, seed=42, num_threads=2)
    sb, _, _, _, _, rb, *_, _ = env_o.encode_batch()
    s_o = np.frombuffer(sb, dtype=np.float32).reshape(16, _core.DL_STATIC_FEATS)
    r_o = np.frombuffer(rb, dtype=np.float32).reshape(16, _core.DL_RULE_DIM)
    od = np.frombuffer(env_o.last_open_delta(), dtype=np.float32).reshape(16, _core.DL_OPEN_DELTA_DIM)
    assert np.all(r_o[:, 2] == 1.0)
    assert int((s_o[:, 118:120].sum(axis=1) >= 1.0).sum()) >= 8
    for i in range(16):
        if s_o[i, 118] > 0.5:
            assert np.array_equal(s_o[i, 45:60], od[i, 0:15])
        if s_o[i, 119] > 0.5:
            assert np.array_equal(s_o[i, 75:90], od[i, 15:30])

    # value_only matches ev_pred from full forward!
    net = DouLoopZeroNet(build_zero_config("d32_lite", use_belief_head=False), use_fused_msl=True)
    h = mx.random.normal((4, 16, _core.DL_HIST_DIM))
    a = mx.random.normal((4, 12, _core.DL_ACT_DIM))
    r = mx.zeros((4, _core.DL_RULE_DIM))
    hv = mx.ones((4, 16), dtype=mx.bool_)
    av = mx.ones((4, 12), dtype=mx.bool_)
    s = mx.array(s_o[:4])
    _, _, ev_full, _ = net(s, h, a, r, hv, av)
    ev_fast = net.value_only(s, h, r, hv)
    mx.eval(ev_full, ev_fast)
    assert float(mx.max(mx.abs(ev_full - ev_fast)).item()) < 1e-5


def test_compiled_infer_tracks_weight_updates():
    """Regression test: @partial(mx.compile, inputs=net.state) must NEVER freeze stale weights."""
    from functools import partial

    net = DouLoopZeroNet(build_zero_config("d32_lite", use_belief_head=False), use_fused_msl=True)
    s = mx.random.normal((2, _core.DL_STATIC_FEATS))
    h = mx.random.normal((2, 16, _core.DL_HIST_DIM))
    a = mx.random.normal((2, 12, _core.DL_ACT_DIM))
    r = mx.zeros((2, _core.DL_RULE_DIM))
    hv = mx.ones((2, 16), dtype=mx.bool_)
    av = mx.ones((2, 12), dtype=mx.bool_)

    @partial(mx.compile, inputs=net.core.state)
    def _fwd(s_, h_, a_, r_, hv_, av_):
        lg, _, _ = net.core(s_, h_, a_, r_, hv_, av_)
        return lg

    y1 = np.asarray(_fwd(s, h, a, r, hv, av)).copy()
    net.core.score_head.weight = net.core.score_head.weight + 2.0
    y2 = np.asarray(_fwd(s, h, a, r, hv, av)).copy()
    assert not np.allclose(y1, y2, atol=1e-3), "Compiled rollout froze stale weights!"
