"""Unit tests for ``douloop.mlx_model.MlxDouLoopNet`` (fused AdaLN parity, padding invariance, compile)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx.utils import tree_flatten  # noqa: E402

from douloop.mlx_model import MlxDouLoopNet  # noqa: E402
from douloop.model import DouLoopConfig  # noqa: E402
from nano_ml.mlx_fused_kernels import _metal_ok  # noqa: E402

pytestmark = pytest.mark.skipif(not _metal_ok(), reason="Metal GPU required for MLX fused tests")


def _make_inputs(bsz: int, h_len: int, m_len: int, seed: int = 123, dtype=mx.float32):
    mx.random.seed(seed)
    s = mx.random.normal((bsz, 182)).astype(dtype)
    h = mx.random.normal((bsz, h_len, 24)).astype(dtype)
    a = mx.random.normal((bsz, m_len, 32)).astype(dtype)
    r = mx.random.normal((bsz, 12)).astype(dtype)
    hv = mx.arange(h_len)[None, :] < mx.array([(i % h_len) + 1 for i in range(bsz)])[:, None]
    av = mx.arange(m_len)[None, :] < mx.array([max(1, (i * 3) % m_len + 1) for i in range(bsz)])[:, None]
    return s, h, a, r, hv, av


def _set_fused(model: MlxDouLoopNet, flag: bool) -> None:
    model.use_fused_msl = flag
    for blk in (*model.pre_blocks, *model.loop_blocks, *model.post_blocks, *model.cross_blocks):
        blk.use_fused_msl = flag


def _max_rel(a: mx.array, b: mx.array) -> float:
    e = mx.abs(a.astype(mx.float32) - b.astype(mx.float32)) / mx.maximum(mx.abs(b.astype(mx.float32)), 1.0)
    mx.eval(e)
    return float(mx.max(e).item())


@pytest.mark.parametrize(
    "d_model,num_heads,h_len,m_len,loops",
    [
        (32, 2, 24, 16, 3),
        (32, 4, 32, 32, 1),
        (48, 4, 24, 16, 3),  # d=48 falls back cleanly
        (64, 4, 64, 96, 3),
    ],
)
def test_fused_vs_pure_fwd_and_grads(d_model: int, num_heads: int, h_len: int, m_len: int, loops: int) -> None:
    mx.random.seed(2026)
    cfg = DouLoopConfig(
        static_dim=182,
        hist_dim=24,
        act_dim=32,
        rule_dim=12,
        max_hist=64,
        d_model=d_model,
        num_heads=num_heads,
        default_loops=loops,
    )
    model = MlxDouLoopNet(cfg, use_fused_msl=False)
    keys_pure = [k for k, _ in tree_flatten(model.parameters())]
    s, h, a, r, hv, av = _make_inputs(8, h_len, m_len)

    def loss_fn(m, s_, h_, a_, r_, hv_, av_):
        logits, wp, ev = m(s_, h_, a_, r_, hv_, av_, num_loops=loops)
        valid_logits = mx.where(av_, logits, 0.0)
        return mx.mean(valid_logits**2) + mx.mean(wp**2) + mx.mean(ev**2)

    out_p = model(s, h, a, r, hv, av, num_loops=loops)
    val_p, grads_p = nn.value_and_grad(model, loss_fn)(model, s, h, a, r, hv, av)
    mx.eval(*out_p, val_p, grads_p)

    _set_fused(model, True)
    keys_fused = [k for k, _ in tree_flatten(model.parameters())]
    assert keys_pure == keys_fused

    out_f = model(s, h, a, r, hv, av, num_loops=loops)
    val_f, grads_f = nn.value_and_grad(model, loss_fn)(model, s, h, a, r, hv, av)
    mx.eval(*out_f, val_f, grads_f)

    # Compare only valid action logits (masked positions are fixed at -1e4)
    l_p = mx.where(av, out_p[0], 0.0)
    l_f = mx.where(av, out_f[0], 0.0)
    assert _max_rel(l_f, l_p) <= 3e-5
    assert _max_rel(out_f[1], out_p[1]) <= 3e-5
    assert _max_rel(out_f[2], out_p[2]) <= 3e-5

    flat_p = dict(tree_flatten(grads_p))
    flat_f = dict(tree_flatten(grads_f))
    for k in flat_p:
        err = _max_rel(flat_f[k], flat_p[k])
        assert err <= 1e-4, f"d={d_model} H={num_heads} grad {k}: err={err:.3e}"


def test_padding_mask_invariance() -> None:
    mx.random.seed(7)
    cfg = DouLoopConfig(static_dim=182, hist_dim=24, act_dim=32, rule_dim=12, max_hist=64, d_model=32, num_heads=2, default_loops=3)
    model = MlxDouLoopNet(cfg, use_fused_msl=True)
    s, h, a, r, hv, av = _make_inputs(4, 24, 16)
    h_junk = mx.where(hv[:, :, None], h, mx.array(999.0))
    a_junk = mx.where(av[:, :, None], a, mx.array(-999.0))

    l1, wp1, ev1 = model(s, h, a, r, hv, av, num_loops=3)
    l2, wp2, ev2 = model(s, h_junk, a_junk, r, hv, av, num_loops=3)
    mx.eval(l1, wp1, ev1, l2, wp2, ev2)

    assert _max_rel(mx.where(av, l1, 0.0), mx.where(av, l2, 0.0)) <= 1e-4
    assert _max_rel(wp1, wp2) <= 1e-4
    assert _max_rel(ev1, ev2) <= 1e-4


def test_compiled_bf16_step_matches_pure() -> None:
    mx.random.seed(99)
    cfg = DouLoopConfig(static_dim=182, hist_dim=24, act_dim=32, rule_dim=12, max_hist=64, d_model=32, num_heads=2, default_loops=3)
    model = MlxDouLoopNet(cfg, use_fused_msl=True)
    s, h, a, r, hv, av = _make_inputs(16, 24, 16, dtype=mx.bfloat16)

    @mx.compile
    def fwd(s_, h_, a_, r_, hv_, av_):
        return model(s_, h_, a_, r_, hv_, av_, num_loops=3)

    out_c = fwd(s, h, a, r, hv, av)
    _set_fused(model, False)
    out_p = model(s, h, a, r, hv, av, num_loops=3)
    mx.eval(*out_c, *out_p)
    assert _max_rel(mx.where(av, out_c[0], 0.0), mx.where(av, out_p[0], 0.0)) <= 3e-2
    assert _max_rel(out_c[1], out_p[1]) <= 3e-2
    assert _max_rel(out_c[2], out_p[2]) <= 3e-2


def test_role_in_adaln_param_delta_and_parity() -> None:
    mx.random.seed(2027)
    base_cfg = DouLoopConfig(static_dim=182, hist_dim=24, act_dim=32, rule_dim=12, max_hist=64, d_model=32, num_heads=4, default_loops=3)
    role_cfg = DouLoopConfig(static_dim=182, hist_dim=24, act_dim=32, rule_dim=12, max_hist=64, d_model=32, num_heads=4, default_loops=3, role_in_adaln=True)
    m_base = MlxDouLoopNet(base_cfg, use_fused_msl=True)
    m_role = MlxDouLoopNet(role_cfg, use_fused_msl=True)
    n_base = sum(int(v.size) for _, v in tree_flatten(m_base.parameters()))
    n_role = sum(int(v.size) for _, v in tree_flatten(m_role.parameters()))
    assert n_role - n_base == 96  # exactly +3 * 32 weights on rule_enc0

    s, h, a, r, hv, av = _make_inputs(6, 24, 16)
    out_f = m_role(s, h, a, r, hv, av, num_loops=3)
    _set_fused(m_role, False)
    out_p = m_role(s, h, a, r, hv, av, num_loops=3)
    mx.eval(*out_f, *out_p)
    assert _max_rel(mx.where(av, out_f[0], 0.0), mx.where(av, out_p[0], 0.0)) <= 3e-5
    assert _max_rel(out_f[1], out_p[1]) <= 3e-5
    assert _max_rel(out_f[2], out_p[2]) <= 3e-5


def test_v2_semantic_tokens_compact_cond_and_act_loops() -> None:
    mx.random.seed(2028)
    cfg_v2 = DouLoopConfig(
        static_dim=182,
        hist_dim=24,
        act_dim=32,
        rule_dim=12,
        max_hist=64,
        d_model=32,
        num_heads=4,
        default_loops=3,
        role_in_adaln=True,
        cond_dim=16,
        semantic_tokens=True,
        act_loops=2,
    )
    model = MlxDouLoopNet(cfg_v2, use_fused_msl=True)
    n_v2 = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    assert n_v2 < 92_000, f"expected compact v2 (<92K), got {n_v2}"

    s, h, a, r, hv, av = _make_inputs(6, 24, 16)
    out_f = model(s, h, a, r, hv, av, num_loops=3)
    def loss_fn(m):
        l, wp, ev = m(s, h, a, r, hv, av, num_loops=3)
        return mx.mean(mx.where(av, l, 0.0) ** 2) + mx.mean(wp**2) + mx.mean(ev**2)
    val_f, grads_f = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(*out_f, val_f, grads_f)

    _set_fused(model, False)
    out_p = model(s, h, a, r, hv, av, num_loops=3)
    val_p, grads_p = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(*out_p, val_p, grads_p)

    assert _max_rel(mx.where(av, out_f[0], 0.0), mx.where(av, out_p[0], 0.0)) <= 4e-5
    assert _max_rel(out_f[1], out_p[1]) <= 4e-5
    assert _max_rel(out_f[2], out_p[2]) <= 4e-5
    flat_f = dict(tree_flatten(grads_f))
    flat_p = dict(tree_flatten(grads_p))
    for k in flat_p:
        assert _max_rel(flat_f[k], flat_p[k]) <= 2e-4, f"v2 grad mismatch on {k}"
