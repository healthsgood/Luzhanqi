"""Game-agnostic unit tests for ``nano_ml.mlx_fused_kernels`` (Metal MSL forward & backward)."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from nano_ml import mlx_fused_kernels as fk  # noqa: E402
from nano_ml.mlx_fused_kernels import (  # noqa: E402
    adaln_supported,
    attn_supported,
    fused_adaln_rms_norm,
    fused_msl_enabled,
    fused_qknorm_graph_attn,
    ref_adaln_rms_norm,
    ref_qknorm_graph_attn,
)

pytestmark = pytest.mark.skipif(not fk._metal_ok(), reason="Metal GPU required for fused MSL kernels")

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}
FWD_TOL = {"float32": (1e-5, 1e-6), "bfloat16": (2e-2, 2e-3), "float16": (5e-3, 5e-4)}
EPS = 1e-6


def _f32(a: mx.array) -> mx.array:
    return a.astype(mx.float32)


def _scaled_err(a: mx.array, ref: mx.array) -> tuple[float, float]:
    a32, r32 = _f32(a), _f32(ref)
    e = mx.abs(a32 - r32) / mx.maximum(mx.abs(r32), 1.0)
    mx.eval(e)
    return float(mx.max(e).item()), float(mx.mean(e).item())


def test_env_switch_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NANO_ML_FUSED", raising=False)
    monkeypatch.delenv("JUNQI_MSL_FUSED", raising=False)
    assert fused_msl_enabled(None) is fk.FUSED_MSL_DEFAULT
    assert fused_msl_enabled(False) is False
    assert fused_msl_enabled(True) is True

    monkeypatch.setenv("JUNQI_MSL_FUSED", "0")
    assert fused_msl_enabled(None) is False
    # NANO_ML_FUSED overrides JUNQI_MSL_FUSED
    monkeypatch.setenv("NANO_ML_FUSED", "1")
    assert fused_msl_enabled(None) is True
    # Explicit override wins over both
    assert fused_msl_enabled(False) is False


def test_shape_support_guards() -> None:
    assert adaln_supported(32) is True
    assert adaln_supported(64) is True
    assert adaln_supported(128) is True
    assert adaln_supported(48) is False  # not a multiple of 32 -> must fall back cleanly
    assert attn_supported(24, 32, 2) is True  # hd=16
    assert attn_supported(24, 32, 4) is True  # hd=8
    assert attn_supported(64, 64, 4) is True  # hd=16
    assert attn_supported(24, 48, 4) is False  # hd=12 -> unsupported


@pytest.mark.parametrize("d_model", [32, 64, 128])
@pytest.mark.parametrize("seq", [1, 16, 24, 64])
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_adaln_forward_accuracy(d_model: int, seq: int, dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    mx.random.seed(100 + d_model + seq)
    bsz = 16
    x = mx.random.normal((bsz, seq, d_model)).astype(dt)
    w = (mx.ones((d_model,)) + 0.1 * mx.random.normal((d_model,))).astype(dt)
    g = mx.random.normal((bsz, d_model)).astype(dt)
    b = mx.random.normal((bsz, d_model)).astype(dt)

    out = fused_adaln_rms_norm(x, w, g, b, EPS)
    truth = ref_adaln_rms_norm(_f32(x), _f32(w), _f32(g), _f32(b), EPS)
    mx.eval(out, truth)

    max_e, mean_e = _scaled_err(out, truth)
    tol_max, tol_mean = FWD_TOL[dtype_name]
    assert max_e <= tol_max and mean_e <= tol_mean, f"d={d_model} T={seq} {dtype_name}: max={max_e:.3e} mean={mean_e:.3e}"


def test_adaln_fallback_matches_ref_and_logs_once_for_d48(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    fk.reset_fallback_warnings()
    mx.random.seed(7)
    x = mx.random.normal((8, 24, 48))
    w = mx.ones((48,))
    g = mx.random.normal((8, 48))
    b = mx.random.normal((8, 48))
    out = fused_adaln_rms_norm(x, w, g, b, EPS)
    out2 = fused_adaln_rms_norm(x, w, g, b, EPS)
    ref = ref_adaln_rms_norm(x, w, g, b, EPS)
    mx.eval(out, out2, ref)
    assert _scaled_err(out, ref)[0] == 0.0
    combined = capsys.readouterr().out + "\n".join(r.message for r in caplog.records)
    assert combined.count("falling back to pure MLX") == 1
    assert "d_model=48" in combined


def test_graph_attn_fallback_logs_once_for_dh12(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    fk.reset_fallback_warnings()
    mx.random.seed(8)
    qkv = mx.random.normal((2, 16, 3 * 48))
    qw = mx.ones((12,))
    kw = mx.ones((12,))
    rb = mx.zeros((4, 4))
    rel = mx.zeros((16, 16), dtype=mx.int32)
    out1 = fused_qknorm_graph_attn(qkv, qw, kw, rb, rel, 0.25, EPS)
    out2 = fused_qknorm_graph_attn(qkv, qw, kw, rb, rel, 0.25, EPS)
    mx.eval(out1, out2)
    combined = capsys.readouterr().out + "\n".join(r.message for r in caplog.records)
    assert combined.count("falling back to pure MLX") == 1
    assert "head_dim=12" in combined


@pytest.mark.parametrize("d_model", [32, 64])
def test_adaln_vjp_and_finite_diff_fp32(d_model: int) -> None:
    mx.random.seed(42 + d_model)
    bsz, seq = 4, 16
    x = mx.random.normal((bsz, seq, d_model))
    w = mx.ones((d_model,)) + 0.1 * mx.random.normal((d_model,))
    g = mx.random.normal((bsz, d_model))
    b = mx.random.normal((bsz, d_model))
    dy = mx.random.normal((bsz, seq, d_model))

    def f_fused(x_, w_, g_, b_):
        return mx.sum(fused_adaln_rms_norm(x_, w_, g_, b_, EPS) * dy)

    def f_ref(x_, w_, g_, b_):
        return mx.sum(ref_adaln_rms_norm(x_, w_, g_, b_, EPS) * dy)

    gf = mx.grad(f_fused, argnums=(0, 1, 2, 3))(x, w, g, b)
    gr = mx.grad(f_ref, argnums=(0, 1, 2, 3))(x, w, g, b)
    mx.eval(*gf, *gr)
    for name, a, r in zip(("dx", "dw", "dg", "db"), gf, gr):
        max_e, _ = _scaled_err(a, r)
        assert max_e <= 2e-5, f"adaln d={d_model} {name}: max={max_e:.3e}"

    # Finite-difference spot check on x[0, 0, 0] and g[0, 0]
    h = 1e-3
    x_np = np.array(x)
    xp = x_np.copy(); xp[0, 0, 0] += h
    xm = x_np.copy(); xm[0, 0, 0] -= h
    fd = float((f_fused(mx.array(xp), w, g, b) - f_fused(mx.array(xm), w, g, b)).item()) / (2 * h)
    an = float(gf[0][0, 0, 0].item())
    assert abs(fd - an) <= 5e-3 * max(1.0, abs(an)), f"FD mismatch: fd={fd} an={an}"


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_adaln_zero_input_eps_guard(dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    x = mx.zeros((4, 16, 32), dtype=dt)
    w = mx.ones((32,), dtype=dt)
    g = mx.zeros((4, 32), dtype=dt)
    b = mx.zeros((4, 32), dtype=dt)
    dy = mx.ones((4, 16, 32), dtype=dt)
    grads = mx.grad(lambda x_, w_, g_, b_: mx.sum(fused_adaln_rms_norm(x_, w_, g_, b_, EPS) * dy), argnums=(0, 1, 2, 3))(
        x, w, g, b
    )
    mx.eval(*grads)
    for gr in grads:
        assert bool(mx.all(mx.isfinite(gr)).item())


@pytest.mark.parametrize("d_model,num_heads,seq", [(32, 2, 24), (32, 4, 24), (64, 4, 32)])
def test_graph_attn_fwd_bwd_and_determinism(d_model: int, num_heads: int, seq: int) -> None:
    mx.random.seed(99 + d_model + num_heads)
    bsz, nrel = 8, 4
    scale = float(d_model // num_heads) ** -0.5
    qkv = mx.random.normal((bsz, seq, 3 * d_model))
    qw = mx.ones((d_model // num_heads,))
    kw = mx.ones((d_model // num_heads,))
    rb = 0.1 * mx.random.normal((nrel, num_heads))
    rel = mx.array(np.random.default_rng(7).integers(0, nrel, size=(seq, seq), dtype=np.int32))
    dy = mx.random.normal((bsz, seq, d_model))

    def f_fused(qkv_, qw_, kw_, rb_):
        return mx.sum(fused_qknorm_graph_attn(qkv_, qw_, kw_, rb_, rel, scale, EPS) * dy)

    def f_ref(qkv_, qw_, kw_, rb_):
        return mx.sum(ref_qknorm_graph_attn(qkv_, qw_, kw_, rb_, rel, scale, EPS) * dy)

    out_f = fused_qknorm_graph_attn(qkv, qw, kw, rb, rel, scale, EPS)
    out_r = ref_qknorm_graph_attn(qkv, qw, kw, rb, rel, scale, EPS)
    mx.eval(out_f, out_r)
    assert _scaled_err(out_f, out_r)[0] <= 2e-5

    gf1 = mx.grad(f_fused, argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)
    gf2 = mx.grad(f_fused, argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)
    gr = mx.grad(f_ref, argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)
    mx.eval(*gf1, *gf2, *gr)
    for name, a1, a2, r in zip(("dqkv", "dqw", "dkw", "drb"), gf1, gf2, gr):
        assert float(mx.max(mx.abs(a1 - a2)).item()) == 0.0, f"non-deterministic {name}"
        assert _scaled_err(a1, r)[0] <= 5e-5, f"{name}: max={_scaled_err(a1, r)[0]:.3e}"
