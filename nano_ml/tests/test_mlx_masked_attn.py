"""Unit tests for ``nano_ml.mlx_masked_attn`` (self/cross attn, mask invariance, VJP, fallback)."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from nano_ml import mlx_fused_kernels as fk  # noqa: E402
from nano_ml.mlx_masked_attn import (  # noqa: E402
    fused_qknorm_masked_attn,
    masked_attn_supported,
    ref_qknorm_masked_attn,
)

pytestmark = pytest.mark.skipif(not fk._metal_ok(), reason="Metal GPU required for fused MSL kernels")

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}
FWD_TOL = {"float32": (2e-5, 2e-6), "bfloat16": (3e-2, 3e-3), "float16": (6e-3, 6e-4)}
EPS = 1e-6


def _f32(a: mx.array) -> mx.array:
    return a.astype(mx.float32)


def _scaled_err(a: mx.array, ref: mx.array) -> tuple[float, float]:
    e = mx.abs(_f32(a) - _f32(ref)) / mx.maximum(mx.abs(_f32(ref)), 1.0)
    mx.eval(e)
    return float(mx.max(e).item()), float(mx.mean(e).item())


def _make_mask(bsz: int, sk: int, seed: int = 11) -> mx.array:
    rng = np.random.default_rng(seed)
    m = np.zeros((bsz, sk), dtype=bool)
    for b in range(bsz):
        cnt = int(rng.integers(1, sk + 1))
        m[b, :cnt] = True
    return mx.array(m)


@pytest.mark.parametrize(
    "sq,sk,d_model,num_heads",
    [
        (25, 25, 32, 2),   # self-attn, odd seq, hd=16
        (16, 25, 32, 2),   # cross-attn, sq < sk, hd=16
        (32, 33, 32, 4),   # cross-attn, hd=8
        (96, 65, 64, 4),   # DouDizhu full-cap cross-attn, hd=16
    ],
)
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_masked_attn_forward_accuracy(sq: int, sk: int, d_model: int, num_heads: int, dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    mx.random.seed(10 + sq + sk + d_model)
    bsz, dh = 8, d_model // num_heads
    scale = dh**-0.5
    q = mx.random.normal((bsz, sq, d_model)).astype(dt)
    k = mx.random.normal((bsz, sk, d_model)).astype(dt)
    v = mx.random.normal((bsz, sk, d_model)).astype(dt)
    qw = (mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))).astype(dt)
    kw = (mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))).astype(dt)
    mask = _make_mask(bsz, sk, seed=sq * 3 + sk)

    out = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, scale, EPS)
    truth = ref_qknorm_masked_attn(_f32(q), _f32(k), _f32(v), _f32(qw), _f32(kw), mask, scale, EPS)
    mx.eval(out, truth)
    max_e, mean_e = _scaled_err(out, truth)
    tol_max, tol_mean = FWD_TOL[dtype_name]
    assert max_e <= tol_max and mean_e <= tol_mean, f"{sq}x{sk} d={d_model} H={num_heads} {dtype_name}: max={max_e:.3e} mean={mean_e:.3e}"


@pytest.mark.parametrize(
    "sq,sk,d_model,num_heads",
    [
        (25, 25, 32, 2),
        (16, 25, 32, 2),
        (33, 17, 64, 4),
        (96, 65, 64, 4),
    ],
)
def test_masked_attn_vjp_determinism_and_mask_invariance(sq: int, sk: int, d_model: int, num_heads: int) -> None:
    mx.random.seed(77 + sq + sk)
    bsz, dh = 4, d_model // num_heads
    scale = dh**-0.5
    q = mx.random.normal((bsz, sq, d_model))
    k = mx.random.normal((bsz, sk, d_model))
    v = mx.random.normal((bsz, sk, d_model))
    qw = mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))
    kw = mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))
    mask = _make_mask(bsz, sk, seed=55 + sq)
    dy = mx.random.normal((bsz, sq, d_model))

    def f_fused(q_, k_, v_, qw_, kw_):
        return mx.sum(fused_qknorm_masked_attn(q_, k_, v_, qw_, kw_, mask, scale, EPS) * dy)

    def f_ref(q_, k_, v_, qw_, kw_):
        return mx.sum(ref_qknorm_masked_attn(q_, k_, v_, qw_, kw_, mask, scale, EPS) * dy)

    gf1 = mx.grad(f_fused, argnums=(0, 1, 2, 3, 4))(q, k, v, qw, kw)
    gf2 = mx.grad(f_fused, argnums=(0, 1, 2, 3, 4))(q, k, v, qw, kw)
    gr = mx.grad(f_ref, argnums=(0, 1, 2, 3, 4))(q, k, v, qw, kw)
    mx.eval(*gf1, *gf2, *gr)

    for name, a1, a2, r in zip(("dq", "dk", "dv", "dqw", "dkw"), gf1, gf2, gr):
        assert float(mx.max(mx.abs(a1 - a2)).item()) == 0.0, f"non-deterministic {name}"
        err, _ = _scaled_err(a1, r)
        assert err <= 1e-4, f"{sq}x{sk} {name}: err={err:.3e}"

    # Inject huge garbage into invalid K/V positions -> output and valid grads must stay unchanged!
    k_junk = mx.where(mask[:, :, None], k, mx.array(999.0))
    v_junk = mx.where(mask[:, :, None], v, mx.array(-999.0))
    o1 = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, scale, EPS)
    o2 = fused_qknorm_masked_attn(q, k_junk, v_junk, qw, kw, mask, scale, EPS)
    gj = mx.grad(f_fused, argnums=(0, 1, 2, 3, 4))(q, k_junk, v_junk, qw, kw)
    mx.eval(o1, o2, *gj)
    assert _scaled_err(o1, o2)[0] == 0.0
    assert _scaled_err(gf1[0], gj[0])[0] == 0.0  # dq identical
    assert _scaled_err(gf1[3], gj[3])[0] == 0.0  # dqw identical
    assert _scaled_err(gf1[4], gj[4])[0] == 0.0  # dkw identical
    # Invalid key gradients must be strictly zero
    inv = ~mask[:, :, None]
    assert float(mx.max(mx.abs(mx.where(inv, gj[1], 0.0))).item()) == 0.0
    assert float(mx.max(mx.abs(mx.where(inv, gj[2], 0.0))).item()) == 0.0


def test_masked_attn_all_false_row_no_nan() -> None:
    mx.random.seed(9)
    bsz, sq, sk, dm, nh = 3, 16, 20, 32, 2
    dh = dm // nh
    q = mx.random.normal((bsz, sq, dm))
    k = mx.random.normal((bsz, sk, dm))
    v = mx.random.normal((bsz, sk, dm))
    qw = mx.ones((dh,))
    kw = mx.ones((dh,))
    mask_np = np.ones((bsz, sk), dtype=bool)
    mask_np[1, :] = False  # row 1 completely masked
    mask = mx.array(mask_np)
    dy = mx.random.normal((bsz, sq, dm))

    out = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, dh**-0.5, EPS)
    grads = mx.grad(lambda q_, k_, v_, qw_, kw_: mx.sum(fused_qknorm_masked_attn(q_, k_, v_, qw_, kw_, mask, dh**-0.5, EPS) * dy), argnums=(0, 1, 2, 3, 4))(
        q, k, v, qw, kw
    )
    mx.eval(out, *grads)
    assert bool(mx.all(mx.isfinite(out)).item())
    assert float(mx.max(mx.abs(out[1])).item()) == 0.0
    for g in grads:
        assert bool(mx.all(mx.isfinite(g)).item())
    assert float(mx.max(mx.abs(grads[0][1])).item()) == 0.0
    assert float(mx.max(mx.abs(grads[1][1])).item()) == 0.0
    assert float(mx.max(mx.abs(grads[2][1])).item()) == 0.0


def test_masked_attn_b1_tiny_constant_space() -> None:
    """Regression test: B=1 tiny masks/tensors can be promoted to MSL `constant` address space."""
    mx.random.seed(123)
    for sq, sk in ((1, 1), (1, 65), (4, 65), (65, 65)):
        dm, nh = 32, 2
        dh = dm // nh
        q = mx.random.normal((1, sq, dm))
        k = mx.random.normal((1, sk, dm))
        v = mx.random.normal((1, sk, dm))
        qw = mx.ones((dh,))
        kw = mx.ones((dh,))
        mask = mx.ones((1, sk), dtype=mx.bool_)
        out = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, dh**-0.5, EPS)
        ref = ref_qknorm_masked_attn(q, k, v, qw, kw, mask, dh**-0.5, EPS)
        mx.eval(out, ref)
        assert _scaled_err(out, ref)[0] <= 2e-5


def test_masked_attn_fallback_logs_once_for_dh12(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    fk.reset_fallback_warnings()
    assert masked_attn_supported(16, 24, 48, 4, mx.float32) is False
    q = mx.random.normal((2, 16, 48))
    k = mx.random.normal((2, 24, 48))
    v = mx.random.normal((2, 24, 48))
    qw = mx.ones((12,))
    kw = mx.ones((12,))
    mask = mx.ones((2, 24), dtype=mx.bool_)
    o1 = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, 12**-0.5, EPS)
    o2 = fused_qknorm_masked_attn(q, k, v, qw, kw, mask, 12**-0.5, EPS)
    mx.eval(o1, o2)
    combined = capsys.readouterr().out + "\n".join(r.message for r in caplog.records)
    assert combined.count("falling back to pure MLX") == 1
    assert "head_dim=12" in combined
