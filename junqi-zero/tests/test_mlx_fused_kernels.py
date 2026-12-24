"""Numerical, gradient, compile, and integration tests for the fused Metal kernels (`mlx_fused_kernels.py`).

Error metric: ``|fused - ref| / max(1, |ref|)`` elementwise, i.e. plain absolute error wherever |ref| <= 1
(all attention outputs), and relative error for larger magnitudes (AdaLN outputs, model logits), because a
single FP16/BF16 rounding of a value ~4 is already 1 ulp = 4e-3 / 3e-2.

Two forward references are checked for every (B, dtype):
  * ``truth``: the pure-MLX reference evaluated in FP32 on the same (dtype-rounded) inputs,
  * ``same``:  the pure-MLX reference evaluated in the input dtype (the exact A/B pure-MLX path).

Slow end-to-end PPO memory test: ``JUNQI_SLOW_TESTS=1 pytest -q tests/test_mlx_fused_kernels.py -k pg_train``.
"""

from __future__ import annotations

import os
import re
from functools import partial

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
import mlx.utils as mlx_utils  # noqa: E402

from junqi_zero import mlx_fused_kernels as fk  # noqa: E402
from junqi_zero.mlx_fused_kernels import (  # noqa: E402
    fused_adaln_rms_norm,
    fused_qknorm_graph_attn,
    ref_adaln_rms_norm,
    ref_qknorm_graph_attn,
)
from junqi_zero.mlx_model import (  # noqa: E402
    MlxGraphTransformerBlock,
    MlxJunqiZeroNet,
    cast_mlx_params,
    set_fused_msl,
)
from junqi_zero.model import GLOBAL_FEATURES, SPATIAL_CHANNELS, ModelConfig, build_junqi_relation_matrix  # noqa: E402

pytestmark = pytest.mark.skipif(not fk._metal_ok(), reason="Metal GPU required for fused MSL kernels")

REL_NP = build_junqi_relation_matrix().numpy().astype(np.int32)
REL = mx.array(REL_NP)
T, D, H, DH, R = 60, 128, 8, 16, 8
SCALE, EPS = 0.25, 1e-6

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}
FWD_TOL = {"float32": (1e-5, 1e-6), "bfloat16": (2e-2, 2e-3), "float16": (5e-3, 5e-4)}
BATCHES = [1, 16, 64, 256, 512, 1024]


def _f32(a: mx.array) -> mx.array:
    return a.astype(mx.float32)


def scaled_err(a: mx.array, ref: mx.array) -> tuple[float, float]:
    a32, r32 = _f32(a), _f32(ref)
    e = mx.abs(a32 - r32) / mx.maximum(mx.abs(r32), 1.0)
    return float(mx.max(e).item()), float(mx.mean(e).item())


def finite(a: mx.array) -> bool:
    return bool(mx.all(mx.isfinite(_f32(a))).item())


def cosine(a: mx.array, b: mx.array) -> float:
    a32, b32 = _f32(a).reshape(-1), _f32(b).reshape(-1)
    return float((mx.sum(a32 * b32) / (mx.sqrt(mx.sum(a32 * a32) * mx.sum(b32 * b32)) + 1e-30)).item())


def attn_inputs(bsz: int, dtype, seed: int = 0, qkv_scale: float = 1.0, w_scale: float = 1.0, rb_scale: float = 0.7):
    key = mx.random.key(seed)
    k1, k2, k3, k4 = mx.random.split(key, 4)
    qkv = (mx.random.normal((bsz, T, 3 * D), key=k1) * qkv_scale).astype(dtype)
    qw = (w_scale * (1.0 + 0.3 * mx.random.normal((DH,), key=k2))).astype(dtype)
    kw = (w_scale * (1.0 + 0.3 * mx.random.normal((DH,), key=k3))).astype(dtype)
    rb = (rb_scale * mx.random.normal((R, H), key=k4)).astype(dtype)
    return qkv, qw, kw, rb


def adaln_inputs(bsz: int, dtype, seed: int = 0, x_scale: float = 1.0):
    k1, k2, k3 = mx.random.split(mx.random.key(seed + 100), 3)
    x = (mx.random.normal((bsz, T, D), key=k1) * x_scale).astype(dtype)
    w = (1.0 + 0.2 * mx.random.normal((D,), key=k2)).astype(dtype)
    ada = (0.7 * mx.random.normal((bsz, 4 * D), key=k3)).astype(dtype)  # (B, 4D) like self.adaln(g)
    return x, w, ada


def check_fwd(out, same, truth, dtype_name: str) -> None:
    max_tol, mean_tol = FWD_TOL[dtype_name]
    assert finite(out)
    mx_e, mean_e = scaled_err(out, truth)
    assert mx_e <= max_tol and mean_e <= mean_tol, f"{dtype_name} vs fp32 truth: max={mx_e:.3e} mean={mean_e:.3e}"
    # Pure-MLX FP16/BF16 accumulates in low precision, so it can drift further from FP32 truth than our
    # FP32-accumulated kernel; verify we match or beat it and stay close to same-dtype MLX.
    same_mx, _ = scaled_err(same, truth)
    vs_same_mx, vs_same_mean = scaled_err(out, same)
    assert vs_same_mx <= max(max_tol, same_mx + max_tol) and vs_same_mean <= mean_tol, (
        f"{dtype_name} vs same: max={vs_same_mx:.3e} (same_vs_truth={same_mx:.3e}) mean={vs_same_mean:.3e}"
    )


# ------------------------------------------------------------------------------------------------
# 1. Forward accuracy across batch sizes and dtypes
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", list(DTYPES))
@pytest.mark.parametrize("bsz", BATCHES)
def test_attn_forward_accuracy(bsz: int, dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    qkv, qw, kw, rb = attn_inputs(bsz, dt, seed=bsz)
    out = fused_qknorm_graph_attn(qkv, qw, kw, rb, REL)
    assert out.shape == (bsz, T, D) and out.dtype == dt
    same = ref_qknorm_graph_attn(qkv, qw, kw, rb, REL)
    truth = ref_qknorm_graph_attn(_f32(qkv), _f32(qw), _f32(kw), _f32(rb), REL)
    check_fwd(out, same, truth, dtype_name)


@pytest.mark.parametrize("dtype_name", list(DTYPES))
@pytest.mark.parametrize("bsz", BATCHES)
def test_adaln_forward_accuracy(bsz: int, dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    x, w, ada = adaln_inputs(bsz, dt, seed=bsz)
    for chunk in (0, 1):  # (g1, b1) and (g2, b2) strided views of the (B, 4D) AdaLN output
        parts = mx.split(ada, 4, axis=-1)
        g, b = parts[2 * chunk], parts[2 * chunk + 1]
        out = fused_adaln_rms_norm(x, w, g, b)
        assert out.shape == x.shape and out.dtype == dt
        same = ref_adaln_rms_norm(x, w, g, b)
        truth = ref_adaln_rms_norm(_f32(x), _f32(w), _f32(g), _f32(b))
        check_fwd(out, same, truth, dtype_name)


@pytest.mark.parametrize("dtype_name", list(DTYPES))
def test_attn_extreme_large_logits(dtype_name: str) -> None:
    """|logits| up to ~1e3 (huge q/k-norm weights + huge relation bias): max-shift softmax must not overflow."""
    dt = DTYPES[dtype_name]
    qkv, qw, kw, rb = attn_inputs(64, dt, seed=7, qkv_scale=50.0, w_scale=8.0, rb_scale=40.0)
    out = fused_qknorm_graph_attn(qkv, qw, kw, rb, REL)
    same = ref_qknorm_graph_attn(qkv, qw, kw, rb, REL)
    truth = ref_qknorm_graph_attn(_f32(qkv), _f32(qw), _f32(kw), _f32(rb), REL)
    assert finite(out) and finite(truth)
    # outputs are convex combinations of v (|v| <= 50*~5) -> compare relative to the v scale
    denom = float(mx.max(mx.abs(_f32(qkv))).item())
    err = float(mx.max(mx.abs(_f32(out) - truth)).item()) / denom
    err_same = float(mx.max(mx.abs(_f32(same) - truth)).item()) / denom
    assert err <= {"float32": 2e-5, "float16": 2e-2, "bfloat16": 1e-2}[dtype_name], err
    if dtype_name != "float32":
        assert err <= err_same + 1e-3, f"fused ({err:.3e}) worse than pure MLX ({err_same:.3e})"
    dO = mx.random.normal(out.shape, key=mx.random.key(3)).astype(dt)
    grads = mx.grad(lambda a, b, c, d: mx.sum(_f32(fused_qknorm_graph_attn(a, b, c, d, REL)) * _f32(dO)), argnums=(0, 1, 2, 3))(
        qkv, qw, kw, rb
    )
    assert all(finite(g) for g in grads)


@pytest.mark.parametrize("dtype_name", list(DTYPES))
def test_zero_inputs_eps_guard(dtype_name: str) -> None:
    dt = DTYPES[dtype_name]
    qkv = mx.zeros((4, T, 3 * D), dtype=dt)
    _, qw, kw, rb = attn_inputs(4, dt, seed=11)
    out = fused_qknorm_graph_attn(qkv, qw, kw, rb, REL)
    assert finite(out) and float(mx.max(mx.abs(_f32(out))).item()) == 0.0
    ga = mx.grad(lambda a, b, c, d: mx.sum(_f32(fused_qknorm_graph_attn(a, b, c, d, REL))), argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)
    gr = mx.grad(lambda a, b, c, d: mx.sum(_f32(ref_qknorm_graph_attn(a, b, c, d, REL))), argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)
    for a, b in zip(ga, gr):
        assert finite(a)
        assert scaled_err(a, b)[0] <= FWD_TOL[dtype_name][0]

    x = mx.zeros((4, T, D), dtype=dt)
    _, w, ada = adaln_inputs(4, dt, seed=12)
    g, b = mx.split(ada, 4, axis=-1)[:2]
    out = fused_adaln_rms_norm(x, w, g, b)
    assert finite(out)
    assert scaled_err(out, ref_adaln_rms_norm(x, w, g, b))[0] <= FWD_TOL[dtype_name][0]
    gx = mx.grad(lambda x, w, a: mx.sum(_f32(fused_adaln_rms_norm(x, w, *mx.split(a, 4, axis=-1)[:2]))), argnums=(0, 1, 2))(x, w, ada)
    assert all(finite(t) for t in gx)


# ------------------------------------------------------------------------------------------------
# 2. Backward (VJP) accuracy
# ------------------------------------------------------------------------------------------------


def _attn_grads(fn, qkv, qw, kw, rb, dO):
    loss = lambda a, b, c, d: mx.sum(_f32(fn(a, b, c, d, REL)) * dO)  # noqa: E731
    return mx.grad(loss, argnums=(0, 1, 2, 3))(qkv, qw, kw, rb)


def _adaln_grads(fn, x, w, ada, dY):
    def loss(x, w, a):
        g1, b1, g2, b2 = mx.split(a, 4, axis=-1)
        return mx.sum(_f32(fn(x, w, g1, b1)) * dY) + 0.5 * mx.sum(_f32(fn(x, w, g2, b2)) * dY)

    return mx.grad(loss, argnums=(0, 1, 2))(x, w, ada)


def _assert_fp32_grad(name: str, a: mx.array, b: mx.array) -> None:
    max_abs = float(mx.max(mx.abs(a - b)).item())
    rel = max_abs / max(1e-12, float(mx.max(mx.abs(b)).item()))
    assert finite(a)
    assert max_abs <= 2e-5 or rel <= 1e-4, f"{name}: max_abs={max_abs:.3e} rel={rel:.3e}"


@pytest.mark.parametrize("bsz", [2, 16, 64, 256])
def test_attn_vjp_fp32(bsz: int) -> None:
    qkv, qw, kw, rb = attn_inputs(bsz, mx.float32, seed=100 + bsz)
    dO = mx.random.normal((bsz, T, D), key=mx.random.key(5))
    gf = _attn_grads(fused_qknorm_graph_attn, qkv, qw, kw, rb, dO)
    gr = _attn_grads(ref_qknorm_graph_attn, qkv, qw, kw, rb, dO)
    for name, a, b in zip(["d_qkv", "d_q_norm_w", "d_k_norm_w", "d_rel_bias_w"], gf, gr):
        assert a.shape == b.shape and a.dtype == b.dtype
        _assert_fp32_grad(name, a, b)


@pytest.mark.parametrize("bsz", [2, 16, 64, 256])
def test_adaln_vjp_fp32(bsz: int) -> None:
    x, w, ada = adaln_inputs(bsz, mx.float32, seed=200 + bsz)
    dY = mx.random.normal((bsz, T, D), key=mx.random.key(6))
    gf = _adaln_grads(fused_adaln_rms_norm, x, w, ada, dY)
    gr = _adaln_grads(ref_adaln_rms_norm, x, w, ada, dY)
    for name, a, b in zip(["d_x", "d_norm_w", "d_g|d_b"], gf, gr):
        assert a.shape == b.shape
        _assert_fp32_grad(name, a, b)


@pytest.mark.parametrize("bsz", [16, 1024])
def test_vjp_bf16_vs_fp32_reference(bsz: int) -> None:
    qkv, qw, kw, rb = attn_inputs(bsz, mx.bfloat16, seed=300 + bsz)
    dO = mx.random.normal((bsz, T, D), key=mx.random.key(7))
    gf = _attn_grads(fused_qknorm_graph_attn, qkv, qw, kw, rb, dO)
    g32 = _attn_grads(ref_qknorm_graph_attn, _f32(qkv), _f32(qw), _f32(kw), _f32(rb), dO)
    for name, a, b in zip(["d_qkv", "d_q_norm_w", "d_k_norm_w", "d_rel_bias_w"], gf, g32):
        assert a.dtype == mx.bfloat16 and finite(a)
        assert cosine(a, b) >= 0.999, f"{name}: cos={cosine(a, b):.6f}"

    x, w, ada = adaln_inputs(bsz, mx.bfloat16, seed=400 + bsz)
    dY = mx.random.normal((bsz, T, D), key=mx.random.key(8))
    gf = _adaln_grads(fused_adaln_rms_norm, x, w, ada, dY)
    g32 = _adaln_grads(ref_adaln_rms_norm, _f32(x), _f32(w), _f32(ada), dY)
    for name, a, b in zip(["d_x", "d_norm_w", "d_g|d_b"], gf, g32):
        assert finite(a)
        assert cosine(a, b) >= 0.999, f"{name}: cos={cosine(a, b):.6f}"


def test_backward_is_deterministic() -> None:
    qkv, qw, kw, rb = attn_inputs(256, mx.float32, seed=9)
    dO = mx.random.normal((256, T, D), key=mx.random.key(9))
    g1 = _attn_grads(fused_qknorm_graph_attn, qkv, qw, kw, rb, dO)
    g2 = _attn_grads(fused_qknorm_graph_attn, qkv, qw, kw, rb, dO)
    for a, b in zip(g1, g2):
        assert bool(mx.array_equal(a, b).item())


# ------------------------------------------------------------------------------------------------
# 3. Finite-difference sanity check against a float64 NumPy implementation
# ------------------------------------------------------------------------------------------------


def _np_rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _np_attn(qkv: np.ndarray, qw: np.ndarray, kw: np.ndarray, rb: np.ndarray) -> np.ndarray:
    bsz = qkv.shape[0]
    q = _np_rms(qkv[..., :D].reshape(bsz, T, H, DH), qw)
    k = _np_rms(qkv[..., D : 2 * D].reshape(bsz, T, H, DH), kw)
    v = qkv[..., 2 * D :].reshape(bsz, T, H, DH)
    s = np.einsum("bihd,bjhd->bhij", q, k) * SCALE + np.transpose(rb[REL_NP], (2, 0, 1))[None]
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bhij,bjhd->bihd", p, v).reshape(bsz, T, D)


def _np_adaln(x: np.ndarray, w: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _np_rms(x, w) * (1.0 + 0.25 * np.tanh(g[:, None, :])) + 0.25 * b[:, None, :]


def _fd_check(f_np, args64: list[np.ndarray], analytic: list[np.ndarray], which: dict[int, int], rng) -> None:
    h = 1e-6
    for arg_i, n_samples in which.items():
        flat = args64[arg_i].reshape(-1)
        idxs = rng.choice(flat.size, size=min(n_samples, flat.size), replace=False)
        for idx in idxs:
            orig = flat[idx]
            flat[idx] = orig + h
            lp = f_np(*args64)
            flat[idx] = orig - h
            lm = f_np(*args64)
            flat[idx] = orig
            fd = (lp - lm) / (2 * h)
            an = float(analytic[arg_i].reshape(-1)[idx])
            assert abs(an - fd) <= 2e-4 + 2e-3 * abs(fd), f"arg{arg_i}[{idx}]: analytic={an:.6e} fd={fd:.6e}"


def test_finite_difference_attn_b2_fp32() -> None:
    qkv, qw, kw, rb = attn_inputs(2, mx.float32, seed=21)
    dO = mx.random.normal((2, T, D), key=mx.random.key(22))
    grads = [np.array(g) for g in _attn_grads(fused_qknorm_graph_attn, qkv, qw, kw, rb, dO)]
    args64 = [np.array(a).astype(np.float64) for a in (qkv, qw, kw, rb)]
    dO64 = np.array(dO).astype(np.float64)
    f_np = lambda a, b, c, d: float(np.sum(_np_attn(a, b, c, d) * dO64))  # noqa: E731
    _fd_check(f_np, args64, grads, {0: 48, 1: 16, 2: 16, 3: 64}, np.random.default_rng(0))


def test_finite_difference_adaln_b2_fp32() -> None:
    x, w, ada = adaln_inputs(2, mx.float32, seed=23)
    g, b = mx.split(ada, 4, axis=-1)[:2]
    g, b = mx.array(np.array(g)), mx.array(np.array(b))
    dY = mx.random.normal((2, T, D), key=mx.random.key(24))
    grads = [
        np.array(t)
        for t in mx.grad(lambda x, w, g, b: mx.sum(fused_adaln_rms_norm(x, w, g, b) * dY), argnums=(0, 1, 2, 3))(x, w, g, b)
    ]
    args64 = [np.array(a).astype(np.float64) for a in (x, w, g, b)]
    dY64 = np.array(dY).astype(np.float64)
    f_np = lambda a, b_, c, d: float(np.sum(_np_adaln(a, b_, c, d) * dY64))  # noqa: E731
    _fd_check(f_np, args64, grads, {0: 32, 1: 16, 2: 16, 3: 16}, np.random.default_rng(1))


# ------------------------------------------------------------------------------------------------
# 4. Model integration: weights untouched, v3 / v4 outputs & grads, compile, training parity
# ------------------------------------------------------------------------------------------------


def _randomize_zero_init(model: nn.Module, seed: int) -> None:
    """AdaLN / rel-bias / loop embeddings are zero-initialised; randomise them so the test exercises them."""
    key = mx.random.key(seed)
    flat = []
    for i, (k, v) in enumerate(mlx_utils.tree_flatten(model.parameters())):
        if any(s in k for s in ("adaln", "rel_bias", "loop_step_emb", "rel_policy_bias")):
            v = 0.1 * mx.random.normal(v.shape, key=mx.random.split(key, i + 2)[-1])
        flat.append((k, v))
    model.update(mlx_utils.tree_unflatten(flat))
    mx.eval(model.parameters())


def _model_inputs(bsz: int, seed: int = 0):
    k1, k2 = mx.random.split(mx.random.key(seed))
    sp = (mx.random.uniform(shape=(bsz, SPATIAL_CHANNELS, 60), key=k1) > 0.7).astype(mx.float32)
    gl = mx.random.normal((bsz, GLOBAL_FEATURES), key=k2)
    return sp, gl


V3 = ModelConfig(arch="transformer", channels=128, num_blocks=8, num_heads=8)
V4 = ModelConfig(arch="looped_transformer", channels=128, num_heads=8, enable_mutual_draw=True)


def test_parameter_tree_unchanged_by_switch() -> None:
    for cfg in (V3, V4):
        m_off = MlxJunqiZeroNet(cfg, use_fused_msl=False)
        m_on = MlxJunqiZeroNet(cfg, use_fused_msl=True)
        a = [(k, v.shape, v.dtype) for k, v in mlx_utils.tree_flatten(m_off.parameters())]
        b = [(k, v.shape, v.dtype) for k, v in mlx_utils.tree_flatten(m_on.parameters())]
        assert a == b
        assert not any("fused" in k for k, _, _ in b)


@pytest.mark.parametrize("cfg_name,loops", [("v3", None), ("v4", 1), ("v4", 3), ("v4", 6)])
def test_model_fused_vs_pure_fwd_and_grads(cfg_name: str, loops: int | None) -> None:
    cfg = V3 if cfg_name == "v3" else V4
    model = MlxJunqiZeroNet(cfg)
    _randomize_zero_init(model, seed=31)
    sp, gl = _model_inputs(64, seed=32)

    def run(flag: bool, dtype):
        set_fused_msl(model, flag)
        params = model.parameters()
        if dtype != mx.float32:
            model.update(cast_mlx_params(params, dtype))
        logits, value = model(sp.astype(dtype), gl.astype(dtype), num_loops=loops)
        mx.eval(logits, value)
        model.update(params)
        return logits, value

    for dtype, tol in ((mx.float32, 1e-4), (mx.float16, 2e-2), (mx.bfloat16, 1.5e-1)):
        l0, v0 = run(False, dtype)
        l1, v1 = run(True, dtype)
        assert finite(l1) and finite(v1)
        lerr, verr = scaled_err(l1, l0)[0], scaled_err(v1, v0)[0]
        assert lerr <= tol and verr <= tol, f"{cfg_name} K={loops} {dtype}: logits={lerr:.3e} value={verr:.3e}"

    # FP32 gradient parity through the full network
    target = mx.random.randint(0, l0.shape[-1], (64,), key=mx.random.key(33))

    def loss_fn(m, sp, gl):
        logits, value = m(sp, gl, num_loops=loops)
        ce = mx.mean(mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[:, None], axis=-1)[:, 0])
        return ce + mx.mean(value**2)

    grads = {}
    for flag in (False, True):
        set_fused_msl(model, flag)
        _, g = nn.value_and_grad(model, loss_fn)(model, sp, gl)
        grads[flag] = dict(mlx_utils.tree_flatten(g))
    for k, g_ref in grads[False].items():
        g_fu = grads[True][k]
        max_abs = float(mx.max(mx.abs(g_fu - g_ref)).item())
        scale = max(1e-6, float(mx.max(mx.abs(g_ref)).item()))
        assert max_abs <= 2e-5 or max_abs / scale <= 1e-3, f"{k}: max_abs={max_abs:.3e} scale={scale:.3e}"


def test_inference_runner_compiled_fused_matches_pure(monkeypatch) -> None:
    from junqi_zero.mlx_train import MlxInferenceRunner

    model = MlxJunqiZeroNet(V3)
    _randomize_zero_init(model, seed=41)
    sp, gl = _model_inputs(100, seed=42)
    outs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("JUNQI_MSL_FUSED", flag)
        runner = MlxInferenceRunner(V3, use_fp16=True)  # compiled FP16 rollout path (bucket-padded to 128)
        runner.sync_from(model)
        outs[flag] = runner._forward(sp, gl)
        mx.eval(outs[flag])
    for a, b in zip(outs["1"], outs["0"]):
        assert finite(a)
        assert scaled_err(a, b)[0] <= 2e-2


def _train_10_steps(fused: bool, bf16: bool) -> tuple[list[float], dict[str, mx.array]]:
    from junqi_zero.mlx_train import MlxHybridMuonAdamW

    mx.random.seed(51)
    model = MlxJunqiZeroNet(V3)
    _randomize_zero_init(model, seed=52)
    set_fused_msl(model, fused)
    optimizer = MlxHybridMuonAdamW(model, kind="muon", weight_decay=1e-4)
    sp, gl = _model_inputs(256, seed=53)
    target = mx.random.randint(0, 3600, (256,), key=mx.random.key(54))
    z = mx.tanh(mx.random.normal((256,), key=mx.random.key(55)))

    def loss_from(logits, value):
        logits = _f32(logits)
        ce = mx.mean(mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[:, None], axis=-1)[:, 0])
        return ce + mx.mean((_f32(value) - z) ** 2)

    state = [model.state, optimizer.state]
    if bf16:
        def loss_bf16(fp32_params, sp, gl):
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            return loss_from(*model(sp.astype(mx.bfloat16), gl.astype(mx.bfloat16)))

        vg = mx.value_and_grad(loss_bf16, argnums=0)

        @partial(mx.compile, inputs=state, outputs=state)
        def step(sp, gl, lr):
            p32 = model.trainable_parameters()
            loss, grads = vg(p32, sp, gl)
            model.update(p32)
            optimizer.apply_gradients(grads, model, lr)
            return loss
    else:
        vg = nn.value_and_grad(model, lambda m, sp, gl: loss_from(*m(sp, gl)))

        @partial(mx.compile, inputs=state, outputs=state)
        def step(sp, gl, lr):
            loss, grads = vg(model, sp, gl)
            optimizer.apply_gradients(grads, model, lr)
            return loss

    lr = mx.array(1e-3, dtype=mx.float32)
    losses = []
    for _ in range(10):
        loss = step(sp, gl, lr)
        mx.eval(loss, model.state, optimizer.state)
        losses.append(float(loss.item()))
    return losses, dict(mlx_utils.tree_flatten(model.trainable_parameters()))


@pytest.mark.parametrize("bf16", [False, True])
def test_training_10_steps_muon_parity(bf16: bool) -> None:
    l_ref, p_ref = _train_10_steps(False, bf16)
    l_fu, p_fu = _train_10_steps(True, bf16)
    assert all(np.isfinite(l_fu))
    assert l_fu[-1] < l_fu[0] and l_ref[-1] < l_ref[0]
    loss_tol = 2e-2 if bf16 else 1e-4
    for a, b in zip(l_fu, l_ref):
        assert abs(a - b) <= loss_tol * max(1.0, abs(b)), (l_fu, l_ref)
    if not bf16:
        # 10 steps of 8-layer Muon (5 Newton-Schulz iterations/step at lr=1e-3) amplifies 1e-6 FP32 grad noise.
        worst = max(float(mx.max(mx.abs(p_fu[k] - p_ref[k])).item()) for k in p_ref)
        assert worst <= 1e-3, worst


# ------------------------------------------------------------------------------------------------
# 5. Slow: 5 PPO iterations at BS=1024 (memory stays flat)
# ------------------------------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("JUNQI_SLOW_TESTS") != "1", reason="set JUNQI_SLOW_TESTS=1")
def test_pg_train_loop_bs1024_memory_flat(tmp_path, capsys, monkeypatch) -> None:
    from junqi_zero.mlx_pg import PGConfig, pg_train_loop

    monkeypatch.setenv("JUNQI_MSL_FUSED", "1")
    cfg = PGConfig(
        init_random=True,
        run_dir=str(tmp_path / "pg"),
        iterations=5,
        parallel_games=1024,
        batch_size=1024,
        max_steps_per_iter=48,
        kl_coef=0.0,
        snapshot_every=1000,
        save_every=1000,
        eval_every=0,
        continuous=True,
        seed=7,
    )
    pg_train_loop(cfg)
    out = capsys.readouterr().out
    with capsys.disabled():
        print("\n" + out)
    mems = [float(m) for m in re.findall(r"mem=(\d+)MB", out)]
    assert len(mems) == 5
    assert max(mems) < 2500.0, mems
    assert mems[-1] <= mems[1] * 1.15 + 64.0, mems
