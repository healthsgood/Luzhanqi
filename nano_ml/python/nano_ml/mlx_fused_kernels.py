"""Fused Metal (MSL) kernels (v2) for the Junqi-Zero MLX Graph-Transformer block.

Two fused ops (each with a hand-written Metal backward, wired through ``@mx.custom_function``):

1. ``fused_qknorm_graph_attn(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx)``
   Consumes the raw ``qkv`` projection ``(B, T, 3D)`` directly and emits the head-merged attention
   output ``(B, T, D)``.  Replaces split -> QK RMSNorm -> transpose x3 -> QK^T -> +graph-bias ->
   softmax -> PV -> transpose/reshape (~10 MLX kernels + a materialised ``(B, H, T, T)`` score tensor)
   with ONE kernel.
   - Forward: single-pass online softmax (``BJ=4`` unrolled inner loop, ``fast::exp2`` with
     ``SCALE * LOG2E``), ``Q`` stays strictly in registers, only ``K`` and ``V`` reside in threadgroup
     SRAM (``half4`` for FP16 -> 3.87 KB/TG, ``float4`` for BF16/FP32 -> 7.71 KB/TG).  Also emits
     base-2 log-sum-exp ``lse (B*H, T)`` so backward skips recomputing softmax stats.
   - Backward: 2-loop fused kernel using saved ``lse`` and ``D_i = dot(O_i, dO_i)`` from the forward
     output ``O`` (down from 4 loops in v1).  ``w_q / w_k`` sit in threadgroup SRAM (192 B), ``d_wq``
     and register-accumulated ``d_rel_bias`` are reduced via ``simd_sum`` at the end of Phase A to
     free registers before Phase B.  SRAM holds ``Q, K, V, dO`` in ``half4`` (FP16, ~9.0 KB),
     ``bfloat4`` (BF16, ~9.0 KB), or ``float4`` (FP32, ~17.0 KB).

2. ``fused_adaln_rms_norm(x, norm_w, g, b)``
   ``rms_norm(x, w) * (1 + 0.25 * tanh(g)) + 0.25 * b`` in one pass.  One threadgroup owns one batch
   item ``b`` (``TPG=128``, 4 simdgroups) so ``w * (1 + 0.25 * tanh(g))`` and ``0.25 * b`` are
   computed ONCE per ``(b, d)`` instead of ``T=60`` times.

All accumulation (norm statistics, dot products, softmax, gradient reductions) is FP32; outputs are
cast back to the input dtype (FP32 / FP16 / BF16).  Parameter-gradient reductions (``d_norm_w``,
``d_q_norm_w``, ``d_k_norm_w``, ``d_rel_bias_w``) are written as deterministic per-threadgroup FP32
partial sums and reduced afterwards with one small ``mx.sum`` -- no atomics anywhere, so results
are bitwise deterministic run-to-run.

The pure-MLX reference math lives in ``ref_qknorm_graph_attn`` / ``ref_adaln_rms_norm`` (exactly the
expressions used by ``MlxGraphTransformerBlock``) for A/B and regression testing.

Switch: ``JUNQI_MSL_FUSED=1`` forces the fused path, ``JUNQI_MSL_FUSED=0`` forces pure MLX; when
unset the module default ``FUSED_MSL_DEFAULT`` is used.  The choice is made at trace time, so
already-compiled ``mx.compile`` graphs keep the path they were traced with.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import mlx.core as mx

__all__ = [
    "FUSED_MSL_DEFAULT",
    "fused_msl_enabled",
    "attn_supported",
    "adaln_supported",
    "fused_qknorm_graph_attn",
    "fused_adaln_rms_norm",
    "ref_qknorm_graph_attn",
    "ref_adaln_rms_norm",
    "reset_fallback_warnings",
]

# Default when JUNQI_MSL_FUSED is unset (promoted after passing all numerical tests & +69–71% E2E speedup).
FUSED_MSL_DEFAULT = True

_ADALN_SCALE = 0.25  # hard-coded in the block: (1 + 0.25 * tanh(g)) and 0.25 * b
_LOG = logging.getLogger("nano_ml.mlx_fused_kernels")
_WARNED_FALLBACKS: set[tuple[Any, ...]] = set()


def _warn_fallback(op: str, reason: str, key: tuple[Any, ...]) -> None:
    """Log a fused->pure-MLX fallback once per unique ``(op, key)`` so training loops don't spam."""
    full_key = (op, key)
    if full_key in _WARNED_FALLBACKS:
        return
    _WARNED_FALLBACKS.add(full_key)
    msg = f"[nano_ml] {op} falling back to pure MLX: {reason}"
    if _LOG.handlers or logging.getLogger().handlers:
        _LOG.warning(msg)
    else:
        print(msg, flush=True)


def reset_fallback_warnings() -> None:
    """Clear deduplicated fallback warning state (mainly for unit tests)."""
    _WARNED_FALLBACKS.clear()


def fused_msl_enabled(override: bool | None = None) -> bool:
    """Resolve the fused-kernel switch: explicit override > NANO_ML_FUSED > JUNQI_MSL_FUSED > FUSED_MSL_DEFAULT."""
    if override is not None:
        return bool(override)
    for var in ("NANO_ML_FUSED", "JUNQI_MSL_FUSED"):
        env = os.environ.get(var)
        if env is not None and env.strip() != "":
            return env.strip().lower() not in ("0", "false", "off", "no")
    return FUSED_MSL_DEFAULT


def _metal_ok() -> bool:
    try:
        return bool(mx.metal.is_available()) and mx.default_device() == mx.gpu
    except Exception:  # pragma: no cover - non-Apple platforms
        return False


def _flt(v: float) -> str:
    return f"{float(v)!r}f"  # e.g. "0.25f", "1e-06f", "1.0f" (valid MSL float literals)


def _tpg_for_seq(seq: int) -> int:
    return max(32, ((seq + 31) // 32) * 32)


def attn_supported(seq: int, d_model: int, num_heads: int) -> bool:
    if num_heads <= 0 or d_model % num_heads != 0:
        return False
    dh = d_model // num_heads
    return dh in (4, 8, 16, 32) and 1 <= seq <= 1024 and _metal_ok()


def adaln_supported(d_model: int) -> bool:
    return d_model % 32 == 0 and 32 <= d_model <= 2048 and _metal_ok()


# ----------------------------------------------------------------------------------------------------
# Pure-MLX references (exactly the block math)
# ----------------------------------------------------------------------------------------------------


def ref_adaln_rms_norm(x: mx.array, norm_w: mx.array, g: mx.array, b: mx.array, eps: float = 1e-6) -> mx.array:
    if g.ndim == x.ndim - 1:
        g = g[:, None, :]
        b = b[:, None, :]
    return mx.fast.rms_norm(x, norm_w, eps) * (1.0 + _ADALN_SCALE * mx.tanh(g)) + _ADALN_SCALE * b


def ref_qknorm_graph_attn(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    rel_bias_w: mx.array,
    rel_idx: mx.array,
    scale: float = 0.25,
    eps: float = 1e-6,
) -> mx.array:
    bsz, n, three_d = qkv.shape
    d = three_d // 3
    nh = rel_bias_w.shape[1]
    dh = d // nh
    q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
    q = mx.transpose(mx.fast.rms_norm(q_raw.reshape(bsz, n, nh, dh), q_norm_w, eps), (0, 2, 1, 3))
    k = mx.transpose(mx.fast.rms_norm(k_raw.reshape(bsz, n, nh, dh), k_norm_w, eps), (0, 2, 1, 3))
    v = mx.transpose(v_raw.reshape(bsz, n, nh, dh), (0, 2, 1, 3))
    bias = mx.transpose(rel_bias_w[rel_idx], (2, 0, 1))[None, :, :, :].astype(q.dtype)
    attn = mx.matmul(q, mx.swapaxes(k, -2, -1)) * scale + bias
    attn = mx.softmax(attn, axis=-1)
    out = mx.matmul(attn, v)
    return mx.transpose(out, (0, 2, 1, 3)).reshape(bsz, n, d)


# ----------------------------------------------------------------------------------------------------
# Metal sources (v2)
# ----------------------------------------------------------------------------------------------------
# Forward: single-pass online softmax (BJ=4 unrolled, fast::exp2 in base-2 log space).
# Template params: T, TW, TB, TR, SEQ, DM, NH, DH, NREL, TPG.
# SRAM dtype `sram_ty` is baked in per specialization:
#   - "half"   for FP16 input -> 3.87 KB/TG (Ks+Vs half4 + rbs)
#   - "float"  for BF16/FP32  -> 7.71 KB/TG (Ks+Vs float4 + rbs)


def _make_attn_fwd_src(sram_ty: str) -> str:
    t4 = {"float": "float4", "half": "half4", "bfloat": "bfloat4"}[sram_ty]
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float S2 = SCALE * LOG2E;
    constexpr int QS  = 3 * DM;
    constexpr int DH4 = DH / 4;
    constexpr int RPI = TPG / DH;
    constexpr int NIT = (SEQ + RPI - 1) / RPI;

    const uint tid = thread_position_in_threadgroup.x;
    const uint bh  = threadgroup_position_in_grid.x;
    const uint bb  = bh / NH;
    const uint hh  = bh % NH;
    const uint dd  = tid % DH;
    const uint r0  = tid / DH;
    const device T* base = qkv + (size_t)bb * SEQ * QS + hh * DH;

    threadgroup {t4} Ks[SEQ * DH4];
    threadgroup {t4} Vs[SEQ * DH4];
    threadgroup float rbs[NREL];
    threadgroup {sram_ty}* Kf = (threadgroup {sram_ty}*)Ks;
    threadgroup {sram_ty}* Vf = (threadgroup {sram_ty}*)Vs;

    // Cooperative coalesced load of K (RMS-normed & premultiplied by kw) and V into SRAM.
    const float kw_d = static_cast<float>(kw[dd]);
    for (int it = 0; it < NIT; ++it) {{
        const int r = int(r0) + it * RPI;
        const bool ok = r < SEQ;
        const device T* row = base + (size_t)(ok ? r : 0) * QS;
        float kv = ok ? static_cast<float>(row[DM + dd]) : 0.0f;
        float vv = ok ? static_cast<float>(row[2 * DM + dd]) : 0.0f;
        float sk = kv * kv;
        for (ushort off = DH / 2; off > 0; off >>= 1) {{
            sk += simd_shuffle_xor(sk, off);
        }}
        if (ok) {{
            Kf[r * DH + dd] = static_cast<{sram_ty}>(kv * metal::precise::rsqrt(sk * (1.0f / DH) + EPS) * kw_d);
            Vf[r * DH + dd] = static_cast<{sram_ty}>(vv);
        }}
    }}
    if (tid < NREL) rbs[tid] = static_cast<float>(rb[tid * NH + hh]) * LOG2E;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < SEQ) {{
        const uint i = tid;
        // Load Q directly into registers (never stored in SRAM).
        float4 q[DH4];
        const device T* qr = base + (size_t)i * QS;
        float sq = 0.0f;
        for (int k = 0; k < DH4; ++k) {{
            float4 v = float4(static_cast<float>(qr[4*k+0]), static_cast<float>(qr[4*k+1]),
                              static_cast<float>(qr[4*k+2]), static_cast<float>(qr[4*k+3]));
            q[k] = v;
            sq += dot(v, v);
        }}
        const float rq = metal::precise::rsqrt(sq * (1.0f / DH) + EPS) * S2;
        for (int k = 0; k < DH4; ++k) {{
            float4 w4 = float4(static_cast<float>(qw[4*k+0]), static_cast<float>(qw[4*k+1]),
                               static_cast<float>(qw[4*k+2]), static_cast<float>(qw[4*k+3]));
            q[k] = q[k] * w4 * rq;
        }}

        const device TR* rr = rel + i * SEQ;
        float m = -INFINITY;
        float l = 0.0f;
        float4 acc[DH4];
        for (int k = 0; k < DH4; ++k) acc[k] = float4(0.0f);

        int j = 0;
        for (; j + 3 < SEQ; j += 4) {{
            float s0 = rbs[min(uint(rr[j+0]), uint(NREL - 1))];
            float s1 = rbs[min(uint(rr[j+1]), uint(NREL - 1))];
            float s2 = rbs[min(uint(rr[j+2]), uint(NREL - 1))];
            float s3 = rbs[min(uint(rr[j+3]), uint(NREL - 1))];
            for (int k = 0; k < DH4; ++k) {{
                const float4 qk = q[k];
                s0 += dot(qk, float4(Ks[(j+0) * DH4 + k]));
                s1 += dot(qk, float4(Ks[(j+1) * DH4 + k]));
                s2 += dot(qk, float4(Ks[(j+2) * DH4 + k]));
                s3 += dot(qk, float4(Ks[(j+3) * DH4 + k]));
            }}
            const float mn = max(m, max(max(s0, s1), max(s2, s3)));
            const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
            const float p0 = metal::fast::exp2(s0 - mn);
            const float p1 = metal::fast::exp2(s1 - mn);
            const float p2 = metal::fast::exp2(s2 - mn);
            const float p3 = metal::fast::exp2(s3 - mn);
            l = l * alpha + (p0 + p1 + p2 + p3);
            for (int k = 0; k < DH4; ++k) {{
                acc[k] = acc[k] * alpha
                       + p0 * float4(Vs[(j+0) * DH4 + k])
                       + p1 * float4(Vs[(j+1) * DH4 + k])
                       + p2 * float4(Vs[(j+2) * DH4 + k])
                       + p3 * float4(Vs[(j+3) * DH4 + k]);
            }}
            m = mn;
        }}
        for (; j < SEQ; ++j) {{
            float s0 = rbs[min(uint(rr[j]), uint(NREL - 1))];
            for (int k = 0; k < DH4; ++k) s0 += dot(q[k], float4(Ks[j * DH4 + k]));
            const float mn = max(m, s0);
            const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
            const float p0 = metal::fast::exp2(s0 - mn);
            l = l * alpha + p0;
            for (int k = 0; k < DH4; ++k) acc[k] = acc[k] * alpha + p0 * float4(Vs[j * DH4 + k]);
            m = mn;
        }}

        const float inv = 1.0f / l;
        device T* o = out + (size_t)bb * SEQ * DM + i * DM + hh * DH;
        for (int k = 0; k < DH4; ++k) {{
            const float4 a = acc[k] * inv;
            o[4*k+0] = static_cast<T>(a.x);
            o[4*k+1] = static_cast<T>(a.y);
            o[4*k+2] = static_cast<T>(a.z);
            o[4*k+3] = static_cast<T>(a.w);
        }}
        lse[bh * SEQ + i] = m + metal::fast::log2(l);
    }}
    """


def _make_attn_bwd_src(sram_ty: str, bj: int, sk: int) -> str:
    """2-loop backward using saved base-2 `lse` and `D_i = dot(O_i, dO_i)`.

    Exact unrolled `bj` main loop (`SEQ % (bj * sk) == 0` guaranteed by `_pick_bwd_cfg`).
    """
    t4 = {"float": "float4", "half": "half4", "bfloat": "bfloat4"}[sram_ty]
    step = bj * sk

    a_r = "\n".join(f"uint r_{u} = min(uint(rr[j+{u}]), uint(NREL - 1));" for u in range(bj))
    a_s = "\n".join(f"float s{u} = rbs[r_{u}]; float dp{u} = 0.0f;" for u in range(bj))
    a_dot = "\n".join(
        f"s{u} += dot(qk, float4(Ks[(j+{u})*DH4+k])); dp{u} += dot(gok, float4(Vs[(j+{u})*DH4+k]));"
        for u in range(bj)
    )
    a_ds = "\n".join(f"float ds{u} = metal::fast::exp2(s{u} - L2) * (dp{u} - Di);" for u in range(bj))
    a_dk = "\n".join(f"{'+ ' if u else ''}ds{u} * float4(Ks[(j+{u})*DH4+k])" for u in range(bj))
    a_db = "\n".join(f"db[r_{u}] += ds{u};" for u in range(bj))

    b_s = "\n".join(
        f"float s{u} = rbs[min(uint(rel[(ii+{u})*SEQ+j]), uint(NREL - 1))]; float dp{u} = 0.0f;"
        for u in range(bj)
    )
    b_dot = "\n".join(
        f"s{u} += dot(kk_k, float4(Qs[(ii+{u})*DH4+k])); dp{u} += dot(vj_k, float4(Gs[(ii+{u})*DH4+k]));"
        for u in range(bj)
    )
    b_p = "\n".join(
        f"float p{u} = metal::fast::exp2(s{u} - lse_s[ii+{u}]); float ds{u} = p{u} * (dp{u} - Dd[ii+{u}]);"
        for u in range(bj)
    )
    b_dk = "\n".join(f"{'+ ' if u else ''}ds{u} * float4(Qs[(ii+{u})*DH4+k])" for u in range(bj))
    b_dv = "\n".join(f"{'+ ' if u else ''}p{u} * float4(Gs[(ii+{u})*DH4+k])" for u in range(bj))

    sk_merge_dqa = (
        ""
        if sk == 1
        else f"""
        for (ushort off = {sk // 2}; off > 0; off >>= 1) {{
            for (int k = 0; k < DH4; ++k) {{
                dqa[k].x += simd_shuffle_xor(dqa[k].x, off);
                dqa[k].y += simd_shuffle_xor(dqa[k].y, off);
                dqa[k].z += simd_shuffle_xor(dqa[k].z, off);
                dqa[k].w += simd_shuffle_xor(dqa[k].w, off);
            }}
        }}"""
    )
    sk_merge_b = (
        ""
        if sk == 1
        else f"""
        for (ushort off = {sk // 2}; off > 0; off >>= 1) {{
            for (int k = 0; k < DH4; ++k) {{
                dka[k].x += simd_shuffle_xor(dka[k].x, off);
                dka[k].y += simd_shuffle_xor(dka[k].y, off);
                dka[k].z += simd_shuffle_xor(dka[k].z, off);
                dka[k].w += simd_shuffle_xor(dka[k].w, off);
                dva[k].x += simd_shuffle_xor(dva[k].x, off);
                dva[k].y += simd_shuffle_xor(dva[k].y, off);
                dva[k].z += simd_shuffle_xor(dva[k].z, off);
                dva[k].w += simd_shuffle_xor(dva[k].w, off);
            }}
        }}"""
    )

    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float S2 = SCALE * LOG2E;
    constexpr int QS  = 3 * DM;
    constexpr int DH4 = DH / 4;
    constexpr int NSG = TPG / 32;
    constexpr int RPI = TPG / DH;
    constexpr int NIT = (SEQ + RPI - 1) / RPI;

    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = tid / 32;
    const uint lane = tid % 32;
    const uint bh   = threadgroup_position_in_grid.x;
    const uint bb   = bh / NH;
    const uint hh   = bh % NH;
    const uint dd   = tid % DH;
    const uint r0   = tid / DH;
    const device T* base  = qkv  + (size_t)bb * SEQ * QS + hh * DH;
    const device T* gbase = dout + (size_t)bb * SEQ * DM + hh * DH;
    const device T* obase = out  + (size_t)bb * SEQ * DM + hh * DH;

    threadgroup {t4} Qs[SEQ * DH4];
    threadgroup {t4} Ks[SEQ * DH4];
    threadgroup {t4} Vs[SEQ * DH4];
    threadgroup {t4} Gs[SEQ * DH4];
    threadgroup float4 wqs[DH4];
    threadgroup float4 wks[DH4];
    threadgroup float4 wkqs[DH4];
    threadgroup float rq[SEQ];
    threadgroup float rk[SEQ];
    threadgroup float lse_s[SEQ];
    threadgroup float Dd[SEQ];
    threadgroup float rbs[NREL];
    threadgroup float red[NSG * DH];
    threadgroup float red_rb[NSG * NREL];
    threadgroup {sram_ty}* Qf = (threadgroup {sram_ty}*)Qs;
    threadgroup {sram_ty}* Kf = (threadgroup {sram_ty}*)Ks;
    threadgroup {sram_ty}* Vf = (threadgroup {sram_ty}*)Vs;
    threadgroup {sram_ty}* Gf = (threadgroup {sram_ty}*)Gs;

    for (int it = 0; it < NIT; ++it) {{
        const int r = int(r0) + it * RPI;
        const bool ok = r < SEQ;
        const device T* row = base + (size_t)(ok ? r : 0) * QS;
        float qv = ok ? static_cast<float>(row[dd]) : 0.0f;
        float kv = ok ? static_cast<float>(row[DM + dd]) : 0.0f;
        float vv = ok ? static_cast<float>(row[2 * DM + dd]) : 0.0f;
        float gv = ok ? static_cast<float>(gbase[(size_t)r * DM + dd]) : 0.0f;
        float ov = ok ? static_cast<float>(obase[(size_t)r * DM + dd]) : 0.0f;
        float sq = qv * qv;
        float sk = kv * kv;
        float sd = gv * ov;
        for (ushort off = DH / 2; off > 0; off >>= 1) {{
            sq += simd_shuffle_xor(sq, off);
            sk += simd_shuffle_xor(sk, off);
            sd += simd_shuffle_xor(sd, off);
        }}
        if (ok) {{
            const float a = metal::precise::rsqrt(sq * (1.0f / DH) + EPS);
            const float c = metal::precise::rsqrt(sk * (1.0f / DH) + EPS);
            Qf[r * DH + dd] = static_cast<{sram_ty}>(qv * a);
            Kf[r * DH + dd] = static_cast<{sram_ty}>(kv * c);
            Vf[r * DH + dd] = static_cast<{sram_ty}>(vv);
            Gf[r * DH + dd] = static_cast<{sram_ty}>(gv);
            if (dd == 0) {{
                rq[r] = a;
                rk[r] = c;
                Dd[r] = sd;
                lse_s[r] = lse[bh * SEQ + r];
            }}
        }}
    }}
    if (tid < NREL) rbs[tid] = static_cast<float>(rb[tid * NH + hh]) * LOG2E;
    if (tid < DH4) {{
        float4 a = float4(static_cast<float>(qw[4*tid+0]), static_cast<float>(qw[4*tid+1]),
                          static_cast<float>(qw[4*tid+2]), static_cast<float>(qw[4*tid+3]));
        float4 b = float4(static_cast<float>(kw[4*tid+0]), static_cast<float>(kw[4*tid+1]),
                          static_cast<float>(kw[4*tid+2]), static_cast<float>(kw[4*tid+3]));
        wqs[tid] = a;
        wks[tid] = b;
        wkqs[tid] = a * b * S2;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_id = tid / {sk};
    const uint s_id   = tid % {sk};

    // ==================== PHASE A: dQ, d_qw, d_rel_bias (1 pass) ====================
    {{
        float4 dwq[DH4];
        for (int k = 0; k < DH4; ++k) dwq[k] = float4(0.0f);
        float db[NREL];
        for (int r = 0; r < NREL; ++r) db[r] = 0.0f;

        if (row_id < SEQ) {{
            const uint i = row_id;
            float4 q[DH4], go[DH4], dqa[DH4];
            for (int k = 0; k < DH4; ++k) {{
                q[k]   = float4(Qs[i * DH4 + k]) * wkqs[k];
                go[k]  = float4(Gs[i * DH4 + k]);
                dqa[k] = float4(0.0f);
            }}
            const float L2 = lse_s[i];
            const float Di = Dd[i];
            const device TR* rr = rel + i * SEQ;
            for (int j = int(s_id) * {bj}; j + {bj - 1} < SEQ; j += {step}) {{
                {a_r}
                {a_s}
                for (int k = 0; k < DH4; ++k) {{
                    const float4 qk = q[k];
                    const float4 gok = go[k];
                    {a_dot}
                }}
                {a_ds}
                for (int k = 0; k < DH4; ++k) dqa[k] += {a_dk};
                {a_db}
            }}
            {sk_merge_dqa}
            if (s_id == 0) {{
                float c = 0.0f;
                float4 gq[DH4];
                for (int k = 0; k < DH4; ++k) {{
                    const float4 dqw = dqa[k] * wks[k] * SCALE;
                    const float4 qn = float4(Qs[i * DH4 + k]);
                    dwq[k] = dqw * qn;
                    gq[k] = dqw * wqs[k];
                    c += dot(gq[k], qn);
                }}
                c *= (1.0f / DH);
                const float a = rq[i];
                device T* dst = dqkv + (size_t)bb * SEQ * QS + i * QS + hh * DH;
                for (int k = 0; k < DH4; ++k) {{
                    const float4 v = a * (gq[k] - float4(Qs[i * DH4 + k]) * c);
                    dst[4*k+0] = static_cast<T>(v.x);
                    dst[4*k+1] = static_cast<T>(v.y);
                    dst[4*k+2] = static_cast<T>(v.z);
                    dst[4*k+3] = static_cast<T>(v.w);
                }}
            }}
        }}
        // Reduce dwq and db now to free 24 registers/thread before Phase B.
        for (int k = 0; k < DH4; ++k) {{
            for (int c4 = 0; c4 < 4; ++c4) {{
                const float a = simd_sum(dwq[k][c4]);
                if (lane == 0) red[sg * DH + 4 * k + c4] = a;
            }}
        }}
        for (int r = 0; r < NREL; ++r) {{
            const float s = simd_sum(db[r]);
            if (lane == 0) red_rb[sg * NREL + r] = s;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DH) {{
            float a = 0.0f;
            for (int s2 = 0; s2 < NSG; ++s2) a += red[s2 * DH + tid];
            dqw_part[bh * DH + tid] = a;
        }}
        if (tid < NREL) {{
            float a = 0.0f;
            for (int s2 = 0; s2 < NSG; ++s2) a += red_rb[s2 * NREL + tid];
            drb_part[bh * NREL + tid] = a;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // ==================== PHASE B: dK, dV, d_kw (1 pass) ====================
    {{
        float4 dwk[DH4];
        for (int k = 0; k < DH4; ++k) dwk[k] = float4(0.0f);
        if (row_id < SEQ) {{
            const uint j = row_id;
            float4 kk[DH4], vj[DH4], dka[DH4], dva[DH4];
            for (int k = 0; k < DH4; ++k) {{
                kk[k] = float4(Ks[j * DH4 + k]) * wkqs[k];
                vj[k] = float4(Vs[j * DH4 + k]);
                dka[k] = float4(0.0f);
                dva[k] = float4(0.0f);
            }}
            for (int ii = int(s_id) * {bj}; ii + {bj - 1} < SEQ; ii += {step}) {{
                {b_s}
                for (int k = 0; k < DH4; ++k) {{
                    const float4 kk_k = kk[k];
                    const float4 vj_k = vj[k];
                    {b_dot}
                }}
                {b_p}
                for (int k = 0; k < DH4; ++k) {{
                    dka[k] += {b_dk};
                    dva[k] += {b_dv};
                }}
            }}
            {sk_merge_b}
            if (s_id == 0) {{
                float c = 0.0f;
                float4 gk[DH4];
                for (int k = 0; k < DH4; ++k) {{
                    const float4 dkw = dka[k] * wqs[k] * SCALE;
                    const float4 kn = float4(Ks[j * DH4 + k]);
                    dwk[k] = dkw * kn;
                    gk[k] = dkw * wks[k];
                    c += dot(gk[k], kn);
                }}
                c *= (1.0f / DH);
                const float a = rk[j];
                device T* dst = dqkv + (size_t)bb * SEQ * QS + j * QS + hh * DH;
                for (int k = 0; k < DH4; ++k) {{
                    const float4 v = a * (gk[k] - float4(Ks[j * DH4 + k]) * c);
                    dst[DM + 4*k+0] = static_cast<T>(v.x);
                    dst[DM + 4*k+1] = static_cast<T>(v.y);
                    dst[DM + 4*k+2] = static_cast<T>(v.z);
                    dst[DM + 4*k+3] = static_cast<T>(v.w);
                    const float4 u = dva[k];
                    dst[2*DM + 4*k+0] = static_cast<T>(u.x);
                    dst[2*DM + 4*k+1] = static_cast<T>(u.y);
                    dst[2*DM + 4*k+2] = static_cast<T>(u.z);
                    dst[2*DM + 4*k+3] = static_cast<T>(u.w);
                }}
            }}
        }}
        for (int k = 0; k < DH4; ++k) {{
            for (int c4 = 0; c4 < 4; ++c4) {{
                const float b2 = simd_sum(dwk[k][c4]);
                if (lane == 0) red[sg * DH + 4 * k + c4] = b2;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DH) {{
            float b2 = 0.0f;
            for (int s2 = 0; s2 < NSG; ++s2) b2 += red[s2 * DH + tid];
            dkw_part[bh * DH + tid] = b2;
        }}
    }}
    """


# AdaLN-RMSNorm v2: 1 threadgroup per batch item -> tanh(g) & bias computed ONCE per (b, d).
_ADALN_FWD_SRC = r"""
    constexpr int NPL = DM / 32;
    constexpr int NSG = TPG / 32;
    const uint bb   = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = tid / 32;
    const uint lane = tid % 32;

    float wsc[NPL], ab[NPL];
    for (int k = 0; k < NPL; ++k) {
        const uint d = lane + 32 * k;
        const float gv = static_cast<float>(g[bb * g_strides[0] + d * g_strides[1]]);
        const float bv = static_cast<float>(b[bb * b_strides[0] + d * b_strides[1]]);
        wsc[k] = static_cast<float>(w[d]) * (1.0f + ADA * metal::fast::tanh(gv));
        ab[k]  = ADA * bv;
    }
    for (int t = int(sg); t < SEQ; t += NSG) {
        const size_t row = (size_t)bb * SEQ + t;
        const device T* xr = x + row * DM;
        float xv[NPL];
        float ss = 0.0f;
        for (int k = 0; k < NPL; ++k) {
            xv[k] = static_cast<float>(xr[lane + 32 * k]);
            ss += xv[k] * xv[k];
        }
        ss = simd_sum(ss);
        const float r = metal::precise::rsqrt(ss * (1.0f / DM) + EPS);
        device T* o = out + row * DM;
        for (int k = 0; k < NPL; ++k) {
            o[lane + 32 * k] = static_cast<T>(xv[k] * r * wsc[k] + ab[k]);
        }
    }
"""

_ADALN_BWD_SRC = r"""
    constexpr int NPL = DM / 32;
    constexpr int NSG = TPG / 32;
    const uint bb   = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = tid / 32;
    const uint lane = tid % 32;
    threadgroup float red[3 * NSG * DM];

    float wv[NPL], sv[NPL], adb[NPL], adg[NPL], adw[NPL];
    for (int k = 0; k < NPL; ++k) {
        const uint d = lane + 32 * k;
        const float gv = static_cast<float>(g[bb * g_strides[0] + d * g_strides[1]]);
        wv[k] = static_cast<float>(w[d]);
        sv[k] = 1.0f + ADA * metal::fast::tanh(gv);
        adb[k] = 0.0f; adg[k] = 0.0f; adw[k] = 0.0f;
    }
    for (int t = int(sg); t < SEQ; t += NSG) {
        const size_t row = (size_t)bb * SEQ + t;
        const device T* xr = x + row * DM;
        const device T* gr = dy + row * DM;
        float xv[NPL], gyv[NPL];
        float ss = 0.0f;
        for (int k = 0; k < NPL; ++k) {
            xv[k] = static_cast<float>(xr[lane + 32 * k]);
            gyv[k] = static_cast<float>(gr[lane + 32 * k]);
            ss += xv[k] * xv[k];
        }
        ss = simd_sum(ss);
        const float r = metal::precise::rsqrt(ss * (1.0f / DM) + EPS);
        float c = 0.0f;
        float gw[NPL];
        for (int k = 0; k < NPL; ++k) {
            const float n = xv[k] * r;
            gw[k] = gyv[k] * sv[k] * wv[k];
            c += gw[k] * n;
            adb[k] += gyv[k];
            adg[k] += gyv[k] * n * wv[k];
            adw[k] += gyv[k] * n;
        }
        c = simd_sum(c) * (1.0f / DM);
        device T* dxr = dx + row * DM;
        for (int k = 0; k < NPL; ++k) {
            dxr[lane + 32 * k] = static_cast<T>(r * (gw[k] - xv[k] * r * c));
        }
    }
    for (int k = 0; k < NPL; ++k) {
        const uint d = lane + 32 * k;
        red[(0 * NSG + sg) * DM + d] = adb[k];
        red[(1 * NSG + sg) * DM + d] = adg[k];
        red[(2 * NSG + sg) * DM + d] = adw[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < uint(DM); d += TPG) {
        float sb = 0.0f, sgg = 0.0f, sw = 0.0f;
        for (int s2 = 0; s2 < NSG; ++s2) {
            sb  += red[(0 * NSG + s2) * DM + d];
            sgg += red[(1 * NSG + s2) * DM + d];
            sw  += red[(2 * NSG + s2) * DM + d];
        }
        const float gv = static_cast<float>(g[bb * g_strides[0] + d * g_strides[1]]);
        const float th = metal::fast::tanh(gv);
        db[bb * DM + d] = static_cast<TG>(ADA * sb);
        dg[bb * DM + d] = static_cast<TG>(ADA * (1.0f - th * th) * sgg);
        dw_part[bb * DM + d] = (1.0f + ADA * th) * sw;
    }
"""

# ----------------------------------------------------------------------------------------------------
# Kernel object cache
# ----------------------------------------------------------------------------------------------------

_KERNELS: dict[tuple[Any, ...], Any] = {}


def _consts_header(**consts: float) -> str:
    return "".join(f"constant constexpr float {k} = {_flt(v)};\n" for k, v in consts.items())


def _get_attn_fwd_kernel(sram_ty: str, scale: float, eps: float) -> Any:
    key = ("attn_fwd_v2", sram_ty, float(scale), float(eps))
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    tag = f"{abs(hash(key)) & 0xFFFFFFFF:08x}"
    kern = mx.fast.metal_kernel(
        name=f"junqi_attn_fwd_{sram_ty}_{tag}",
        input_names=["qkv", "qw", "kw", "rb", "rel"],
        output_names=["out", "lse"],
        source=_make_attn_fwd_src(sram_ty),
        header=_consts_header(SCALE=scale, EPS=eps),
        compile_options={"math_mode": "fast"},
    )
    _KERNELS[key] = kern
    return kern


def _get_attn_bwd_kernel(sram_ty: str, bj: int, sk: int, scale: float, eps: float) -> Any:
    key = ("attn_bwd_v2", sram_ty, bj, sk, float(scale), float(eps))
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    tag = f"{abs(hash(key)) & 0xFFFFFFFF:08x}"
    kern = mx.fast.metal_kernel(
        name=f"junqi_attn_bwd_{sram_ty}_{bj}_{sk}_{tag}",
        input_names=["qkv", "qw", "kw", "rb", "rel", "dout", "out", "lse"],
        output_names=["dqkv", "dqw_part", "dkw_part", "drb_part"],
        source=_make_attn_bwd_src(sram_ty, bj, sk),
        header=_consts_header(SCALE=scale, EPS=eps),
        compile_options={"math_mode": "fast"},
    )
    _KERNELS[key] = kern
    return kern


def _get_adaln_kernel(kind: str, eps: float) -> Any:
    key = (kind, float(eps))
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    tag = f"{abs(hash(key)) & 0xFFFFFFFF:08x}"
    if kind == "adaln_fwd_v2":
        kern = mx.fast.metal_kernel(
            name=f"junqi_adaln_fwd_{tag}",
            input_names=["x", "w", "g", "b"],
            output_names=["out"],
            source=_ADALN_FWD_SRC,
            header=_consts_header(EPS=eps, ADA=_ADALN_SCALE),
            ensure_row_contiguous=False,
            compile_options={"math_mode": "fast"},
        )
    elif kind == "adaln_bwd_v2":
        kern = mx.fast.metal_kernel(
            name=f"junqi_adaln_bwd_{tag}",
            input_names=["x", "w", "g", "dy"],
            output_names=["dx", "dg", "db", "dw_part"],
            source=_ADALN_BWD_SRC,
            header=_consts_header(EPS=eps, ADA=_ADALN_SCALE),
            ensure_row_contiguous=False,
            compile_options={"math_mode": "fast"},
        )
    else:  # pragma: no cover
        raise ValueError(kind)
    _KERNELS[key] = kern
    return kern


# ----------------------------------------------------------------------------------------------------
# Fused QK-Norm + graph-biased attention
# ----------------------------------------------------------------------------------------------------


def _attn_dims(qkv: mx.array, rel_bias_w: mx.array) -> tuple[int, int, int, int, int, int]:
    bsz, seq, three_d = qkv.shape
    dm = three_d // 3
    nrel, nh = rel_bias_w.shape
    dh = dm // nh
    return bsz, seq, dm, nh, dh, nrel


def _attn_templates(qkv, q_norm_w, rel_bias_w, rel_idx, seq, dm, nh, dh, nrel, tpg):
    return [
        ("T", qkv.dtype),
        ("TW", q_norm_w.dtype),
        ("TB", rel_bias_w.dtype),
        ("TR", rel_idx.dtype),
        ("SEQ", seq),
        ("DM", dm),
        ("NH", nh),
        ("DH", dh),
        ("NREL", nrel),
        ("TPG", tpg),
    ]


def _pick_sram_fwd(dtype: mx.Dtype) -> str:
    return "half" if dtype == mx.float16 else "float"


def _pick_bwd_cfg(dtype: mx.Dtype, seq: int) -> tuple[str, int, int]:
    """Tuned (sram_ty, bj, sk) per dtype on M1 Max, with safe fallback for non-divisible seq."""
    if dtype == mx.float16:
        sram_ty, bj, sk = "half", 2, 1
    elif dtype == mx.bfloat16:
        sram_ty, bj, sk = "bfloat", 1, 1
    else:
        sram_ty, bj, sk = "float", 2, 2
    if seq % (bj * sk) != 0:
        bj, sk = 1, 1
    return sram_ty, bj, sk


def _attn_fwd_impl(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, scale, eps):
    bsz, seq, dm, nh, dh, nrel = _attn_dims(qkv, rel_bias_w)
    tpg = _tpg_for_seq(seq)
    kern = _get_attn_fwd_kernel(_pick_sram_fwd(qkv.dtype), scale, eps)
    kw_cast = k_norm_w.astype(q_norm_w.dtype)
    return kern(
        inputs=[qkv, q_norm_w, kw_cast, rel_bias_w, rel_idx],
        template=_attn_templates(qkv, q_norm_w, rel_bias_w, rel_idx, seq, dm, nh, dh, nrel, tpg),
        grid=(bsz * nh * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, seq, dm), (bsz * nh, seq)],
        output_dtypes=[qkv.dtype, mx.float32],
    )


def _attn_bwd_impl(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, dout, out, lse, scale, eps):
    bsz, seq, dm, nh, dh, nrel = _attn_dims(qkv, rel_bias_w)
    sram_ty, bj, sk = _pick_bwd_cfg(qkv.dtype, seq)
    tpg = _tpg_for_seq(seq) * sk
    kern = _get_attn_bwd_kernel(sram_ty, bj, sk, scale, eps)
    kw_cast = k_norm_w.astype(q_norm_w.dtype)
    dqkv, dqw_p, dkw_p, drb_p = kern(
        inputs=[qkv, q_norm_w, kw_cast, rel_bias_w, rel_idx, dout.astype(qkv.dtype), out, lse],
        template=_attn_templates(qkv, q_norm_w, rel_bias_w, rel_idx, seq, dm, nh, dh, nrel, tpg),
        grid=(bsz * nh * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, seq, 3 * dm), (bsz * nh, dh), (bsz * nh, dh), (bsz * nh, nrel)],
        output_dtypes=[qkv.dtype, mx.float32, mx.float32, mx.float32],
    )
    d_qw = mx.sum(dqw_p, axis=0).astype(q_norm_w.dtype)
    d_kw = mx.sum(dkw_p, axis=0).astype(k_norm_w.dtype)
    d_rb = mx.transpose(mx.sum(drb_p.reshape(bsz, nh, nrel), axis=0), (1, 0)).astype(rel_bias_w.dtype)
    return dqkv, d_qw, d_kw, d_rb


_ATTN_FN_CACHE: dict[tuple[float, float], Any] = {}


def _attn_custom_fn(scale: float, eps: float) -> Any:
    key = (float(scale), float(eps))
    fn = _ATTN_FN_CACHE.get(key)
    if fn is not None:
        return fn

    @mx.custom_function
    def _attn(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx):
        return _attn_fwd_impl(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, scale, eps)

    @_attn.vjp
    def _attn_vjp(primals, cotangent, outputs):
        qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx = primals
        dout = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
        out, lse = outputs
        dqkv, d_qw, d_kw, d_rb = _attn_bwd_impl(
            qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, dout, out, lse, scale, eps
        )
        return dqkv, d_qw, d_kw, d_rb, None

    _ATTN_FN_CACHE[key] = _attn
    return _attn


def fused_qknorm_graph_attn(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    rel_bias_w: mx.array,
    rel_idx: mx.array,
    scale: float = 0.25,
    eps: float = 1e-6,
) -> mx.array:
    """Fused QK-RMSNorm + graph-biased softmax attention.

    Args:
      qkv: ``(B, T, 3D)`` raw ``h @ qkv.weight.T`` (q | k | v concatenated on the last axis).
      q_norm_w, k_norm_w: ``(D/H,)`` RMSNorm weights shared across heads.
      rel_bias_w: ``(R, H)`` relation-bias embedding table (``nn.Embedding(R, H).weight`` layout).
      rel_idx: ``(T, T)`` integer relation ids in ``[0, R)`` (``int32`` or ``uint8``).
    Returns:
      ``(B, T, D)`` head-merged attention output (before ``proj``), dtype of ``qkv``.
    """
    bsz, seq, dm, nh, dh, nrel = _attn_dims(qkv, rel_bias_w)
    if not attn_supported(seq, dm, nh):
        _warn_fallback(
            "fused_qknorm_graph_attn",
            f"unsupported shape/device (seq={seq}, d_model={dm}, num_heads={nh}, head_dim={dh}, metal={_metal_ok()}); "
            "requires dh in (4,8,16,32), 1<=seq<=1024, and Metal GPU",
            ("attn_unsupported", seq, dm, nh),
        )
        return ref_qknorm_graph_attn(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, scale, eps)
    if tuple(rel_idx.shape) != (seq, seq):
        _warn_fallback(
            "fused_qknorm_graph_attn",
            f"rel_idx shape {tuple(rel_idx.shape)} != ({seq}, {seq})",
            ("rel_shape", tuple(rel_idx.shape), seq),
        )
        return ref_qknorm_graph_attn(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx, scale, eps)
    # 4x less L1 traffic on relation lookups.
    if nrel <= 255 and rel_idx.dtype != mx.uint8:
        rel_idx = rel_idx.astype(mx.uint8)
    out, _lse = _attn_custom_fn(scale, eps)(qkv, q_norm_w, k_norm_w, rel_bias_w, rel_idx)
    return out


# ----------------------------------------------------------------------------------------------------
# Fused AdaLN-RMSNorm
# ----------------------------------------------------------------------------------------------------

_ADALN_TPG = 128


def _adaln_fwd_impl(x, norm_w, g, b, eps):
    bsz, seq, dm = x.shape
    kern = _get_adaln_kernel("adaln_fwd_v2", eps)
    tpg = _ADALN_TPG
    return kern(
        inputs=[mx.contiguous(x), mx.contiguous(norm_w), g, b],
        template=[("T", x.dtype), ("TW", norm_w.dtype), ("TG", g.dtype), ("SEQ", seq), ("DM", dm), ("TPG", tpg)],
        grid=(bsz * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, seq, dm)],
        output_dtypes=[x.dtype],
    )[0]


def _adaln_bwd_impl(x, norm_w, g, dy, eps):
    bsz, seq, dm = x.shape
    kern = _get_adaln_kernel("adaln_bwd_v2", eps)
    tpg = _ADALN_TPG
    dx, dg, db, dw_p = kern(
        inputs=[mx.contiguous(x), mx.contiguous(norm_w), g, mx.contiguous(dy.astype(x.dtype))],
        template=[("T", x.dtype), ("TW", norm_w.dtype), ("TG", g.dtype), ("SEQ", seq), ("DM", dm), ("TPG", tpg)],
        grid=(bsz * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, seq, dm), (bsz, dm), (bsz, dm), (bsz, dm)],
        output_dtypes=[x.dtype, g.dtype, g.dtype, mx.float32],
    )
    return dx, dg, db, mx.sum(dw_p, axis=0).astype(norm_w.dtype)


_ADALN_FN_CACHE: dict[float, Any] = {}


def _adaln_custom_fn(eps: float) -> Any:
    fn = _ADALN_FN_CACHE.get(float(eps))
    if fn is not None:
        return fn

    @mx.custom_function
    def _adaln(x, norm_w, g, b):
        return _adaln_fwd_impl(x, norm_w, g, b, eps)

    @_adaln.vjp
    def _adaln_vjp(primals, cotangent, output):
        x, norm_w, g, b = primals
        dy = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
        dx, dg, db, dw = _adaln_bwd_impl(x, norm_w, g, dy, eps)
        return dx, dw, dg, db.astype(b.dtype)

    _ADALN_FN_CACHE[float(eps)] = _adaln
    return _adaln


def fused_adaln_rms_norm(x: mx.array, norm_w: mx.array, g: mx.array, b: mx.array, eps: float = 1e-6) -> mx.array:
    """``rms_norm(x, norm_w, eps) * (1 + 0.25 * tanh(g)) + 0.25 * b`` in one Metal pass.

    Args:
      x: ``(B, T, D)``;  norm_w: ``(D,)``;  g, b: ``(B, D)`` (or ``(B, 1, D)``), may be strided views.
    """
    if g.ndim == 3:
        g = g.reshape(g.shape[0], g.shape[-1])
    if b.ndim == 3:
        b = b.reshape(b.shape[0], b.shape[-1])
    if x.ndim != 3:
        _warn_fallback("fused_adaln_rms_norm", f"x.ndim={x.ndim} != 3 (shape={tuple(x.shape)})", ("ndim", x.ndim))
        return ref_adaln_rms_norm(x, norm_w, g, b, eps)
    if not adaln_supported(x.shape[-1]):
        _warn_fallback(
            "fused_adaln_rms_norm",
            f"unsupported d_model={x.shape[-1]} or Metal unavailable (metal={_metal_ok()}); "
            "requires d_model % 32 == 0 and 32 <= d_model <= 2048",
            ("adaln_unsupported", x.shape[-1]),
        )
        return ref_adaln_rms_norm(x, norm_w, g, b, eps)
    if g.dtype != b.dtype:
        _warn_fallback(
            "fused_adaln_rms_norm",
            f"mismatched g.dtype={g.dtype} vs b.dtype={b.dtype}",
            ("dtype_mismatch", str(g.dtype), str(b.dtype)),
        )
        return ref_adaln_rms_norm(x, norm_w, g, b, eps)
    return _adaln_custom_fn(eps)(x, norm_w, g, b)
