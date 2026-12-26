"""Fused Metal (MSL) QK-RMSNorm + Masked Attention (supports self-attn and cross-attn).

Game-agnostic companion to ``mlx_fused_kernels.py`` for variable-length / padded Transformer tasks
(e.g. DouDizhu history & action streams, card/board games, audio/text encoders).

Features:
- Separate ``q (B, SQ, D)``, ``k (B, SK, D)``, ``v (B, SK, D)`` so both self-attention (``SQ == SK``)
  and cross-attention (``SQ != SK``) run through ONE kernel.
- Per-batch ``kv_valid (B, SK)`` bool mask; invalid keys are skipped uniformly across the whole
  threadgroup (zero warp divergence!).
- All-false ``kv_valid`` rows cleanly emit ``0`` output and ``0`` gradients (zero NaNs).
- 2-loop deterministic Metal backward using saved base-2 ``lse`` and per-TG FP32 partial sums for
  ``d_q_norm_w`` / ``d_k_norm_w`` (no atomics anywhere).
- FP32 accumulation throughout; supports FP32 / FP16 / BF16 inputs and ``dh in (4, 8, 16, 32)``.
- Falls back cleanly to ``ref_qknorm_masked_attn`` with deduplicated logging when unsupported.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from .mlx_fused_kernels import _consts_header, _metal_ok, _warn_fallback

__all__ = [
    "masked_attn_supported",
    "ref_qknorm_masked_attn",
    "fused_qknorm_masked_attn",
]

_MAX_TG_SRAM_BYTES = 28 * 1024  # Safe margin below Apple Silicon's 32 KB threadgroup limit.
_KERNELS: dict[tuple[Any, ...], Any] = {}
_FN_CACHE: dict[tuple[float, float], Any] = {}


def _tpg_for(sq: int, sk: int, dh: int) -> int:
    return max(32, ((max(sq, sk, dh) + 31) // 32) * 32)


def _sram_ty(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    return "float"


def _sram_elem_bytes(sram_ty: str) -> int:
    return 4 if sram_ty == "float" else 2


def masked_attn_supported(
    sq: int,
    sk: int,
    d_model: int,
    num_heads: int,
    dtype: mx.Dtype | None = None,
) -> bool:
    if num_heads <= 0 or d_model % num_heads != 0:
        return False
    dh = d_model // num_heads
    if dh not in (4, 8, 16, 32) or not (1 <= sq <= 1024 and 1 <= sk <= 1024):
        return False
    if not _metal_ok():
        return False
    if dtype is not None:
        st = _sram_ty(dtype)
        eb = _sram_elem_bytes(st)
        tpg = _tpg_for(sq, sk, dh)
        nsg = tpg // 32
        bwd_bytes = 2 * (sq + sk) * dh * eb + 4 * (2 * sq + sk) + sk + 3 * dh * 4 + nsg * dh * 4 + 256
        if bwd_bytes > _MAX_TG_SRAM_BYTES:
            return False
    return True


def ref_qknorm_masked_attn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    kv_valid: mx.array,
    scale: float,
    eps: float = 1e-6,
) -> mx.array:
    """Pure-MLX reference matching ``fused_qknorm_masked_attn`` (handles all-false rows safely)."""
    bsz, sq, dm = q.shape
    sk = k.shape[1]
    dh = q_norm_w.shape[0]
    nh = dm // dh
    qr = mx.fast.rms_norm(q.reshape(bsz, sq, nh, dh), q_norm_w, eps).transpose(0, 2, 1, 3)
    kr = mx.fast.rms_norm(k.reshape(bsz, sk, nh, dh), k_norm_w, eps).transpose(0, 2, 1, 3)
    vr = v.reshape(bsz, sk, nh, dh).transpose(0, 2, 1, 3)

    scores = mx.matmul(qr, kr.transpose(0, 1, 3, 2)).astype(mx.float32) * float(scale)
    vmask = kv_valid.astype(mx.bool_)[:, None, None, :]  # (B, 1, 1, SK)
    any_valid = mx.any(vmask, axis=-1, keepdims=True)  # (B, 1, 1, 1)
    # Safe softmax: substitute 0 logits on all-masked rows to avoid NaN, then zero the output.
    safe_scores = mx.where(vmask, scores, mx.array(-1e9, dtype=mx.float32))
    safe_scores = mx.where(any_valid, safe_scores, mx.array(0.0, dtype=mx.float32))
    probs = mx.softmax(safe_scores, axis=-1)
    probs = mx.where(vmask & any_valid, probs, mx.array(0.0, dtype=mx.float32))
    out = mx.matmul(probs.astype(vr.dtype), vr)
    return out.transpose(0, 2, 1, 3).reshape(bsz, sq, dm)


def _make_fwd_src(sram_ty: str) -> str:
    t4 = {"float": "float4", "half": "half4", "bfloat": "bfloat4"}[sram_ty]
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float S2 = SCALE * LOG2E;
    constexpr int DH4 = DH / 4;
    constexpr int RPI = TPG / DH;
    constexpr int NIT_K = (SK + RPI - 1) / RPI;

    const uint tid = thread_position_in_threadgroup.x;
    const uint bh  = threadgroup_position_in_grid.x;
    const uint bb  = bh / NH;
    const uint hh  = bh % NH;
    const uint dd  = tid % DH;
    const uint r0  = tid / DH;
    const size_t q_off = (size_t)bb * SQ * DM + hh * DH;
    const size_t k_off = (size_t)bb * SK * DM + hh * DH;
    const size_t m_off = (size_t)bb * SK;

    threadgroup {t4} Ks[SK * DH4];
    threadgroup {t4} Vs[SK * DH4];
    threadgroup uchar val_s[SK];
    threadgroup {sram_ty}* Kf = (threadgroup {sram_ty}*)Ks;
    threadgroup {sram_ty}* Vf = (threadgroup {sram_ty}*)Vs;

    // Cooperative coalesced load of K (RMS-normed & premultiplied by kw), V, and validity mask.
    const float kw_d = static_cast<float>(kw[dd]);
    for (int it = 0; it < NIT_K; ++it) {{
        const int r = int(r0) + it * RPI;
        const bool ok = r < SK;
        const uchar valid = ok ? kv_mask[m_off + r] : 0;
        const bool use = ok && (valid != 0);
        const size_t r_off = k_off + (size_t)(use ? r : 0) * DM;
        float kv = use ? static_cast<float>(k_in[r_off + dd]) : 0.0f;
        float vv = use ? static_cast<float>(v_in[r_off + dd]) : 0.0f;
        float sk = kv * kv;
        for (ushort off = DH / 2; off > 0; off >>= 1) {{
            sk += simd_shuffle_xor(sk, off);
        }}
        if (ok) {{
            if (use) {{
                Kf[r * DH + dd] = static_cast<{sram_ty}>(kv * metal::precise::rsqrt(sk * (1.0f / DH) + EPS) * kw_d);
                Vf[r * DH + dd] = static_cast<{sram_ty}>(vv);
            }} else {{
                Kf[r * DH + dd] = static_cast<{sram_ty}>(0.0f);
                Vf[r * DH + dd] = static_cast<{sram_ty}>(0.0f);
            }}
            if (dd == 0) val_s[r] = valid;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < SQ) {{
        const uint i = tid;
        float4 q[DH4];
        const size_t qi_off = q_off + (size_t)i * DM;
        float sq = 0.0f;
        for (int k = 0; k < DH4; ++k) {{
            float4 v = float4(static_cast<float>(q_in[qi_off + 4*k+0]), static_cast<float>(q_in[qi_off + 4*k+1]),
                              static_cast<float>(q_in[qi_off + 4*k+2]), static_cast<float>(q_in[qi_off + 4*k+3]));
            q[k] = v;
            sq += dot(v, v);
        }}
        const float rq = metal::precise::rsqrt(sq * (1.0f / DH) + EPS) * S2;
        for (int k = 0; k < DH4; ++k) {{
            float4 w4 = float4(static_cast<float>(qw[4*k+0]), static_cast<float>(qw[4*k+1]),
                               static_cast<float>(qw[4*k+2]), static_cast<float>(qw[4*k+3]));
            q[k] = q[k] * w4 * rq;
        }}

        float m = -INFINITY;
        float l = 0.0f;
        float4 acc[DH4];
        for (int k = 0; k < DH4; ++k) acc[k] = float4(0.0f);

        // val_s[j] is uniform across all threads in the threadgroup -> zero warp divergence.
        for (int j = 0; j < SK; ++j) {{
            if (val_s[j] == 0) continue;
            float s0 = 0.0f;
            for (int k = 0; k < DH4; ++k) s0 += dot(q[k], float4(Ks[j * DH4 + k]));
            const float mn = max(m, s0);
            const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
            const float p0 = metal::fast::exp2(s0 - mn);
            l = l * alpha + p0;
            for (int k = 0; k < DH4; ++k) acc[k] = acc[k] * alpha + p0 * float4(Vs[j * DH4 + k]);
            m = mn;
        }}

        device T* o = out + (size_t)bb * SQ * DM + i * DM + hh * DH;
        if (l > 0.0f) {{
            const float inv = 1.0f / l;
            for (int k = 0; k < DH4; ++k) {{
                const float4 a = acc[k] * inv;
                o[4*k+0] = static_cast<T>(a.x);
                o[4*k+1] = static_cast<T>(a.y);
                o[4*k+2] = static_cast<T>(a.z);
                o[4*k+3] = static_cast<T>(a.w);
            }}
            lse[bh * SQ + i] = m + metal::fast::log2(l);
        }} else {{
            for (int k = 0; k < DH4; ++k) {{
                o[4*k+0] = static_cast<T>(0.0f);
                o[4*k+1] = static_cast<T>(0.0f);
                o[4*k+2] = static_cast<T>(0.0f);
                o[4*k+3] = static_cast<T>(0.0f);
            }}
            lse[bh * SQ + i] = -INFINITY;
        }}
    }}
    """


def _make_bwd_src(sram_ty: str) -> str:
    t4 = {"float": "float4", "half": "half4", "bfloat": "bfloat4"}[sram_ty]
    return f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float S2 = SCALE * LOG2E;
    constexpr int DH4 = DH / 4;
    constexpr int NSG = TPG / 32;
    constexpr int RPI = TPG / DH;
    constexpr int NIT_Q = (SQ + RPI - 1) / RPI;
    constexpr int NIT_K = (SK + RPI - 1) / RPI;

    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = tid / 32;
    const uint lane = tid % 32;
    const uint bh   = threadgroup_position_in_grid.x;
    const uint bb   = bh / NH;
    const uint hh   = bh % NH;
    const uint dd   = tid % DH;
    const uint r0   = tid / DH;

    const size_t q_off = (size_t)bb * SQ * DM + hh * DH;
    const size_t k_off = (size_t)bb * SK * DM + hh * DH;
    const size_t m_off = (size_t)bb * SK;

    threadgroup {t4} Qs[SQ * DH4];
    threadgroup {t4} Ks[SK * DH4];
    threadgroup {t4} Vs[SK * DH4];
    threadgroup {t4} Gs[SQ * DH4];
    threadgroup float4 wqs[DH4];
    threadgroup float4 wks[DH4];
    threadgroup float4 wkqs[DH4];
    threadgroup float rq[SQ];
    threadgroup float rk[SK];
    threadgroup float lse_s[SQ];
    threadgroup float Dd[SQ];
    threadgroup uchar val_s[SK];
    threadgroup float red[NSG * DH];
    threadgroup {sram_ty}* Qf = (threadgroup {sram_ty}*)Qs;
    threadgroup {sram_ty}* Kf = (threadgroup {sram_ty}*)Ks;
    threadgroup {sram_ty}* Vf = (threadgroup {sram_ty}*)Vs;
    threadgroup {sram_ty}* Gf = (threadgroup {sram_ty}*)Gs;

    // Preload Q, dO, O -> Qs, Gs, rq, Dd, lse_s
    for (int it = 0; it < NIT_Q; ++it) {{
        const int r = int(r0) + it * RPI;
        const bool ok = r < SQ;
        const size_t ro = q_off + (size_t)r * DM + dd;
        float qv = ok ? static_cast<float>(q_in[ro]) : 0.0f;
        float gv = ok ? static_cast<float>(dout[ro]) : 0.0f;
        float ov = ok ? static_cast<float>(out[ro]) : 0.0f;
        float sq = qv * qv;
        float sd = gv * ov;
        for (ushort off = DH / 2; off > 0; off >>= 1) {{
            sq += simd_shuffle_xor(sq, off);
            sd += simd_shuffle_xor(sd, off);
        }}
        if (ok) {{
            const float a = metal::precise::rsqrt(sq * (1.0f / DH) + EPS);
            Qf[r * DH + dd] = static_cast<{sram_ty}>(qv * a);
            Gf[r * DH + dd] = static_cast<{sram_ty}>(gv);
            if (dd == 0) {{
                rq[r] = a;
                Dd[r] = sd;
                lse_s[r] = lse[bh * SQ + r];
            }}
        }}
    }}

    // Preload K, V, mask -> Ks, Vs, rk, val_s (zeroing invalid slots)
    for (int it = 0; it < NIT_K; ++it) {{
        const int r = int(r0) + it * RPI;
        const bool ok = r < SK;
        const uchar valid = ok ? kv_mask[m_off + r] : 0;
        const bool use = ok && (valid != 0);
        const size_t ko = k_off + (size_t)r * DM + dd;
        float kv = use ? static_cast<float>(k_in[ko]) : 0.0f;
        float vv = use ? static_cast<float>(v_in[ko]) : 0.0f;
        float sk = kv * kv;
        for (ushort off = DH / 2; off > 0; off >>= 1) {{
            sk += simd_shuffle_xor(sk, off);
        }}
        if (ok) {{
            if (use) {{
                const float c = metal::precise::rsqrt(sk * (1.0f / DH) + EPS);
                Kf[r * DH + dd] = static_cast<{sram_ty}>(kv * c);
                Vf[r * DH + dd] = static_cast<{sram_ty}>(vv);
                if (dd == 0) {{
                    rk[r] = c;
                    val_s[r] = valid;
                }}
            }} else {{
                Kf[r * DH + dd] = static_cast<{sram_ty}>(0.0f);
                Vf[r * DH + dd] = static_cast<{sram_ty}>(0.0f);
                if (dd == 0) {{
                    rk[r] = 0.0f;
                    val_s[r] = 0;
                }}
            }}
        }}
    }}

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

    // ==================== PHASE A: dQ and d_qw ====================
    {{
        float4 dwq[DH4];
        for (int k = 0; k < DH4; ++k) dwq[k] = float4(0.0f);

        if (tid < SQ) {{
            const uint i = tid;
            float4 q[DH4], go[DH4], dqa[DH4];
            for (int k = 0; k < DH4; ++k) {{
                q[k]   = float4(Qs[i * DH4 + k]) * wkqs[k];
                go[k]  = float4(Gs[i * DH4 + k]);
                dqa[k] = float4(0.0f);
            }}
            const float L2 = lse_s[i];
            const float Di = Dd[i];
            if (L2 > -INFINITY) {{
                for (int j = 0; j < SK; ++j) {{
                    if (val_s[j] == 0) continue;
                    float s0 = 0.0f;
                    float dp0 = 0.0f;
                    for (int k = 0; k < DH4; ++k) {{
                        s0  += dot(q[k],  float4(Ks[j * DH4 + k]));
                        dp0 += dot(go[k], float4(Vs[j * DH4 + k]));
                    }}
                    const float ds0 = metal::fast::exp2(s0 - L2) * (dp0 - Di);
                    for (int k = 0; k < DH4; ++k) dqa[k] += ds0 * float4(Ks[j * DH4 + k]);
                }}
            }}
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
            device T* dst = dq_out + (size_t)bb * SQ * DM + i * DM + hh * DH;
            for (int k = 0; k < DH4; ++k) {{
                const float4 v = a * (gq[k] - float4(Qs[i * DH4 + k]) * c);
                dst[4*k+0] = static_cast<T>(v.x);
                dst[4*k+1] = static_cast<T>(v.y);
                dst[4*k+2] = static_cast<T>(v.z);
                dst[4*k+3] = static_cast<T>(v.w);
            }}
        }}
        for (int k = 0; k < DH4; ++k) {{
            for (int c4 = 0; c4 < 4; ++c4) {{
                const float a = simd_sum(dwq[k][c4]);
                if (lane == 0) red[sg * DH + 4 * k + c4] = a;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < DH) {{
            float a = 0.0f;
            for (int s2 = 0; s2 < NSG; ++s2) a += red[s2 * DH + tid];
            dqw_part[bh * DH + tid] = a;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // ==================== PHASE B: dK, dV, and d_kw ====================
    {{
        float4 dwk[DH4];
        for (int k = 0; k < DH4; ++k) dwk[k] = float4(0.0f);

        if (tid < SK) {{
            const uint j = tid;
            device T* dk_dst = dk_out + (size_t)bb * SK * DM + j * DM + hh * DH;
            device T* dv_dst = dv_out + (size_t)bb * SK * DM + j * DM + hh * DH;
            if (val_s[j] != 0) {{
                float4 kk[DH4], vj[DH4], dka[DH4], dva[DH4];
                for (int k = 0; k < DH4; ++k) {{
                    kk[k]  = float4(Ks[j * DH4 + k]) * wkqs[k];
                    vj[k]  = float4(Vs[j * DH4 + k]);
                    dka[k] = float4(0.0f);
                    dva[k] = float4(0.0f);
                }}
                for (int i = 0; i < SQ; ++i) {{
                    const float Li = lse_s[i];
                    if (Li == -INFINITY) continue;
                    float s0 = 0.0f;
                    float dp0 = 0.0f;
                    for (int k = 0; k < DH4; ++k) {{
                        s0  += dot(kk[k], float4(Qs[i * DH4 + k]));
                        dp0 += dot(vj[k], float4(Gs[i * DH4 + k]));
                    }}
                    const float p0 = metal::fast::exp2(s0 - Li);
                    const float ds0 = p0 * (dp0 - Dd[i]);
                    for (int k = 0; k < DH4; ++k) {{
                        dka[k] += ds0 * float4(Qs[i * DH4 + k]);
                        dva[k] += p0  * float4(Gs[i * DH4 + k]);
                    }}
                }}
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
                for (int k = 0; k < DH4; ++k) {{
                    const float4 v = a * (gk[k] - float4(Ks[j * DH4 + k]) * c);
                    dk_dst[4*k+0] = static_cast<T>(v.x);
                    dk_dst[4*k+1] = static_cast<T>(v.y);
                    dk_dst[4*k+2] = static_cast<T>(v.z);
                    dk_dst[4*k+3] = static_cast<T>(v.w);
                    const float4 u = dva[k];
                    dv_dst[4*k+0] = static_cast<T>(u.x);
                    dv_dst[4*k+1] = static_cast<T>(u.y);
                    dv_dst[4*k+2] = static_cast<T>(u.z);
                    dv_dst[4*k+3] = static_cast<T>(u.w);
                }}
            }} else {{
                for (int k = 0; k < DH4; ++k) {{
                    dk_dst[4*k+0] = static_cast<T>(0.0f);
                    dk_dst[4*k+1] = static_cast<T>(0.0f);
                    dk_dst[4*k+2] = static_cast<T>(0.0f);
                    dk_dst[4*k+3] = static_cast<T>(0.0f);
                    dv_dst[4*k+0] = static_cast<T>(0.0f);
                    dv_dst[4*k+1] = static_cast<T>(0.0f);
                    dv_dst[4*k+2] = static_cast<T>(0.0f);
                    dv_dst[4*k+3] = static_cast<T>(0.0f);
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


def _get_kernel(kind: str, sram_ty: str, scale: float, eps: float) -> Any:
    key = (kind, sram_ty, float(scale), float(eps))
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    tag = f"{abs(hash(key)) & 0xFFFFFFFF:08x}"
    if kind == "fwd":
        kern = mx.fast.metal_kernel(
            name=f"nano_masked_attn_fwd_{tag}",
            input_names=["q_in", "k_in", "v_in", "qw", "kw", "kv_mask"],
            output_names=["out", "lse"],
            source=_make_fwd_src(sram_ty),
            header=_consts_header(SCALE=scale, EPS=eps),
            compile_options={"math_mode": "fast"},
        )
    else:
        kern = mx.fast.metal_kernel(
            name=f"nano_masked_attn_bwd_{tag}",
            input_names=["q_in", "k_in", "v_in", "qw", "kw", "kv_mask", "dout", "out", "lse"],
            output_names=["dq_out", "dk_out", "dv_out", "dqw_part", "dkw_part"],
            source=_make_bwd_src(sram_ty),
            header=_consts_header(SCALE=scale, EPS=eps),
            compile_options={"math_mode": "fast"},
        )
    _KERNELS[key] = kern
    return kern


def _fwd_impl(q, k, v, qw, kw, kv_mask, scale, eps):
    bsz, sq, dm = q.shape
    sk = k.shape[1]
    dh = qw.shape[0]
    nh = dm // dh
    tpg = _tpg_for(sq, sk, dh)
    st = _sram_ty(q.dtype)
    kern = _get_kernel("fwd", st, scale, eps)
    return kern(
        inputs=[q, k, v, qw, kw, kv_mask],
        template=[("T", q.dtype), ("TW", qw.dtype), ("SQ", sq), ("SK", sk), ("DM", dm), ("NH", nh), ("DH", dh), ("TPG", tpg)],
        grid=(bsz * nh * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, sq, dm), (bsz * nh, sq)],
        output_dtypes=[q.dtype, mx.float32],
    )


def _bwd_impl(q, k, v, qw, kw, kv_mask, dout, out, lse, scale, eps):
    bsz, sq, dm = q.shape
    sk = k.shape[1]
    dh = qw.shape[0]
    nh = dm // dh
    tpg = _tpg_for(sq, sk, dh)
    st = _sram_ty(q.dtype)
    kern = _get_kernel("bwd", st, scale, eps)
    dq, dk, dv, dqw_p, dkw_p = kern(
        inputs=[q, k, v, qw, kw, kv_mask, dout.astype(q.dtype), out, lse],
        template=[("T", q.dtype), ("TW", qw.dtype), ("SQ", sq), ("SK", sk), ("DM", dm), ("NH", nh), ("DH", dh), ("TPG", tpg)],
        grid=(bsz * nh * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(bsz, sq, dm), (bsz, sk, dm), (bsz, sk, dm), (bsz * nh, dh), (bsz * nh, dh)],
        output_dtypes=[q.dtype, q.dtype, q.dtype, mx.float32, mx.float32],
    )
    return dq, dk, dv, mx.sum(dqw_p, axis=0).astype(qw.dtype), mx.sum(dkw_p, axis=0).astype(kw.dtype)


def _custom_fn(scale: float, eps: float) -> Any:
    key = (float(scale), float(eps))
    fn = _FN_CACHE.get(key)
    if fn is not None:
        return fn

    @mx.custom_function
    def _m_attn(q, k, v, qw, kw, kv_mask):
        return _fwd_impl(q, k, v, qw, kw, kv_mask, scale, eps)

    @_m_attn.vjp
    def _m_attn_vjp(primals, cotangents, outputs):
        q, k, v, qw, kw, kv_mask = primals
        dout = cotangents[0]
        out, lse = outputs
        dq, dk, dv, dqw, dkw = _bwd_impl(q, k, v, qw, kw, kv_mask, dout, out, lse, scale, eps)
        return dq, dk, dv, dqw, dkw, None

    _FN_CACHE[key] = _m_attn
    return _m_attn


def fused_qknorm_masked_attn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    kv_valid: mx.array,
    scale: float,
    eps: float = 1e-6,
) -> mx.array:
    """Fused QK-RMSNorm + padding-masked attention (self or cross).

    Args:
      q: ``(B, SQ, D)`` raw Q projection (before head reshape).
      k, v: ``(B, SK, D)`` raw K/V projections (before head reshape).
      q_norm_w, k_norm_w: ``(D/H,)`` RMSNorm weights shared across heads.
      kv_valid: ``(B, SK)`` bool/uint8 mask (nonzero = valid key).
      scale: attention softmax scale (typically ``1 / sqrt(D/H)``).
    """
    bsz, sq, dm = q.shape
    sk = k.shape[1]
    dh = q_norm_w.shape[0]
    if dm % dh != 0 or k.shape != (bsz, sk, dm) or v.shape != (bsz, sk, dm) or tuple(kv_valid.shape) != (bsz, sk):
        _warn_fallback(
            "fused_qknorm_masked_attn",
            f"mismatched shapes q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} kv_valid={tuple(kv_valid.shape)} dh={dh}",
            ("shape_mismatch", sq, sk, dm, dh),
        )
        return ref_qknorm_masked_attn(q, k, v, q_norm_w, k_norm_w, kv_valid, scale, eps)
    nh = dm // dh
    if not masked_attn_supported(sq, sk, dm, nh, q.dtype):
        _warn_fallback(
            "fused_qknorm_masked_attn",
            f"unsupported config (example sq={sq}, sk={sk}, d_model={dm}, num_heads={nh}, head_dim={dh}, dtype={q.dtype}, metal={_metal_ok()}); "
            "requires dh in (4,8,16,32), 1<=sq,sk<=1024, SRAM<=28KB, and Metal GPU",
            ("unsupported", dm, nh, str(q.dtype)),
        )
        return ref_qknorm_masked_attn(q, k, v, q_norm_w, k_norm_w, kv_valid, scale, eps)
    mask_u8 = kv_valid if kv_valid.dtype == mx.uint8 else kv_valid.astype(mx.uint8)
    out, _lse = _custom_fn(scale, eps)(q, k, v, q_norm_w, k_norm_w, mask_u8)
    return out
