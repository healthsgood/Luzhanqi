"""Micro-benchmark: single MlxGraphTransformerBlock pure MLX vs fused MSL (compiled, warm, median)."""
import sys, time, statistics
from functools import partial
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from junqi_zero.mlx_model import MlxGraphTransformerBlock, cast_mlx_params
from junqi_zero.mlx_fused_kernels import fused_qknorm_graph_attn, ref_qknorm_graph_attn, fused_adaln_rms_norm, ref_adaln_rms_norm
from junqi_zero.model import build_junqi_relation_matrix

rel = mx.array(build_junqi_relation_matrix().numpy().astype(np.int32))
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 50


def bench(fn, *args, reps=REPS, inner=10):
    for _ in range(5):
        mx.eval(fn(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        outs = []
        for _ in range(inner):
            outs.append(fn(*args))
        mx.eval(outs)
        ts.append((time.perf_counter() - t) / inner * 1e3)
    return statistics.median(ts)


def make_block(dt, fused):
    mx.random.seed(1)
    blk = MlxGraphTransformerBlock(128, 8, 64)
    # non-trivial params
    blk.update(nn.utils.tree_map if False else blk.parameters())
    p = blk.parameters()
    p["rel_bias"]["weight"] = mx.random.normal((8, 8)) * 0.5
    p["adaln"]["weight"] = mx.random.normal((512, 64)) * 0.05
    blk.update(p)
    blk.update(cast_mlx_params(blk.parameters(), dt))
    blk.use_fused_msl = fused
    mx.eval(blk.parameters())
    return blk


def block_fwd(dt, B):
    res = {}
    for fused in (False, True):
        blk = make_block(dt, fused)
        x = mx.random.normal((B, 60, 128)).astype(dt)
        g = mx.random.normal((B, 64)).astype(dt)
        f = mx.compile(lambda x, g: blk(x, g, rel))
        res[fused] = bench(f, x, g)
    return res


def block_fwd_bwd(dt, B):
    res = {}
    for fused in (False, True):
        blk = make_block(dt, fused)
        x = mx.random.normal((B, 60, 128)).astype(dt)
        g = mx.random.normal((B, 64)).astype(dt)
        dy = mx.random.normal((B, 60, 128)).astype(dt)

        def loss(params, x, g):
            blk.update(params)
            return (blk(x, g, rel).astype(mx.float32) * dy).sum()

        vg = mx.value_and_grad(loss, argnums=(0, 1, 2))

        @mx.compile
        def step(params, x, g):
            l, gr = vg(params, x, g)
            return l, gr

        params = blk.trainable_parameters()
        res[fused] = bench(lambda x, g: step(params, x, g), x, g)
    return res


def attn_only(dt, B, bwd=False):
    res = {}
    qkv = mx.random.normal((B, 60, 384)).astype(dt)
    qw = (1 + 0.1 * mx.random.normal((16,))).astype(dt)
    kw = (1 + 0.1 * mx.random.normal((16,))).astype(dt)
    rb = (0.5 * mx.random.normal((8, 8))).astype(dt)
    dO = mx.random.normal((B, 60, 128)).astype(dt)
    for name, fn in (("ref", ref_qknorm_graph_attn), ("fused", fused_qknorm_graph_attn)):
        if bwd:
            g = mx.compile(mx.grad(lambda q, a, b, c: (fn(q, a, b, c, rel).astype(mx.float32) * dO).sum(), argnums=(0, 1, 2, 3)))
            res[name] = bench(g, qkv, qw, kw, rb)
        else:
            f = mx.compile(lambda q, a, b, c: fn(q, a, b, c, rel))
            res[name] = bench(f, qkv, qw, kw, rb)
    return res


def adaln_only(dt, B, bwd=False):
    res = {}
    x = mx.random.normal((B, 60, 128)).astype(dt)
    w = mx.random.normal((128,)).astype(dt)
    ada = mx.random.normal((B, 512)).astype(dt)
    dY = mx.random.normal((B, 60, 128)).astype(dt)
    for name, fn in (("ref", ref_adaln_rms_norm), ("fused", fused_adaln_rms_norm)):
        def f0(x, w, ada):
            g1, b1, _, _ = mx.split(ada, 4, axis=-1)
            return fn(x, w, g1, b1)
        if bwd:
            g = mx.compile(mx.grad(lambda x, w, a: (f0(x, w, a).astype(mx.float32) * dY).sum(), argnums=(0, 1, 2)))
            res[name] = bench(g, x, w, ada)
        else:
            res[name] = bench(mx.compile(f0), x, w, ada)
    return res


def fmt(r, a, b):
    return f"{r[a]:.3f} ms -> {r[b]:.3f} ms  ({r[a] / r[b]:.2f}x)"


if __name__ == "__main__":
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    if what in ("all", "ops"):
        for B in (256, 1024):
            print(f"attn FWD fp16 B={B}:      ", fmt(attn_only(mx.float16, B), "ref", "fused"))
            print(f"attn FWD+BWD bf16 B={B}:  ", fmt(attn_only(mx.bfloat16, B, True), "ref", "fused"))
            print(f"adaln FWD fp16 B={B}:     ", fmt(adaln_only(mx.float16, B), "ref", "fused"))
            print(f"adaln FWD+BWD bf16 B={B}: ", fmt(adaln_only(mx.bfloat16, B, True), "ref", "fused"))
    if what in ("all", "block"):
        for B in (64, 256, 1024):
            print(f"Block FWD fp16 B={B}:     ", fmt(block_fwd(mx.float16, B), False, True))
        for B in (256, 1024):
            print(f"Block FWD+BWD bf16 B={B}: ", fmt(block_fwd_bwd(mx.bfloat16, B), False, True))
        print(f"Block FWD+BWD fp32 B=1024:", fmt(block_fwd_bwd(mx.float32, 1024), False, True))
