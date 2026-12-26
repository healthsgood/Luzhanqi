"""Export Junqi-Zero Transformer / Looped-Transformer checkpoints to compact `.jzw` (JZW1) binary format.

Format (little-endian, zero protobuf overhead):
  Header:
    magic:          4 bytes  b"JZW1"
    version:        uint32   (1)
    tensor_count:   uint32
    meta_len:       uint32
    meta_json:      UTF-8 JSON (arch, dims, loops, head flags)
  Repeated `tensor_count` times:
    name_len:       uint16
    name:           UTF-8 bytes (PyTorch canonical name)
    dtype:          uint8    (0 = FP16 raw, 1 = INT8 row-symmetric with FP16 per-row scales)
    ndim:           uint8
    dims:           uint16[ndim]
    payload:        FP16[numel] if dtype==0
                    INT8: FP16[dims[0]] + INT8[dims[0]*dims[1]] if dtype==1
                    INT4: FP16[dims[0]] + PACKED_UINT8[ceil(dims[0]*dims[1]/2)] (signed -7..+7, low nibble first, stored as val+8) if dtype==2
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import (
    GLOBAL_FEATURES,
    JunqiZeroNet,
    ModelConfig,
)


def _quantize_row_sym_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w32 = w.astype(np.float32, copy=False)
    row_max = np.max(np.abs(w32), axis=1)
    scales = np.where(row_max > 0.0, row_max / 127.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.rint(w32 * inv), -127, 127).astype(np.int8)
    return scales, q


def _quantize_row_sym_int4(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack row-symmetric signed INT4 [-7, +7] as 2 nibbles/byte (low nibble first, offset +8)."""
    w32 = w.astype(np.float32, copy=False)
    row_max = np.max(np.abs(w32), axis=1)
    scales = np.where(row_max > 0.0, row_max / 7.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    q = np.clip(np.rint(w32 * inv), -7, 7).astype(np.int32).reshape(-1)
    u = (q + 8).astype(np.uint8)
    if u.size % 2 == 1:
        u = np.concatenate([u, np.array([8], dtype=np.uint8)])
    packed = (u[0::2] | (u[1::2] << 4)).astype(np.uint8)
    return scales, packed


def _load_pt_as_torch(ckpt_path: Path) -> tuple[JunqiZeroNet, ModelConfig, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("model_config") or ckpt.get("cfg") or {}
    cfg = ModelConfig(**cfg_dict)
    model = JunqiZeroNet(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg, int(ckpt.get("iteration", 0))


def _collect_tensors(model: JunqiZeroNet, cfg: ModelConfig) -> dict[str, np.ndarray]:
    sd = model.state_dict()
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        # Skip non-trainable precomputed structural buffers
        if k.startswith("rel_idx") or k == "rel_idx" or k.endswith("rel_idx"):
            continue
        if k.endswith("num_batches_tracked"):
            continue
        if k.startswith("draw_head.") and not bool(getattr(cfg, "enable_mutual_draw", False)):
            continue
        out[k] = v.detach().cpu().numpy().astype(np.float32, copy=False)
    return out


def export_jzw(
    ckpt_path: Path,
    out_path: Path,
    mode: str = "int8",
    loops_override: int | None = None,
    min_quant_numel: int = 128,
) -> dict[str, Any]:
    assert mode in ("int8", "int4", "fp16"), f"Unsupported mode: {mode}"
    model, cfg, iteration = _load_pt_as_torch(ckpt_path)
    tensors = _collect_tensors(model, cfg)

    # Derive exact structural metadata from actual weights
    pol_dim = int(tensors["pol_proj.0.weight"].shape[0])
    policy_embed_dim = int(tensors["from_proj.weight"].shape[0])
    gf = int(tensors["global_encoder.0.weight"].shape[1])
    gh = int(tensors["global_encoder.2.weight"].shape[0])
    val_node_dim = int(tensors["val_node.0.weight"].shape[0])
    val_fc_hidden = int(tensors["val_fc.0.weight"].shape[0])
    has_draw_head = "draw_head.weight" in tensors
    if cfg.arch == "looped_transformer":
        ffn_hidden = int(tensors["loop_blocks.0.ffn.w_gate.weight"].shape[0])
        num_heads = int(tensors["loop_blocks.0.rel_bias.weight"].shape[1])
        max_loops = int(tensors["loop_step_emb.weight"].shape[0])
    else:
        ffn_hidden = int(tensors["blocks.0.ffn.w_gate.weight"].shape[0])
        num_heads = int(tensors["blocks.0.rel_bias.weight"].shape[1])
        max_loops = 1
    default_loops = int(loops_override if loops_override is not None else getattr(cfg, "default_loops", 1))

    meta = {
        "arch": cfg.arch,
        "dModel": int(cfg.channels),
        "numHeads": num_heads,
        "numPrelude": int(getattr(cfg, "num_prelude", 0)),
        "numLoopBlocks": int(getattr(cfg, "num_loop_blocks", 0)),
        "numPostlude": int(getattr(cfg, "num_postlude", 0)),
        "numBlocks": int(cfg.num_blocks),
        "defaultLoops": default_loops,
        "maxLoops": max_loops,
        "loopInjectScale": float(getattr(cfg, "loop_inject_scale", 0.25)),
        "ffnHidden": ffn_hidden,
        "globalFeatures": gf,
        "globalHidden": gh,
        "polDim": pol_dim,
        "policyEmbedDim": policy_embed_dim,
        "valNodeDim": val_node_dim,
        "valFcHidden": val_fc_hidden,
        "hasDrawHead": has_draw_head,
        "quant": mode,
        "iteration": iteration,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    chunks = [
        b"JZW1",
        struct.pack("<III", 1, len(tensors), len(meta_bytes)),
        meta_bytes,
    ]
    n_quant = 0
    n_fp16 = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name]
        name_b = name.encode("utf-8")
        # Keep norms, biases, embeddings, rel_bias, and tiny matrices in FP16
        keep_fp16 = (
            mode not in ("int8", "int4")
            or arr.ndim != 2
            or arr.size < min_quant_numel
            or name.endswith(".bias")
            or "norm" in name
            or "emb" in name
            or "rel_bias" in name
            or "rel_policy_bias" in name
        )
        chunks.append(struct.pack("<H", len(name_b)))
        chunks.append(name_b)
        if keep_fp16:
            n_fp16 += 1
            chunks.append(struct.pack("<BB", 0, arr.ndim))
            for d in arr.shape:
                chunks.append(struct.pack("<H", int(d)))
            chunks.append(np.ascontiguousarray(arr.astype(np.float16)).tobytes())
        elif mode == "int8":
            n_quant += 1
            scales, q = _quantize_row_sym_int8(arr)
            chunks.append(struct.pack("<BB", 1, arr.ndim))
            for d in arr.shape:
                chunks.append(struct.pack("<H", int(d)))
            chunks.append(np.ascontiguousarray(scales).tobytes())
            chunks.append(np.ascontiguousarray(q).tobytes())
        else:
            n_quant += 1
            scales, packed = _quantize_row_sym_int4(arr)
            chunks.append(struct.pack("<BB", 2, arr.ndim))
            for d in arr.shape:
                chunks.append(struct.pack("<H", int(d)))
            chunks.append(np.ascontiguousarray(scales).tobytes())
            chunks.append(np.ascontiguousarray(packed).tobytes())

    blob = b"".join(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    gz_len = len(gzip.compress(blob, compresslevel=9))
    br_len: int | None = None
    try:
        import brotli  # type: ignore
        br_len = len(brotli.compress(blob, quality=11))
    except Exception:
        pass

    info = {
        "out": str(out_path),
        "mode": mode,
        "raw_kb": round(len(blob) / 1024.0, 2),
        "gz9_kb": round(gz_len / 1024.0, 2),
        "br11_kb": round(br_len / 1024.0, 2) if br_len is not None else None,
        "quant_tensors": n_quant,
        "fp16_tensors": n_fp16,
        "meta": meta,
    }
    print(
        f"[JZW] Exported {out_path} ({mode}): raw={info['raw_kb']:.2f} KB | "
        f"gz-9={info['gz9_kb']:.2f} KB | "
        + (f"br-11={info['br11_kb']:.2f} KB | " if info["br11_kb"] is not None else "")
        + f"tensors={n_quant} {mode} + {n_fp16} fp16 | loops={default_loops} | gf={gf} | draw={has_draw_head}",
        flush=True,
    )
    return info


def main() -> None:
    p = argparse.ArgumentParser(description="Export Junqi-Zero checkpoint to compact JZW1 binary format")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["int8", "int4", "fp16"], default="int8")
    p.add_argument("--loops", type=int, default=None)
    args = p.parse_args()
    export_jzw(Path(args.ckpt), Path(args.out), mode=args.mode, loops_override=args.loops)


if __name__ == "__main__":
    main()
