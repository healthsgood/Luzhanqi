"""Average weights of compatible PyTorch checkpoints into a Model Soup checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description="Create a uniform FP32 Model Soup from checkpoints")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    loaded = [torch.load(c, map_location="cpu", weights_only=False) for c in args.ckpts]
    base = loaded[-1]
    avg_sd: dict[str, torch.Tensor] = {}
    keys = list(base["model"].keys())
    for k in keys:
        t0 = base["model"][k]
        if t0.is_floating_point():
            acc = sum(d["model"][k].to(dtype=torch.float32) for d in loaded) / float(len(loaded))
            avg_sd[k] = acc.to(dtype=t0.dtype)
        else:
            avg_sd[k] = t0.clone()

    out_ckpt = dict(base)
    out_ckpt["model"] = avg_sd
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, str(out_path))
    print(f"[Soup] Averaged {len(loaded)} checkpoints -> {out_path}")


if __name__ == "__main__":
    main()
