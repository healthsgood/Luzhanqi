"""Export a trained Junqi-Zero PyTorch checkpoint to compact ONNX for browser WebGPU / ONNX Runtime Web."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from .model import COLS, GLOBAL_FEATURES, JunqiZeroNet, ModelConfig, ROWS, SPATIAL_CHANNELS


def export_checkpoint_to_onnx(ckpt_path: str | Path, out_path: str | Path, fp16: bool = False) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = JunqiZeroNet(cfg).eval()
    model.load_state_dict(ckpt["model"])

    dummy_sp = torch.zeros(1, SPATIAL_CHANNELS, ROWS, COLS, dtype=torch.float32)
    dummy_gl = torch.zeros(1, GLOBAL_FEATURES, dtype=torch.float32)

    if fp16:
        model = model.half()
        dummy_sp = dummy_sp.half()
        dummy_gl = dummy_gl.half()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_sp, dummy_gl),
        str(out),
        input_names=["spatial", "global_feats"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "spatial": {0: "batch"},
            "global_feats": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[ONNX] Exported verified model -> {out} ({size_mb:.2f} MB, fp16={fp16})")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export Junqi-Zero checkpoint to ONNX")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="runs/junqi_zero.onnx")
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()
    export_checkpoint_to_onnx(args.ckpt, args.out, fp16=args.fp16)


if __name__ == "__main__":
    main()
