"""Export a trained Junqi-Zero PyTorch checkpoint to compact ONNX for browser WebGPU / ONNX Runtime Web."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from .model import COLS, GLOBAL_FEATURES, JunqiZeroNet, ModelConfig, ROWS, SPATIAL_CHANNELS


def export_checkpoint_to_onnx(
    ckpt_path: str | Path,
    out_path: str | Path,
    fp16: bool = False,
    loops: int | None = None,
) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = JunqiZeroNet(cfg).eval()
    model.load_state_dict(ckpt["model"])

    gf = int(getattr(cfg, "global_features", GLOBAL_FEATURES))
    dummy_sp = torch.zeros(1, SPATIAL_CHANNELS, ROWS, COLS, dtype=torch.float32)
    dummy_gl = torch.zeros(1, gf, dtype=torch.float32)

    orig_loops = model.cfg.default_loops
    eff_loops = 1 if loops is None else int(loops)
    if cfg.arch == "looped_transformer":
        # Default to 1 unrolled pass (unwrapped, keeping clean tensor names!) so ONE compact ~1.8MB ONNX
        # carries all unique weights + loop_step_emb for dynamic runtime looping in pure-TS `junqiTransformer.ts`.
        model.cfg.default_loops = eff_loops

    if fp16:
        model = model.half()
        dummy_sp = dummy_sp.half()
        dummy_gl = dummy_gl.half()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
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
            do_constant_folding=(cfg.arch != "looped_transformer"),
        )
    finally:
        model.cfg.default_loops = orig_loops

    onnx_model = onnx.load(str(out))
    if cfg.arch == "looped_transformer":
        # Preserve full loop_step_emb.weight (all max_loops rows) for pure-TS dynamic runtime looping
        from onnx import numpy_helper
        import numpy as np

        used_names = {t.name for t in onnx_model.graph.initializer} | {
            o for n in onnx_model.graph.node for o in n.output
        }
        if "loop_step_emb.weight" not in used_names:
            np_dtype = np.float16 if fp16 else np.float32
            arr = ckpt["model"]["loop_step_emb.weight"].detach().to(device="cpu", dtype=torch.float32).numpy().astype(np_dtype)
            onnx_model.graph.initializer.append(numpy_helper.from_array(arr, name="loop_step_emb.weight"))
            onnx.save(onnx_model, str(out))
    onnx.checker.check_model(onnx_model)
    size_mb = out.stat().st_size / (1024 * 1024)
    extra = f", arch={cfg.arch}" + (f", export_loops={1 if loops is None else loops}" if cfg.arch == "looped_transformer" else "")
    print(f"[ONNX] Exported verified model -> {out} ({size_mb:.2f} MB, fp16={fp16}{extra})")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export Junqi-Zero checkpoint to ONNX")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="runs/junqi_zero.onnx")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--loops", type=int, default=None, help="For looped_transformer: 1=compact dynamic TS (default), K=static unroll")
    args = p.parse_args()
    export_checkpoint_to_onnx(args.ckpt, args.out, fp16=args.fp16, loops=args.loops)


if __name__ == "__main__":
    main()
