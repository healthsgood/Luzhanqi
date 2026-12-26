# `nano_ml`

Shared Apple Silicon MLX / Metal (MSL) kernels and compact-model ML utilities used by
[`junqi-zero`](../junqi-zero), [`douloop`](../douloop), and future lightweight ML projects.

## Contents

- `nano_ml.mlx_fused_kernels`:
  - `fused_adaln_rms_norm` (FP32/FP16/BF16, forward + deterministic Metal backward; supports `d_model % 32 == 0`)
  - `fused_qknorm_graph_attn` (FP32/FP16/BF16, forward + 2-loop Metal backward; supports `dh in (4, 8, 16, 32)`)
  - Pure-MLX reference implementations (`ref_adaln_rms_norm`, `ref_qknorm_graph_attn`)
  - Runtime switch: `NANO_ML_FUSED=0|1` (falls back to `JUNQI_MSL_FUSED=0|1`, then `FUSED_MSL_DEFAULT=True`)
  - Deduplicated fallback logging (one warning per unique `(op, reason, shape)`)

## Editable Setup (e.g. M3 Max)

If your `.venv` has `pip`:

```bash
pip install --no-build-isolation --no-deps -e nano_ml
```

Or if using a minimal venv without `pip`, write a `.pth` file pointing to `<repo>/nano_ml/python` in
`.venv/lib/python3.*/site-packages/nano_ml.pth`.

## Tests

```bash
junqi-zero/.venv/bin/pytest -q nano_ml/tests
```
