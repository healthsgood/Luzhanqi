"""Compatibility re-export shim for ``nano_ml.mlx_fused_kernels``.

The canonical Metal (MSL) kernel implementation lives in ``nano_ml/python/nano_ml/mlx_fused_kernels.py``
so ``junqi-zero``, ``douloop``, and future lightweight ML projects share a single tested source of truth.
"""

from __future__ import annotations

try:
    from nano_ml import mlx_fused_kernels as _impl
except ImportError as exc:  # pragma: no cover - environment setup hint
    raise ImportError(
        "Could not import `nano_ml.mlx_fused_kernels`. Install the shared package into this venv "
        "(e.g. `pip install --no-build-isolation --no-deps -e ../nano_ml` or add `<repo>/nano_ml/python` "
        "to a `.pth` file in site-packages)."
    ) from exc

from nano_ml.mlx_fused_kernels import (  # noqa: F401
    FUSED_MSL_DEFAULT,
    __all__,
    _metal_ok,
    adaln_supported,
    attn_supported,
    fused_adaln_rms_norm,
    fused_msl_enabled,
    fused_qknorm_graph_attn,
    ref_adaln_rms_norm,
    ref_qknorm_graph_attn,
    reset_fallback_warnings,
)
