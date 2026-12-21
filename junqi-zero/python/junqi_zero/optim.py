"""2026 Hybrid Muon + AdamW Optimizer for Junqi-Zero.

- Hidden 2D linear weight matrices (QKV, Attention Proj, SwiGLU, FiLM, Conv->2D view) -> Muon
  (Nesterov momentum + 5-step quintic Newton-Schulz orthogonalization + Consistent RMS scaling 0.2*sqrt(max(n,m))).
- Embeddings, 1D norms/biases, Conv2d kernels, and final output heads -> AdamW.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


@torch.no_grad()
def newton_schulz_5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the orthogonal polar factor U V^T."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    # bfloat16 accelerates matrix products on Apple Silicon MPS / CUDA while staying numerically stable
    x = g.to(torch.bfloat16) if g.device.type in ("mps", "cuda") else g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if transposed else x


class Muon(torch.optim.Optimizer):
    """Muon optimizer with Moonlight/Kimi-K2 Consistent RMS scaling & decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-4,
        ns_steps: int = 5,
        nesterov: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            mu: float = group["momentum"]
            wd: float = group["weight_decay"]
            ns_steps: int = group["ns_steps"]
            nesterov: bool = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf: torch.Tensor = state["buf"]
                buf.mul_(mu).add_(g)
                update = g.add(buf, alpha=mu) if nesterov else buf

                ortho = newton_schulz_5(update, steps=ns_steps).to(dtype=p.dtype)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * rms_scale)

        return loss


class HybridOptimizer:
    """Unified wrapper around (Muon for hidden 2D matrices, AdamW for 1D/embeddings/convs/heads)."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        self.optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr(self, lr: float) -> None:
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = lr

    def state_dict(self) -> dict[str, object]:
        return {"states": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict[str, object]) -> None:
        states = state.get("states")
        if isinstance(states, list) and len(states) == len(self.optimizers):
            for opt, s in zip(self.optimizers, states):
                opt.load_state_dict(s)


def build_optimizer(
    model: nn.Module,
    kind: str = "muon",
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
) -> tuple[HybridOptimizer, dict[str, int]]:
    if kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return HybridOptimizer([opt]), {"muon_params": 0, "adamw_params": total}

    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    head_or_embed_keys = (
        "pos_emb",
        "rel_bias",
        "rel_policy_bias",
        "token_in",
        "from_proj",
        "to_proj",
        "from_bias",
        "to_bias",
        "flip_head",
        "val_fc.2",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_special = any(k in name for k in head_or_embed_keys)
        if p.ndim == 2 and not is_special and min(p.shape) >= 8:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    opts: list[torch.optim.Optimizer] = []
    if muon_params:
        opts.append(Muon(muon_params, lr=lr, momentum=0.95, weight_decay=weight_decay))
    if adamw_params:
        opts.append(torch.optim.AdamW(adamw_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay))

    counts = {
        "muon_params": sum(p.numel() for p in muon_params),
        "adamw_params": sum(p.numel() for p in adamw_params),
    }
    return HybridOptimizer(opts), counts
