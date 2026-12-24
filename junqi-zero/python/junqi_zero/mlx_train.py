"""Apple Silicon Native MLX AlphaZero / ISMCTS Trainer for Junqi-Zero.

Pushes M1/M2/M3/M4 Apple Silicon hardware to maximum throughput:
- `@mx.compile` fuses the ENTIRE FP16 self-play forward graph into minimal Metal shaders
- `@mx.compile` fuses the ENTIRE FP32 training step (forward + KataGo masked CE + entropy + MSE
  + backprop + global grad-norm clip + 5-step bfloat16 Newton-Schulz Muon + AdamW) into ONE graph
- Unified Memory zero-copy bridge to Rust `BatchedIsmcts`
- Reuses `RollingSelfPlayPool` & O(1) `ReplayBuffer` from `train.py` with zero duplication
- 100% seamless `.pt` checkpoint interoperability (`--resume` any PyTorch checkpoint, export ONNX/Arena)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mlx_utils
import numpy as np

from . import _core
from .mlx_model import (
    MlxJunqiZeroNet,
    cast_mlx_params,
    count_mlx_parameters,
    load_pt_into_mlx,
    save_mlx_as_pt,
)
from .model import (
    GLOBAL_FEATURES,
    NODE_COUNT,
    SPATIAL_CHANNELS,
    ModelConfig,
)
from .train import (
    ReplayBuffer,
    RollingSelfPlayPool,
    TrainConfig,
    parse_args,
)

_HEAD_OR_EMBED_KEYS = (
    "pos_emb",
    "rel_bias",
    "rel_policy_bias",
    "token_in",
    "from_proj",
    "to_proj",
    "from_bias",
    "to_bias",
    "flip_head",
    "loop_step_emb",
    "draw_head",
    "val_fc.layers.2",
    "val_fc.2",
)


def mlx_newton_schulz_5(g: mx.array, steps: int = 5) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization in bfloat16 (matches `optim.newton_schulz_5`)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = g.shape[0] > g.shape[1]
    x32 = mx.swapaxes(g, 0, 1) if transposed else g
    x32 = x32.astype(mx.float32)
    norm = mx.sqrt(mx.sum(x32 * x32)) + 1e-7
    x = (x32 / norm).astype(mx.bfloat16)
    for _ in range(steps):
        gram = x @ mx.swapaxes(x, 0, 1)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = mx.swapaxes(x, 0, 1)
    return x.astype(mx.float32)


class MlxHybridMuonAdamW:
    """Pure-MLX compiled-graph Hybrid Muon + AdamW optimizer with global grad-norm clipping."""

    def __init__(
        self,
        model: MlxJunqiZeroNet,
        kind: str = "muon",
        weight_decay: float = 1e-4,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = 5,
        max_grad_norm: float = 2.0,
    ) -> None:
        self.kind = kind
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.ns_steps = ns_steps
        self.max_grad_norm = max_grad_norm

        self.muon_keys: set[str] = set()
        self.muon_params_count = 0
        self.adamw_params_count = 0
        muon_state: dict[str, mx.array] = {}
        adamw_state: dict[str, dict[str, mx.array]] = {}

        for key, arr in mlx_utils.tree_flatten(model.trainable_parameters()):
            is_special = any(k in key for k in _HEAD_OR_EMBED_KEYS)
            use_muon = (kind == "muon") and (arr.ndim == 2) and (not is_special) and (min(arr.shape) >= 8)
            if use_muon:
                self.muon_keys.add(key)
                self.muon_params_count += int(arr.size)
                muon_state[key] = mx.zeros_like(arr)
            else:
                self.adamw_params_count += int(arr.size)
                adamw_state[key] = {
                    "m": mx.zeros_like(arr),
                    "v": mx.zeros_like(arr),
                }

        self.state: dict[str, Any] = {
            "step": mx.array(0.0, dtype=mx.float32),
            "muon": muon_state,
            "adamw": adamw_state,
        }
        mx.eval(self.state)

    @property
    def param_counts(self) -> dict[str, int]:
        return {
            "muon_params": self.muon_params_count,
            "adamw_params": self.adamw_params_count,
        }

    def apply_gradients(self, grads: Any, model: MlxJunqiZeroNet, lr_arr: mx.array) -> None:
        """Applies clipped gradients in-place inside `@mx.compile`."""
        flat_grads = dict(mlx_utils.tree_flatten(grads))
        flat_params = mlx_utils.tree_flatten(model.trainable_parameters())

        # Global L2 gradient norm clipping
        total_sq = mx.array(0.0, dtype=mx.float32)
        for g in flat_grads.values():
            g32 = g.astype(mx.float32)
            total_sq = total_sq + mx.sum(g32 * g32)
        clip_coef = mx.minimum(
            mx.array(1.0, dtype=mx.float32),
            mx.array(self.max_grad_norm, dtype=mx.float32) / (mx.sqrt(total_sq) + 1e-6),
        )

        step = self.state["step"] + 1.0
        self.state["step"] = step
        bc1 = 1.0 - mx.power(self.beta1, step)
        bc2 = 1.0 - mx.power(self.beta2, step)

        wd = self.weight_decay
        mu = self.momentum
        b1, b2, eps = self.beta1, self.beta2, self.eps
        decay_factor = 1.0 - lr_arr * wd

        updated_params: list[tuple[str, mx.array]] = []
        muon_state = self.state["muon"]
        adamw_state = self.state["adamw"]

        for key, param in flat_params:
            g = flat_grads.get(key)
            if g is None:
                updated_params.append((key, param))
                continue
            g = g.astype(mx.float32) * clip_coef

            if key in self.muon_keys:
                buf = mu * muon_state[key] + g
                muon_state[key] = buf
                upd = g + mu * buf  # Nesterov momentum
                ortho = mlx_newton_schulz_5(upd, steps=self.ns_steps)
                rms_scale = 0.2 * math.sqrt(max(param.shape[0], param.shape[1]))
                new_p = param * decay_factor - (lr_arr * rms_scale) * ortho
            else:
                st = adamw_state[key]
                m = b1 * st["m"] + (1.0 - b1) * g
                v = b2 * st["v"] + (1.0 - b2) * (g * g)
                st["m"] = m
                st["v"] = v
                m_hat = m / bc1
                v_hat = v / bc2
                new_p = param * decay_factor - lr_arr * m_hat / (mx.sqrt(v_hat) + eps)

            updated_params.append((key, new_p.astype(param.dtype)))

        model.update(mlx_utils.tree_unflatten(updated_params))


class MlxInferenceRunner:
    """Dedicated compiled FP16/FP32 inference mirror bridging MLX GPU <-> Rust BatchedIsmcts."""

    _BATCH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024)

    @classmethod
    def _pad_to_bucket(
        cls, sp_f32: mx.array, gl_f32: mx.array
    ) -> tuple[mx.array, mx.array, int]:
        b = int(sp_f32.shape[0])
        for bucket in cls._BATCH_BUCKETS:
            if b <= bucket:
                if b == bucket:
                    return sp_f32, gl_f32, b
                pad_n = bucket - b
                sp_pad = mx.concatenate([sp_f32, mx.zeros((pad_n,) + sp_f32.shape[1:], dtype=sp_f32.dtype)], axis=0)
                gl_pad = mx.concatenate([gl_f32, mx.zeros((pad_n,) + gl_f32.shape[1:], dtype=gl_f32.dtype)], axis=0)
                return sp_pad, gl_pad, b
        return sp_f32, gl_f32, b

    def __init__(self, model_cfg: ModelConfig, use_fp16: bool = True) -> None:
        self.use_fp16 = use_fp16
        self.infer_dtype = mx.float16 if use_fp16 else mx.float32
        self.infer_model = MlxJunqiZeroNet(model_cfg)
        if use_fp16:
            self.infer_model.update(cast_mlx_params(self.infer_model.parameters(), mx.float16))
        mx.eval(self.infer_model.parameters())

        infer_dtype = self.infer_dtype
        infer_model = self.infer_model

        @partial(mx.compile, inputs=infer_model.state)
        def _compiled_forward(sp_f32: mx.array, gl_f32: mx.array) -> tuple[mx.array, mx.array]:
            logits, vals = infer_model(sp_f32.astype(infer_dtype), gl_f32.astype(infer_dtype))
            return logits.astype(mx.float32), vals.astype(mx.float32)

        self._forward_raw = _compiled_forward
        self._forward_by_k: dict[int, Any] = {}

    def _forward(self, sp_f32: mx.array, gl_f32: mx.array) -> tuple[mx.array, mx.array]:
        # Fixed batch buckets prevent @mx.compile from caching 256+ graphs & leaking tens of GB of Metal buffers.
        sp_in, gl_in, orig_b = self._pad_to_bucket(sp_f32, gl_f32)
        logits, vals = self._forward_raw(sp_in, gl_in)
        if orig_b < int(sp_in.shape[0]):
            return logits[:orig_b], vals[:orig_b]
        return logits, vals

    def forward_with_loops(self, sp_f32: mx.array, gl_f32: mx.array, num_loops: int | None = None) -> tuple[mx.array, mx.array]:
        if num_loops is None:
            return self._forward(sp_f32, gl_f32)
        k = int(num_loops)
        fn = self._forward_by_k.get(k)
        if fn is None:
            infer_dtype = self.infer_dtype
            infer_model = self.infer_model

            @partial(mx.compile, inputs=infer_model.state)
            def _compiled_forward_k(sp_in: mx.array, gl_in: mx.array) -> tuple[mx.array, mx.array]:
                logits, vals = infer_model(sp_in.astype(infer_dtype), gl_in.astype(infer_dtype), num_loops=k)
                return logits.astype(mx.float32), vals.astype(mx.float32)

            fn = _compiled_forward_k
            self._forward_by_k[k] = fn
        sp_in, gl_in, orig_b = self._pad_to_bucket(sp_f32, gl_f32)
        logits, vals = fn(sp_in, gl_in)
        if orig_b < int(sp_in.shape[0]):
            return logits[:orig_b], vals[:orig_b]
        return logits, vals

    def sync_from(self, train_model: MlxJunqiZeroNet) -> None:
        params = train_model.parameters()
        if self.use_fp16:
            params = cast_mlx_params(params, mx.float16)
        self.infer_model.update(params)
        mx.eval(self.infer_model.parameters())

    def _submit_wave(
        self, mcts: _core.BatchedIsmcts
    ) -> tuple[mx.array, mx.array] | None:
        batch_n, sp_bytes, gl_bytes = mcts.select_batch_bytes()
        if batch_n == 0:
            return None
        sp_np = np.frombuffer(sp_bytes, dtype=np.float32).reshape(batch_n, SPATIAL_CHANNELS, NODE_COUNT)
        gl_np = np.frombuffer(gl_bytes, dtype=np.float32).reshape(batch_n, GLOBAL_FEATURES)
        out = self._forward(mx.array(sp_np), mx.array(gl_np))
        mx.async_eval(*out)
        return out

    @staticmethod
    def _finish_wave(
        mcts: _core.BatchedIsmcts,
        pending: tuple[mx.array, mx.array] | None,
        add_dirichlet: bool,
    ) -> None:
        if pending is None:
            return
        logits_mx, vals_mx = pending
        mx.eval(logits_mx, vals_mx)
        mcts.apply_eval_batch_bytes(
            np.asarray(logits_mx, dtype=np.float32).tobytes(),
            np.asarray(vals_mx, dtype=np.float32).tobytes(),
            add_dirichlet=add_dirichlet,
            dirichlet_eps=0.25,
        )

    def run_batched_ismcts(
        self,
        engines: list[_core.GameEngine],
        determinizations: int,
        sims_per_det: int,
        c_puct: float,
        add_dirichlet: bool,
        seed: int,
    ) -> list[tuple[list[int], list[float], float]]:
        waves = sims_per_det + 1
        # Double-buffered async CPU/GPU pipeline: overlaps Rust MCTS with Metal GPU (~100% GPU utilization!)
        if len(engines) >= 16:
            half = len(engines) // 2
            m_a = _core.BatchedIsmcts(engines[:half], determinizations=determinizations, c_puct=c_puct, seed=seed * 2)
            m_b = _core.BatchedIsmcts(engines[half:], determinizations=determinizations, c_puct=c_puct, seed=seed * 2 + 1)

            pend_a = self._submit_wave(m_a)
            for step in range(waves):
                is_root = add_dirichlet and step == 0
                pend_b = self._submit_wave(m_b)
                self._finish_wave(m_a, pend_a, is_root)
                if step + 1 < waves:
                    pend_a = self._submit_wave(m_a)
                self._finish_wave(m_b, pend_b, is_root)

            return m_a.collect_policies() + m_b.collect_policies()

        mcts = _core.BatchedIsmcts(engines, determinizations=determinizations, c_puct=c_puct, seed=seed)
        for step in range(waves):
            pending = self._submit_wave(mcts)
            self._finish_wave(mcts, pending, add_dirichlet=(add_dirichlet and step == 0))
        return mcts.collect_policies()


def train_loop_mlx(cfg: TrainConfig) -> Path:
    run_path = Path(cfg.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    mx.random.seed(cfg.seed)

    model_cfg = ModelConfig(
        arch=cfg.arch,
        channels=cfg.channels,
        num_blocks=cfg.num_blocks,
        num_heads=cfg.num_heads,
    )

    start_iter = 0
    if cfg.resume:
        model, model_cfg, start_iter = load_pt_into_mlx(cfg.resume)
        print(f"[Junqi-Zero MLX] Resumed seamlessly from {cfg.resume} at iter {start_iter}")
    else:
        model = MlxJunqiZeroNet(model_cfg)
        mx.eval(model.parameters())

    optimizer = MlxHybridMuonAdamW(
        model,
        kind=cfg.optimizer,
        weight_decay=cfg.weight_decay,
    )
    opt_counts = optimizer.param_counts

    infer_runner = MlxInferenceRunner(model_cfg, use_fp16=cfg.fp16_selfplay)
    infer_tag = "FP16" if cfg.fp16_selfplay else "FP32"
    replay = ReplayBuffer(cfg.replay_capacity)
    pool = RollingSelfPlayPool(cfg, rng)

    # Compile the entire training step (forward + loss + backward + grad clip + Muon/AdamW)
    # Supports BF16 mixed-precision trunk with FP32 master weights, FP32 loss, and FP32 Muon/AdamW!
    entropy_coef = float(cfg.entropy_coef)
    use_bf16_train = bool(cfg.bf16_train)
    train_tag = "BF16+FP32master" if use_bf16_train else "FP32"

    def compute_loss_from_logits(
        logits: mx.array,
        pred_v: mx.array,
        pol_t: mx.array,
        legal_m: mx.array,
        val_t: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        logits32 = logits.astype(mx.float32)
        pred_v32 = pred_v.astype(mx.float32)
        masked_logits = mx.where(legal_m, logits32, mx.array(-1e9, dtype=mx.float32))
        log_probs = masked_logits - mx.logsumexp(masked_logits, axis=-1, keepdims=True)
        probs_pred = mx.exp(log_probs)
        pol_loss = -mx.mean(mx.sum(pol_t * log_probs, axis=-1))
        entropy = -mx.mean(mx.sum(probs_pred * mx.maximum(log_probs, -20.0), axis=-1))
        val_loss = mx.mean((pred_v32 - val_t) ** 2)
        total = pol_loss + val_loss - entropy_coef * entropy
        return total, (pol_loss, val_loss)

    compile_state = [model.state, optimizer.state]

    if use_bf16_train:
        def loss_fn_bf16(
            fp32_params: Any,
            sp_b: mx.array,
            gl_b: mx.array,
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
            model.update(cast_mlx_params(fp32_params, mx.bfloat16))
            logits, pred_v = model(sp_b.astype(mx.bfloat16), gl_b.astype(mx.bfloat16))
            return compute_loss_from_logits(logits, pred_v, pol_t, legal_m, val_t)

        vg_bf16 = mx.value_and_grad(loss_fn_bf16, argnums=0)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def compiled_train_step(
            sp_b: mx.array,
            gl_b: mx.array,
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
            lr_arr: mx.array,
        ) -> tuple[mx.array, mx.array]:
            fp32_params = model.trainable_parameters()
            (_total, (pol_loss, val_loss)), grads = vg_bf16(fp32_params, sp_b, gl_b, pol_t, legal_m, val_t)
            model.update(fp32_params)
            optimizer.apply_gradients(grads, model, lr_arr)
            return pol_loss, val_loss
    else:
        def loss_fn_fp32(
            model_ref: MlxJunqiZeroNet,
            sp_b: mx.array,
            gl_b: mx.array,
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
            logits, pred_v = model_ref(sp_b, gl_b)
            return compute_loss_from_logits(logits, pred_v, pol_t, legal_m, val_t)

        loss_and_grad_fn = nn.value_and_grad(model, loss_fn_fp32)

        @partial(mx.compile, inputs=compile_state, outputs=compile_state)
        def compiled_train_step(
            sp_b: mx.array,
            gl_b: mx.array,
            pol_t: mx.array,
            legal_m: mx.array,
            val_t: mx.array,
            lr_arr: mx.array,
        ) -> tuple[mx.array, mx.array]:
            (_total, (pol_loss, val_loss)), grads = loss_and_grad_fn(model, sp_b, gl_b, pol_t, legal_m, val_t)
            optimizer.apply_gradients(grads, model, lr_arr)
            return pol_loss, val_loss

    print(
        f"[Junqi-Zero MLX] Arch={model_cfg.arch} | Opt={cfg.optimizer} "
        f"(muon={opt_counts['muon_params']:,}, adamw={opt_counts['adamw_params']:,}) | "
        f"Device={mx.default_device()} ({infer_tag} async-2buf selfplay, {train_tag} train) | "
        f"Params={count_mlx_parameters(model):,} | "
        f"Slots={cfg.parallel_games} x {cfg.determinizations} det x {cfg.sims_per_det} sims"
    )

    with (run_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    latest_ckpt = run_path / "latest.pt"
    total_target_iters = start_iter + cfg.iterations
    warmup_iters = max(1, min(20, cfg.iterations // 20))

    def compute_lr(iter_idx: int) -> float:
        rel = iter_idx - start_iter
        if rel <= warmup_iters and cfg.iterations >= 10:
            return cfg.lr * (0.2 + 0.8 * (rel / warmup_iters))
        progress = min(1.0, max(0.0, (rel - warmup_iters) / max(1, cfg.iterations - warmup_iters)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    def mcts_callback(engines: list[_core.GameEngine], wave_seed: int) -> list[tuple[list[int], list[float], float]]:
        return infer_runner.run_batched_ismcts(
            engines=engines,
            determinizations=cfg.determinizations,
            sims_per_det=cfg.sims_per_det,
            c_puct=cfg.c_puct,
            add_dirichlet=True,
            seed=wave_seed,
        )

    run_start = time.perf_counter()
    total_done_games = 0

    for it in range(start_iter + 1, total_target_iters + 1):
        cur_lr = compute_lr(it)
        lr_arr = mx.array(cur_lr, dtype=mx.float32)
        infer_runner.sync_from(model)

        t0 = time.perf_counter()
        samples, sp_stats = pool.collect_games(
            infer_model=None,
            device=None,
            target_games=cfg.parallel_games,
            mcts_fn=mcts_callback,
        )
        for s in samples:
            replay.add(*s)
        total_done_games += int(sp_stats["games"])
        sp_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        pol_loss_sum = 0.0
        val_loss_sum = 0.0
        steps_run = 0

        if len(replay) >= min(cfg.batch_size, 32):
            eff_bs = min(cfg.batch_size, len(replay))
            eff_steps = min(cfg.train_steps_per_iter, max(4, len(replay) // max(1, eff_bs)))
            for _ in range(eff_steps):
                sp_np, gl_np, pol_np, legal_np, val_np = replay.sample_batch_numpy(eff_bs, rng)
                p_loss, v_loss = compiled_train_step(
                    mx.array(sp_np),
                    mx.array(gl_np),
                    mx.array(pol_np),
                    mx.array(legal_np),
                    mx.array(val_np),
                    lr_arr,
                )
                mx.eval(p_loss, v_loss, model.state, optimizer.state)
                pol_loss_sum += float(p_loss.item())
                val_loss_sum += float(v_loss.item())
                steps_run += 1

        tr_sec = time.perf_counter() - t1
        avg_pl = pol_loss_sum / max(1, steps_run)
        avg_vl = val_loss_sum / max(1, steps_run)
        elapsed_h = (time.perf_counter() - run_start) / 3600.0
        games_per_h = total_done_games / max(1e-6, elapsed_h)

        print(
            f"[Iter {it:04d}/{total_target_iters:04d}] selfplay={sp_sec:.2f}s ({int(sp_stats['samples'])} pos, "
            f"avg_len={sp_stats['avg_steps']:.1f}, W/L/D={int(sp_stats['p0_wins'])}/{int(sp_stats['p1_wins'])}/{int(sp_stats['draws'])} "
            f"Win[f={int(sp_stats['win_flag'])},nm={int(sp_stats['win_no_mov'])},st={int(sp_stats['win_stale'])}] "
            f"Draw[r={int(sp_stats['draw_rep'])},nc={int(sp_stats['draw_no_cap'])},sc={int(sp_stats['draw_step_cap'])},m={int(sp_stats['draw_mutual'])}], "
            f"|z|={sp_stats['avg_abs_z']:.2f}) | train={tr_sec:.2f}s | lr={cur_lr:.2e} | "
            f"pol={avg_pl:.4f} val={avg_vl:.4f} | buf={len(replay)} | {games_per_h:.0f} games/h"
        )

        save_mlx_as_pt(model, model_cfg, it, latest_ckpt)
        if it % 10 == 0:
            save_mlx_as_pt(model, model_cfg, it, run_path / f"ckpt_{it:04d}.pt")

        if not math.isfinite(avg_pl) or not math.isfinite(avg_vl):
            raise RuntimeError("NaN/Inf loss detected during MLX training!")

    return latest_ckpt


def main() -> None:
    cfg = parse_args()
    cfg.device = "mlx"
    train_loop_mlx(cfg)


if __name__ == "__main__":
    main()
