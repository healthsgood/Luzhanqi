"""Strict numerical parity, checkpoint round-trip, Muon, and end-to-end tests for Apple MLX backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from junqi_zero.export_onnx import export_checkpoint_to_onnx
from junqi_zero.mlx_model import (
    MlxJunqiZeroNet,
    count_mlx_parameters,
    load_pt_into_mlx,
    mlx_model_to_torch_state_dict,
    save_mlx_as_pt,
    torch_state_dict_to_mlx,
)
from junqi_zero.mlx_train import (
    MlxHybridMuonAdamW,
    mlx_newton_schulz_5,
    train_loop_mlx,
)
from junqi_zero.model import GLOBAL_FEATURES, JunqiZeroNet, ModelConfig, ROWS, COLS, SPATIAL_CHANNELS, count_parameters
from junqi_zero.optim import build_optimizer
from junqi_zero.train import TrainConfig


@pytest.mark.parametrize("num_blocks", [6, 8])
def test_pytorch_mlx_transformer_numerical_parity(num_blocks: int) -> None:
    torch.manual_seed(42 + num_blocks)
    cfg = ModelConfig(arch="transformer", channels=128, num_blocks=num_blocks, num_heads=8)
    pt_model = JunqiZeroNet(cfg).eval()
    mlx_model = MlxJunqiZeroNet(cfg)

    assert count_mlx_parameters(mlx_model) == count_parameters(pt_model)

    torch_state_dict_to_mlx(mlx_model, pt_model.state_dict())

    rng = np.random.default_rng(123)
    sp_np = rng.normal(size=(4, SPATIAL_CHANNELS, ROWS, COLS)).astype(np.float32)
    gl_np = rng.normal(size=(4, GLOBAL_FEATURES)).astype(np.float32)

    with torch.no_grad():
        pt_pol, pt_val = pt_model(torch.from_numpy(sp_np), torch.from_numpy(gl_np))

    mlx_pol, mlx_val = mlx_model(mx.array(sp_np), mx.array(gl_np))
    mx.eval(mlx_pol, mlx_val)

    pol_diff = float(np.max(np.abs(pt_pol.numpy() - np.asarray(mlx_pol, dtype=np.float32))))
    val_diff = float(np.max(np.abs(pt_val.numpy() - np.asarray(mlx_val, dtype=np.float32))))
    assert pol_diff < 1e-4, f"Policy max diff too large: {pol_diff}"
    assert val_diff < 1e-4, f"Value max diff too large: {val_diff}"

    # Verify 3D (B, 34, 60) fast path matches 4D (B, 34, 12, 5) path identically
    mlx_pol_3d, mlx_val_3d = mlx_model(mx.array(sp_np.reshape(4, SPATIAL_CHANNELS, 60)), mx.array(gl_np))
    mx.eval(mlx_pol_3d, mlx_val_3d)
    assert float(np.max(np.abs(np.asarray(mlx_pol) - np.asarray(mlx_pol_3d)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(mlx_val) - np.asarray(mlx_val_3d)))) < 1e-6


def test_mlx_checkpoint_roundtrip_and_onnx_export(tmp_path: Path) -> None:
    cfg = ModelConfig(arch="transformer", channels=64, num_blocks=2, num_heads=4)
    mlx_model = MlxJunqiZeroNet(cfg)
    mx.eval(mlx_model.parameters())

    ckpt_path = tmp_path / "mlx_saved.pt"
    save_mlx_as_pt(mlx_model, cfg, iteration=7, target=ckpt_path)

    # 1. Reload into MLX
    reloaded_mlx, reloaded_cfg, reloaded_iter = load_pt_into_mlx(ckpt_path)
    assert reloaded_iter == 7
    assert reloaded_cfg == cfg

    # 2. Reload into PyTorch
    pt_model = JunqiZeroNet(cfg).eval()
    pt_model.load_state_dict(mlx_model_to_torch_state_dict(mlx_model))

    rng = np.random.default_rng(7)
    sp = rng.normal(size=(2, SPATIAL_CHANNELS, ROWS, COLS)).astype(np.float32)
    gl = rng.normal(size=(2, GLOBAL_FEATURES)).astype(np.float32)
    with torch.no_grad():
        p_pt, v_pt = pt_model(torch.from_numpy(sp), torch.from_numpy(gl))
    p_mx, v_mx = reloaded_mlx(mx.array(sp), mx.array(gl))
    mx.eval(p_mx, v_mx)

    assert float(np.max(np.abs(p_pt.numpy() - np.asarray(p_mx, dtype=np.float32)))) < 1e-4
    assert float(np.max(np.abs(v_pt.numpy() - np.asarray(v_mx, dtype=np.float32)))) < 1e-4

    # 3. Export MLX-produced .pt directly to FP16 ONNX
    onnx_path = tmp_path / "mlx_fp16.onnx"
    export_checkpoint_to_onnx(ckpt_path, onnx_path, fp16=True)
    onnx.checker.check_model(onnx.load(str(onnx_path)))


def test_mlx_muon_partition_and_newton_schulz() -> None:
    cfg = ModelConfig(arch="transformer", channels=128, num_blocks=6, num_heads=8)
    pt_model = JunqiZeroNet(cfg)
    _, pt_counts = build_optimizer(pt_model, kind="muon")

    mlx_model = MlxJunqiZeroNet(cfg)
    mx.eval(mlx_model.parameters())
    mlx_opt = MlxHybridMuonAdamW(mlx_model, kind="muon")

    assert mlx_opt.param_counts == pt_counts

    # Verify Newton-Schulz orthogonalizes singular values cleanly
    g = mx.random.normal((64, 128))
    ortho = mlx_newton_schulz_5(g, steps=5)
    mx.eval(ortho)
    svals = np.linalg.svd(np.asarray(ortho, dtype=np.float32), compute_uv=False)
    assert float(svals.min()) > 0.50
    assert float(svals.max()) < 1.35


def test_mlx_train_loop_and_pytorch_resume(tmp_path: Path) -> None:
    # Create an initial PyTorch checkpoint and seamlessly resume it inside MLX!
    cfg_m = ModelConfig(arch="transformer", channels=64, num_blocks=2, num_heads=4)
    pt_init = JunqiZeroNet(cfg_m)
    pt_ckpt = tmp_path / "pt_seed.pt"
    torch.save(
        {
            "iteration": 3,
            "model_config": {
                "arch": cfg_m.arch,
                "channels": cfg_m.channels,
                "num_blocks": cfg_m.num_blocks,
                "num_heads": cfg_m.num_heads,
                "ffn_mult": cfg_m.ffn_mult,
                "policy_embed_dim": cfg_m.policy_embed_dim,
                "global_hidden": cfg_m.global_hidden,
            },
            "model": pt_init.state_dict(),
        },
        pt_ckpt,
    )

    run_dir = tmp_path / "mlx_run"
    tcfg = TrainConfig(
        run_dir=str(run_dir),
        device="mlx",
        iterations=2,
        parallel_games=4,
        determinizations=1,
        sims_per_det=4,
        max_total_steps=60,
        batch_size=32,
        train_steps_per_iter=4,
        channels=64,
        num_blocks=2,
        num_heads=4,
        resume=str(pt_ckpt),
    )
    out_ckpt = train_loop_mlx(tcfg)
    assert out_ckpt.exists()
    loaded = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert loaded["iteration"] == 5
    assert loaded["backend"] == "mlx"
    # Verify master weights stayed strictly float32 and actually updated from seed!
    seed_sd = pt_init.state_dict()
    max_delta = max(
        float((loaded["model"][k] - seed_sd[k]).abs().max().item())
        for k in seed_sd
    )
    assert max_delta > 1e-5, f"Weights did not update under BF16+FP32master training! max_delta={max_delta}"
    for k, v in loaded["model"].items():
        assert v.dtype == torch.float32, f"Expected float32 master weight for {k}, got {v.dtype}"
        assert torch.isfinite(v).all(), f"Non-finite weight in {k}"


def test_mlx_double_buffered_async_ismcts_parity() -> None:
    from junqi_zero import _core
    from junqi_zero.mlx_train import MlxInferenceRunner

    cfg = ModelConfig(arch="transformer", channels=64, num_blocks=2, num_heads=4)
    runner = MlxInferenceRunner(cfg, use_fp16=True)
    engines = [_core.GameEngine.new_sampled_rules(seed=900 + i, max_total_steps=120) for i in range(16)]
    policies = runner.run_batched_ismcts(
        engines, determinizations=2, sims_per_det=4, c_puct=1.5, add_dirichlet=True, seed=77
    )
    assert len(policies) == 16
    for acts, probs, root_v in policies:
        assert len(acts) > 0
        assert abs(sum(probs) - 1.0) < 1e-4
        assert -1.01 <= root_v <= 1.01


def test_mlx_eval_arena_and_draw_breakdown(tmp_path: Path) -> None:
    from junqi_zero.eval_arena import build_mcts_runner, pit_runners, resolve_arena_device

    cfg = ModelConfig(arch="transformer", channels=64, num_blocks=2, num_heads=4)
    m_a = MlxJunqiZeroNet(cfg)
    m_b = MlxJunqiZeroNet(cfg)
    mx.eval(m_a.parameters(), m_b.parameters())

    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    save_mlx_as_pt(m_a, cfg, iteration=1, target=ckpt_a)
    save_mlx_as_pt(m_b, cfg, iteration=2, target=ckpt_b)

    assert resolve_arena_device("auto", str(ckpt_a), str(ckpt_b)) == "mlx"
    runner_a, tag = build_mcts_runner(str(ckpt_a), "mlx")
    runner_b, _ = build_mcts_runner(str(ckpt_b), "mlx")
    assert "mlx" in tag

    # Verify pure 0-search, ISMCTS, and ASYMMETRIC (cand=0-search vs base=2-sim ISMCTS) modes + win/draw breakdown
    for c_s, b_s in ((0, 0), (2, 2), (0, 2)):
        res = pit_runners(
            runner_a,
            runner_b,
            pairs=2,
            determinizations=1,
            sims_per_det=0,
            cand_dets=1,
            cand_sims=c_s,
            base_dets=1,
            base_sims=b_s,
            max_total_steps=80,
            verbose=False,
        )
        assert int(res["finished"]) == 4
        wins_total = int(res["a_wins"] + res["b_wins"])
        assert wins_total + int(res["draws"]) == 4
        assert int(res["win_flag"] + res["win_no_mov"] + res["win_stale"]) == wins_total
        assert int(res["draw_rep"] + res["draw_no_cap"] + res["draw_step_cap"] + res["draw_mutual"]) == int(res["draws"])


def test_mlx_sft_warmstart_end_to_end(tmp_path: Path) -> None:
    from junqi_zero.mlx_sft import SftConfig, run_sft_warmstart

    out_ckpt = run_sft_warmstart(
        SftConfig(
            out=str(tmp_path / "sft_init.pt"),
            games=20,
            epochs=2,
            batch_size=64,
            channels=64,
            num_blocks=2,
            num_heads=4,
            max_total_steps=200,
        )
    )
    assert out_ckpt.exists()
    loaded = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert loaded["iteration"] == 0
    assert loaded["sft_games"] == 20



