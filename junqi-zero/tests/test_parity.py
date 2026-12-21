"""End-to-end verification tests for Junqi-Zero (Rust engine + Transformer/Hybrid/ResNet + ISMCTS + ONNX export)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from junqi_zero import JunqiZeroNet, ModelConfig, _core, build_optimizer
from junqi_zero.export_onnx import export_checkpoint_to_onnx
from junqi_zero.model import build_junqi_relation_matrix
from junqi_zero.optim import newton_schulz_5
from junqi_zero.train import TrainConfig, run_batched_ismcts, train_loop


def test_muon_newton_schulz_orthogonalization_and_hybrid_split() -> None:
    torch.manual_seed(0)
    g = torch.randn(32, 64)
    ortho = newton_schulz_5(g, steps=5)
    assert ortho.shape == g.shape
    assert torch.isfinite(ortho).all()
    # Keller Jordan's quintic NS(5) compresses singular values tightly into ~[0.65, 1.15]
    svals = torch.linalg.svdvals(ortho.float())
    assert svals.min().item() > 0.6
    assert svals.max().item() < 1.25

    model = JunqiZeroNet(ModelConfig(arch="transformer", channels=64, num_blocks=2, num_heads=4))
    opt, counts = build_optimizer(model, kind="muon", lr=1e-3)
    assert counts["muon_params"] > counts["adamw_params"]
    assert len(opt.optimizers) == 2


def test_rust_engine_and_zero_cheating_observation() -> None:
    rules = _core.RulesConfig(
        mine_is_smallest=True,
        flag_is_smallest=False,
        hq_allow_attack=True,
        draw_70_enabled=True,
        max_total_steps=300,
    )
    eng = _core.GameEngine(rules=rules, seed=42)
    assert not eng.is_over
    acts = eng.legal_actions()
    assert len(acts) == 50  # 50 face-down pieces, 10 empty camps

    sp, gl = eng.encode_observation(sym=0)
    assert len(sp) == _core.SPATIAL_CHANNELS * _core.NODE_COUNT
    assert len(gl) == _core.GLOBAL_FEATURES
    assert gl[1] == 1.0  # mine_is_smallest
    assert gl[2] == 0.0  # flag_is_smallest
    assert gl[3] == 1.0  # hq_allow_attack
    assert gl[4] == 1.0  # draw_70_enabled

    assert eng.apply_action(acts[0])
    assert eng.total_steps == 1


def test_graph_relation_matrix_matches_junqi_topology_and_4x_symmetry() -> None:
    rel = build_junqi_relation_matrix()
    assert rel.shape == (60, 60)

    def idx(r: int, c: int) -> int:
        return r * 5 + c

    # Self
    assert rel[0, 0].item() == 0
    # Mountain blocked: (5,1)-(6,1) and (5,3)-(6,3) -> relation 5!
    assert rel[idx(5, 1), idx(6, 1)].item() == 5
    assert rel[idx(5, 3), idx(6, 3)].item() == 5
    # Mountain railway crossing: (5,0)-(6,0) and (5,2)-(6,2) -> direct rail relation 2!
    assert rel[idx(5, 0), idx(6, 0)].item() == 2
    assert rel[idx(5, 2), idx(6, 2)].item() == 2
    # Long straight railway line: (1,0) to (10,0) -> straight rail relation 3!
    assert rel[idx(1, 0), idx(10, 0)].item() == 3
    # Non-collinear railway pair (engineer turn): (1,0) to (5,2) -> relation 4!
    assert rel[idx(1, 0), idx(5, 2)].item() == 4
    # Camp diagonal road: (2,1) to (1,0) -> direct road relation 1!
    assert rel[idx(2, 1), idx(1, 0)].item() == 1

    # Verify exact invariance under ALL 4 board symmetries!
    for sym in range(4):
        for a in range(60):
            sa = _core.GameEngine.sym_action(a * 60 + a, sym) // 60
            for b in range(60):
                sb = _core.GameEngine.sym_action(b * 60 + b, sym) // 60
                assert rel[a, b].item() == rel[sa, sb].item()


@pytest.mark.parametrize("arch", ["transformer", "hybrid", "resnet"])
def test_all_architectures_forward_and_batched_ismcts(arch: str) -> None:
    model = JunqiZeroNet(ModelConfig(arch=arch, channels=32, num_blocks=2, num_heads=4)).eval()
    engines = [_core.GameEngine.new_sampled_rules(seed=100 + i, max_total_steps=200) for i in range(4)]

    policies = run_batched_ismcts(
        model=model,
        engines=engines,
        device=torch.device("cpu"),
        determinizations=2,
        sims_per_det=6,
        c_puct=1.5,
        add_dirichlet=True,
        seed=555,
    )
    assert len(policies) == 4
    for eng, (acts, probs, root_v) in zip(engines, policies):
        legal = set(eng.legal_actions())
        assert len(acts) > 0
        assert set(acts) == legal
        assert abs(sum(probs) - 1.0) < 1e-4
        assert -1.0 <= root_v <= 1.0


@pytest.mark.parametrize("arch", ["transformer", "hybrid"])
def test_mini_training_and_onnx_export(tmp_path: Path, arch: str) -> None:
    cfg = TrainConfig(
        run_dir=str(tmp_path / f"run_{arch}"),
        device="cpu",
        iterations=1,
        parallel_games=2,
        determinizations=2,
        sims_per_det=4,
        max_total_steps=80,
        batch_size=16,
        train_steps_per_iter=2,
        arch=arch,
        channels=32,
        num_blocks=2,
        num_heads=4,
        seed=77,
    )
    ckpt = train_loop(cfg)
    assert ckpt.exists()

    onnx_fp32 = export_checkpoint_to_onnx(ckpt, tmp_path / f"junqi_{arch}_fp32.onnx", fp16=False)
    onnx_fp16 = export_checkpoint_to_onnx(ckpt, tmp_path / f"junqi_{arch}_fp16.onnx", fp16=True)
    assert onnx_fp32.exists() and onnx_fp32.stat().st_size > 10_000
    assert onnx_fp16.exists() and onnx_fp16.stat().st_size < onnx_fp32.stat().st_size

    # Verify seamless --resume compatibility with saved checkpoints
    if arch == "transformer":
        resumed = train_loop(
            TrainConfig(
                run_dir=str(tmp_path / f"run_{arch}"),
                device="cpu",
                iterations=1,
                parallel_games=2,
                determinizations=2,
                sims_per_det=4,
                max_total_steps=80,
                batch_size=16,
                train_steps_per_iter=2,
                arch=arch,
                channels=32,
                num_blocks=2,
                num_heads=4,
                seed=78,
                resume=str(ckpt),
            )
        )
        assert resumed.exists()
        saved = torch.load(resumed, map_location="cpu", weights_only=False)
        assert saved["iteration"] == 2
