"""Smoke & numerical correctness tests for Pure 0-Search MLX PPO trainer (`mlx_pg.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mlx_core = pytest.importorskip("mlx.core")

from junqi_zero.mlx_model import MlxJunqiZeroNet, save_mlx_as_pt
from junqi_zero.mlx_pg import PGConfig, _compute_gae, pg_train_loop
from junqi_zero.model import ModelConfig


def test_compute_gae_terminal_credit() -> None:
    vals = [0.1, 0.2, 0.3]
    adv, ret = _compute_gae(vals, terminal_z=1.0, gamma=1.0, lam=1.0)
    assert np.allclose(ret, [1.0, 1.0, 1.0], atol=1e-6)
    assert np.allclose(adv, [0.9, 0.8, 0.7], atol=1e-6)

    adv0, ret0 = _compute_gae([0.0, 0.0], terminal_z=-0.35, gamma=1.0, lam=0.95)
    assert np.isclose(ret0[-1], -0.35, atol=1e-6)
    assert adv0[0] < 0.0 and adv0[1] < 0.0


def test_mlx_pg_end_to_end_tiny(tmp_path: Path) -> None:
    cfg_m = ModelConfig(arch="transformer", channels=32, num_blocks=2, num_heads=4)
    init_model = MlxJunqiZeroNet(cfg_m)
    mlx_core.eval(init_model.parameters())
    anchor_pt = tmp_path / "anchor.pt"
    save_mlx_as_pt(init_model, cfg_m, iteration=10, target=anchor_pt)

    run_dir = tmp_path / "pg_run"
    pg_cfg = PGConfig(
        resume=str(anchor_pt),
        run_dir=str(run_dir),
        iterations=2,
        parallel_games=8,
        max_total_steps=60,
        batch_size=32,
        ppo_epochs=1,
        max_steps_per_iter=4,
        lr=5e-5,
        kl_coef=0.05,
        entropy_coef=0.01,
        opp_pool_prob=0.5,
        snapshot_every=1,
        save_every=1,
        eval_every=2,
        eval_pairs=4,
        seed=42,
    )
    out_ckpt = pg_train_loop(pg_cfg)
    assert out_ckpt.exists()
    assert (run_dir / "ckpt_0001.pt").exists()
    assert (run_dir / "ckpt_0002.pt").exists()
    assert (run_dir / "pg_config.json").exists()
