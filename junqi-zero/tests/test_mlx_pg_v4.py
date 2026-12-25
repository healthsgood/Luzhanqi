"""CPU-only unit tests for upgraded `mlx_pg_v4` (3-tier league + zero-copy Rust `PgEnvBatch`).

Deliberately avoids launching Metal GPU kernels so it can run safely alongside active GPU training.
"""

from __future__ import annotations

import numpy as np

from junqi_zero.mlx_pg_v4 import (
    PGV4Config,
    ThreeTierOpponentPool,
    _TIER_MILESTONE,
    _TIER_RECENT,
    _TIER_SELF,
    _collect_rollout_v4,
)
from junqi_zero.model import ACTION_SPACE_V4, GLOBAL_FEATURES_V4, NODE_COUNT, SPATIAL_CHANNELS


class _FakeRunner:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.sync_count = 0
        self.seen_k: list[int] = []

    def sync_from(self, model: object) -> None:
        self.sync_count += 1
        self.tag = str(model)

    def forward_with_loops(self, sp, gl, num_loops: int):
        b = int(sp.shape[0])
        assert sp.shape == (b, SPATIAL_CHANNELS, NODE_COUNT)
        assert gl.shape == (b, GLOBAL_FEATURES_V4)
        self.seen_k.append(int(num_loops))
        # Lightweight constant zero logits/values (runs instantly without touching GPU compute queues)
        import mlx.core as mx

        return mx.zeros((b, ACTION_SPACE_V4), dtype=mx.float32), mx.zeros((b,), dtype=mx.float32)


def test_three_tier_opponent_pool_ratios_and_bounded_slots() -> None:
    cfg = PGV4Config(
        resume="dummy.pt",
        recent_pool_prob=0.30,
        milestone_pool_prob=0.20,
        recent_pool_size=3,
        snapshot_every=10,
        max_milestones=4,
        milestone_every=20,
        wildcard_prob=0.25,
    )
    anchor = _FakeRunner("anchor")
    pool = ThreeTierOpponentPool(anchor, cfg)
    loops = [1, 2, 3, 4, 6]
    rng = np.random.default_rng(42)

    # Before first snapshot: recent pool is empty, so its share falls back to milestones.
    tiers = [pool.sample_matchup(loops, rng)[0] for _ in range(1000)]
    assert tiers.count(_TIER_RECENT) == 0
    assert 440 <= tiers.count(_TIER_MILESTONE) <= 560

    # Populate snapshots up to iter=120 -> recent stays capped at 3 (in-place ring), milestones at 4 (anchor pinned).
    created = 0

    def factory():
        nonlocal created
        created += 1
        return _FakeRunner(f"r{created}")

    for it in range(1, 121):
        pool.maybe_update(it, f"iter_{it}", None, runner_factory=factory)

    assert len(pool.recent_runners) == 3
    assert len(pool.milestone_runners) == 4
    assert pool.milestone_runners[0] is anchor and anchor.tag == "anchor"
    assert [m.tag for m in pool.milestone_runners] == ["anchor", "iter_20", "iter_40", "iter_60"]
    # Recent ring holds the last 3 snapshots (100, 110, 120) reused strictly in-place (6 total runners created).
    assert sorted(r.tag for r in pool.recent_runners) == ["iter_100", "iter_110", "iter_120"]
    assert created == 6

    # Check steady-state 50% / 30% / 20% split + wildcard rate & K=min(loop_choices)
    counts = {_TIER_SELF: 0, _TIER_RECENT: 0, _TIER_MILESTONE: 0}
    wild_cnt = 0
    for _ in range(4000):
        tr, idx, k, is_wild = pool.sample_matchup(loops, rng)
        counts[tr] += 1
        if tr == _TIER_MILESTONE and is_wild:
            wild_cnt += 1
            assert k == 1
        if tr != _TIER_SELF:
            assert pool.get_runner(tr, idx) is not None
    assert 0.47 <= counts[_TIER_SELF] / 4000 <= 0.53
    assert 0.27 <= counts[_TIER_RECENT] / 4000 <= 0.33
    assert 0.17 <= counts[_TIER_MILESTONE] / 4000 <= 0.23
    assert 0.19 <= wild_cnt / counts[_TIER_MILESTONE] <= 0.31


def test_collect_rollout_v4_zero_copy_rust_batch_and_csr() -> None:
    cfg = PGV4Config(
        resume="dummy.pt",
        parallel_games=16,
        max_total_steps=120,
        recent_pool_prob=0.30,
        milestone_pool_prob=0.20,
        wildcard_prob=0.50,
    )
    anchor = _FakeRunner("anchor")
    recent = _FakeRunner("rec0")
    pool = ThreeTierOpponentPool(anchor, cfg)
    pool.recent_runners.append(recent)
    learner = _FakeRunner("learner")
    rng = np.random.default_rng(7)

    batch, stats = _collect_rollout_v4(learner, pool, cfg, [1, 2, 3, 4, 6], iter_seed=101, rng=rng)
    n = int(batch["act"].shape[0])
    assert n > 0 and stats["samples"] == float(n)
    assert batch["sp"].shape == (n, SPATIAL_CHANNELS, NODE_COUNT)
    assert batch["gl"].shape == (n, GLOBAL_FEATURES_V4)
    assert batch["leg_off"].shape == (n + 1,)
    assert batch["leg_act"].dtype == np.uint16
    assert int(batch["leg_off"][0]) == 0 and int(batch["leg_off"][-1]) == batch["leg_act"].shape[0]
    assert np.all(batch["leg_act"] < ACTION_SPACE_V4)
    assert np.all((batch["act"] >= 0) & (batch["act"] < ACTION_SPACE_V4))
    assert np.all(np.isfinite(batch["adv"])) and np.all(np.isfinite(batch["ret"]))
    assert np.all(np.isfinite(batch["old_lp"]))
    assert set(np.unique(batch["k"])).issubset({1, 2, 3, 4, 6})
    assert stats["games"] == 16.0
    # Verify tier counters are consistent
    assert stats["rec_w"] + stats["rec_l"] + stats["rec_d"] <= 16.0
    assert stats["mile_w"] + stats["mile_l"] + stats["mile_d"] <= 16.0
    assert stats["wild_games"] <= stats["mile_w"] + stats["mile_l"] + stats["mile_d"]

    # Also verify k_per_iter=1 mode: all learner samples share active_k=6 while wildcards stay at K=min=1.
    batch_k6, _ = _collect_rollout_v4(learner, pool, cfg, [1, 2, 3, 4, 6], iter_seed=202, rng=rng, active_k=6)
    assert set(np.unique(batch_k6["k"])) == {6}
    tr, _idx, ok, is_wild = pool.sample_matchup([1, 2, 3, 4, 6], rng, active_k=6)
    if tr != _TIER_SELF:
        assert ok == (1 if is_wild else 6)
