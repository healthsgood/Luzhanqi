"""Unit tests for ``nano_ml.bucketing``."""

from __future__ import annotations

import numpy as np
import pytest

from nano_ml.bucketing import BucketSpec, assign_buckets, build_bucket_index_lists, iter_bucket_batches


def test_assign_buckets_tightest_fit_2d() -> None:
    spec = BucketSpec(((24, 16), (32, 32), (48, 48), (64, 96)))
    lens = np.array(
        [
            [0, 1],
            [24, 16],
            [25, 4],   # H > 24 -> (32, 32)
            [10, 17],  # M > 16 -> (32, 32)
            [33, 30],  # (48, 48)
            [40, 60],  # M > 48 -> (64, 96)
            [64, 96],
        ],
        dtype=np.int32,
    )
    bids = assign_buckets(lens, spec)
    assert bids.tolist() == [0, 0, 1, 1, 2, 3, 3]


def test_assign_buckets_1d_and_unsorted_caps() -> None:
    spec = BucketSpec(((64,), (16,), (32,)))
    bids = assign_buckets(np.array([5, 16, 17, 32, 50]), spec)
    # Tightest fitting indices in spec.caps order: 16->1, 32->2, 64->0
    assert bids.tolist() == [1, 1, 2, 2, 0]


def test_iter_bucket_batches_covers_all_samples_and_is_deterministic() -> None:
    spec = BucketSpec(((24, 16), (64, 96)))
    rng_data = np.random.default_rng(1)
    lens = np.stack([rng_data.integers(1, 65, size=200), rng_data.integers(1, 97, size=200)], axis=1)
    lists = build_bucket_index_lists(lens, spec)

    b1 = list(iter_bucket_batches(lists, spec, batch_size=16, rng=np.random.default_rng(42), drop_last=False))
    b2 = list(iter_bucket_batches(lists, spec, batch_size=16, rng=np.random.default_rng(42), drop_last=False))

    assert len(b1) == len(b2)
    seen = []
    for (bi1, cap1, idxs1), (bi2, cap2, idxs2) in zip(b1, b2):
        assert bi1 == bi2 and cap1 == cap2
        assert np.array_equal(idxs1, idxs2)
        # Every sample fits inside its assigned bucket cap.
        assert np.all(lens[idxs1, 0] <= cap1[0]) and np.all(lens[idxs1, 1] <= cap1[1])
        seen.extend(idxs1.tolist())
    assert sorted(seen) == list(range(200))


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        BucketSpec(())
    with pytest.raises(ValueError):
        BucketSpec(((16, 8), (32,)))
    with pytest.raises(ValueError):
        spec = BucketSpec(((16, 8),))
        list(iter_bucket_batches([np.arange(10)], spec, batch_size=0, rng=np.random.default_rng(0)))
