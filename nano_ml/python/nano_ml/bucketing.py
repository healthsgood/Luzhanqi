"""Generic NumPy length-bucketing utilities for variable-length sequence training.

Groups samples of similar lengths into a small set of fixed-capacity ``(cap_0, cap_1, ...)`` buckets
so compiled graphs (``@mx.compile`` / ``torch.compile`` / XLA) only trace one shape per bucket instead
of padding every sample to the global maximum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class BucketSpec:
    """Ordered sequence of multi-dimensional capacity tuples, smallest-area first."""

    caps: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not self.caps:
            raise ValueError("BucketSpec.caps must be non-empty")
        ndim = len(self.caps[0])
        if ndim == 0 or any(len(c) != ndim for c in self.caps):
            raise ValueError("All bucket capacities must have the same non-zero rank")
        if any(v <= 0 for c in self.caps for v in c):
            raise ValueError("Bucket capacities must be positive integers")

    @property
    def max_caps(self) -> tuple[int, ...]:
        return tuple(max(c[d] for c in self.caps) for d in range(len(self.caps[0])))


def assign_buckets(lengths: np.ndarray, spec: BucketSpec) -> np.ndarray:
    """Assign each row of ``lengths (N, D)`` (or ``(N,)``) to the smallest fitting bucket index.

    Rows that exceed every bucket fall back to the bucket with the largest ``max`` capacity
    (caller should ensure ``spec.caps[-1]`` covers the dataset's maximum length, or check with
    ``strict`` in callers).
    """
    arr = np.asarray(lengths, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    if d != len(spec.caps[0]):
        raise ValueError(f"lengths has rank {d}, expected {len(spec.caps[0])}")

    # Sort buckets by volume ascending so the tightest fitting bucket wins.
    order = sorted(range(len(spec.caps)), key=lambda i: (int(np.prod(spec.caps[i])), spec.caps[i]))
    out = np.full(n, order[-1], dtype=np.int32)
    assigned = np.zeros(n, dtype=bool)
    for bi in order:
        cap = np.asarray(spec.caps[bi], dtype=np.int32)
        fits = (~assigned) & np.all(arr <= cap[None, :], axis=1)
        out[fits] = bi
        assigned |= fits
    return out


def build_bucket_index_lists(lengths: np.ndarray, spec: BucketSpec) -> list[np.ndarray]:
    """Pre-compute sample indices per bucket id (for O(1) per-epoch shuffling)."""
    bids = assign_buckets(lengths, spec)
    return [np.flatnonzero(bids == bi) for bi in range(len(spec.caps))]


def iter_bucket_batches(
    bucket_indices: list[np.ndarray],
    spec: BucketSpec,
    batch_size: int,
    rng: np.random.Generator,
    drop_last: bool = True,
) -> Iterator[tuple[int, tuple[int, ...], np.ndarray]]:
    """Yield shuffled ``(bucket_id, cap_tuple, sample_indices)`` mini-batches across all buckets.

    Each epoch shuffles samples within every bucket and interleaves the resulting batches in random
    order so gradient statistics remain well mixed across sequence lengths.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches: list[tuple[int, tuple[int, ...], np.ndarray]] = []
    for bi, idxs in enumerate(bucket_indices):
        if len(idxs) == 0:
            continue
        perm = idxs.copy()
        rng.shuffle(perm)
        cap = spec.caps[bi]
        for st in range(0, len(perm), batch_size):
            sl = perm[st : st + batch_size]
            if drop_last and len(sl) < batch_size:
                continue
            batches.append((bi, cap, sl))
    order = rng.permutation(len(batches))
    for k in order:
        yield batches[int(k)]
