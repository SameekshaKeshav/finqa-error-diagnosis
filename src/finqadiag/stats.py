"""Small paired-comparison statistics for two systems evaluated on the same questions (own code).

Both helpers take per-question correctness vectors of equal length, in the same order.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple


def paired_counts(a: Sequence[bool], b: Sequence[bool]) -> Tuple[int, int]:
    """(fixed, broke): questions system ``a`` gets right and ``b`` wrong, and the reverse."""
    assert len(a) == len(b)
    fixed = sum(1 for x, y in zip(a, b) if x and not y)
    broke = sum(1 for x, y in zip(a, b) if y and not x)
    return fixed, broke


def mcnemar_exact(fixed: int, broke: int) -> float:
    """Two-sided exact McNemar p-value (binomial test, p=0.5, on the discordant pairs)."""
    n = fixed + broke
    if n == 0:
        return 1.0
    k = min(fixed, broke)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(a: Sequence[bool], b: Sequence[bool], n_boot: int = 2000, seed: int = 0,
                        level: float = 0.95) -> Tuple[float, float, float]:
    """(mean(a) - mean(b), lower, upper) with a percentile bootstrap over questions."""
    import numpy as np
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)
