"""Robustness of a correlation measured on very few points.

The bench validation of the synthesized templates has twelve points. A Spearman rho on twelve
points carries a parametric p-value that assumes more than twelve points can support, so the
manuscripts report it beside two resampling answers to the same question:

  * a bootstrap percentile interval, which says how far the estimate moves when the twelve
    points are resampled, and
  * a permutation null, which says how often a correlation this strong appears when the
    pairing between x and y is destroyed.

Both are reported because they answer different questions and, for this dataset, they do not
agree comfortably: the permutation p is small while the bootstrap interval reaches below zero.
That disagreement is the honest summary of twelve points and is kept, not resolved.

Seeded with ``numpy.random.default_rng(seed)``. The bootstrap is drawn first and the
permutation null second from the same generator, so results are reproducible only when both
are taken from one call to :func:`correlation_robustness`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats

__all__ = ["CorrelationRobustness", "correlation_robustness"]


@dataclass(frozen=True)
class CorrelationRobustness:
    """Everything the supplementary robustness panel reports, computed in one place."""

    n: int
    rho: float
    p_parametric: float
    ci_low: float
    ci_high: float
    ci_includes_zero: bool
    p_perm_one_sided: float
    p_perm_two_sided: float
    n_bootstrap_kept: int
    n_bootstrap_requested: int
    n_permutations: int
    seed: int

    def as_dict(self) -> dict:
        return asdict(self)


def correlation_robustness(
    x,
    y,
    n_bootstrap: int = 10000,
    n_permutations: int = 10000,
    seed: int = 0,
    min_unique: int = 3,
) -> CorrelationRobustness:
    """Spearman rho for ``x`` against ``y``, with a bootstrap interval and a permutation null.

    Parameters
    ----------
    x, y
        Paired observations. Both must be one-dimensional and the same length.
    n_bootstrap
        Resamples drawn with replacement. A resample that leaves fewer than ``min_unique``
        distinct values on either axis cannot produce a defined rank correlation and is
        skipped; the number kept is reported rather than silently absorbed.
    n_permutations
        Permutations of ``y`` against a fixed ``x``.
    seed
        Passed to ``numpy.random.default_rng``.
    min_unique
        Fewest distinct values a resample must leave on each axis to be usable.

    Returns
    -------
    CorrelationRobustness

    Notes
    -----
    Permutation p-values use the add-one estimator, ``(hits + 1) / (n + 1)``. It cannot return
    zero, which is the point: with ``n_permutations`` draws no evidence beyond ``1 / (n + 1)``
    is available, and reporting ``p = 0`` would claim more than was measured.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x.size != y.size:
        raise ValueError("x and y must be the same length, got %d and %d" % (x.size, y.size))
    if x.size < 3:
        raise ValueError("a rank correlation needs at least 3 points, got %d" % x.size)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite; filter missing values before calling")

    n = int(x.size)
    rng = np.random.default_rng(seed)
    rho, p_par = stats.spearmanr(x, y)

    boot = []
    for _ in range(n_bootstrap):
        i = rng.integers(0, n, n)
        if len(np.unique(x[i])) < min_unique or len(np.unique(y[i])) < min_unique:
            continue
        boot.append(stats.spearmanr(x[i], y[i]).statistic)
    if not boot:
        raise ValueError("every bootstrap resample was degenerate; the data are too tied")
    boot_arr = np.asarray(boot, dtype=float)
    lo, hi = np.percentile(boot_arr, [2.5, 97.5])

    null = np.array(
        [stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(n_permutations)]
    )
    p_one = (np.sum(null >= rho) + 1) / (n_permutations + 1)
    p_two = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_permutations + 1)

    return CorrelationRobustness(
        n=n,
        rho=float(rho),
        p_parametric=float(p_par),
        ci_low=float(lo),
        ci_high=float(hi),
        ci_includes_zero=bool(lo < 0 < hi),
        p_perm_one_sided=float(p_one),
        p_perm_two_sided=float(p_two),
        n_bootstrap_kept=int(boot_arr.size),
        n_bootstrap_requested=int(n_bootstrap),
        n_permutations=int(n_permutations),
        seed=int(seed),
    )
