"""Statistics for the Stage 6 analysis (design doc section 5): exact cluster sign-flip test,
Holm, exact McNemar, Wilson interval, cluster bootstrap. Pure numpy/scipy, no I/O."""
import math

import numpy as np
from scipy.stats import binom

Z95 = 1.96          # same z as Stage 5 (metrics.wilson_interval, analyze_stage5.wilson)


def _half_sums(d: np.ndarray) -> np.ndarray:
    """All 2^len(d) values of sum(s_i d_i), s_i in {+1, -1}."""
    s = np.zeros(1)
    for x in d:
        s = np.concatenate([s + x, s - x])
    return s


def signflip_exact(d) -> float:
    """Exact two-sided cluster sign-flip test of H0: each cluster's difference is symmetric
    about 0. Statistic T = |sum_c d_c|; p = share of the 2^G sign patterns s with
    |sum_c s_c d_c| >= T. A cluster with d_c = 0 is unaffected by its sign, so it is left out
    (it doubles numerator and denominator alike). Counting is exact: the nonzero clusters are
    split in two halves, all 2^(m/2) half sums are enumerated and the pairs reaching T are
    counted with a sorted search (meet in the middle)."""
    d = np.asarray(d, dtype=float).ravel()
    scale = max(1.0, float(np.abs(d).sum()))
    tol = 1e-9 * scale
    d = d[np.abs(d) > tol]
    m = len(d)
    if m == 0:
        return 1.0
    t = abs(float(d.sum()))
    if t <= tol:
        return 1.0
    a = _half_sums(d[:m // 2])
    b = np.sort(_half_sums(d[m // 2:]))
    # pairs with a + b >= t, plus pairs with a + b <= -t (disjoint since t > 0)
    hi = len(b) - np.searchsorted(b, t - a - tol, side='left')
    lo = np.searchsorted(b, -t - a + tol, side='right')
    hits = int(hi.sum()) + int(lo.sum())
    return hits / float(2 ** m)


def holm(p) -> list:
    """Holm (1979) step-down adjusted p-values, monotone and capped at 1. NaN entries stay NaN
    and are not counted in the family."""
    p = [float(v) for v in p]
    idx = [i for i, v in enumerate(p) if not math.isnan(v)]
    out = [float('nan')] * len(p)
    order = sorted(idx, key=lambda i: p[i])
    k, run = len(order), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (k - j) * p[i]))
        out[i] = run
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant counts b and c:
    p = min(1, 2 P(X <= min(b, c))), X ~ Binomial(b + c, 1/2)."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * binom.cdf(min(b, c), n, 0.5)))


def wilson(k, n, z: float = Z95):
    """Wilson (1927) score interval (lo, hi) for k successes in n; (nan, nan) when n = 0."""
    k, n = int(k), int(n)
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def cluster_bootstrap_dist(stat_fn, clusters, B: int = 10000, seed: int = 0) -> np.ndarray:
    """B replicates of stat_fn(list of G clusters drawn with replacement). The draws are
    numpy default_rng(seed).integers(0, G, (B, G)), as in the Stage 5 analysis."""
    clusters = list(clusters)
    g = len(clusters)
    if g == 0:
        return np.full(int(B), np.nan)
    idx = np.random.default_rng(seed).integers(0, g, (int(B), g))
    return np.array([stat_fn([clusters[i] for i in row]) for row in idx], dtype=float)


def cluster_bootstrap(stat_fn, clusters, B: int = 10000, seed: int = 0, q=(2.5, 97.5)) -> tuple:
    """Percentile cluster bootstrap: the q-th percentiles (default 95% two-sided interval
    (lo, hi)) of cluster_bootstrap_dist. Replicates where stat_fn is NaN are ignored."""
    dist = cluster_bootstrap_dist(stat_fn, clusters, B, seed)
    if np.all(np.isnan(dist)):
        return tuple(float('nan') for _ in q)
    return tuple(float(v) for v in np.nanpercentile(dist, list(q)))
