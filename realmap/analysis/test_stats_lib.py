import itertools
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats_lib as S  # noqa: E402


def brute_signflip(d):
    """All 2^G sign patterns over every cluster, zeros included (a zero cluster's sign
    changes nothing, so it doubles numerator and denominator alike)."""
    d = np.asarray(d, float)
    t = abs(d.sum())
    hits = 0
    for signs in itertools.product((1.0, -1.0), repeat=len(d)):
        if abs(float(np.dot(signs, d))) >= t - 1e-9:
            hits += 1
    return hits / 2 ** len(d)


# ----------------------------------------------------------------- sign-flip (Review Focus 5)
@pytest.mark.parametrize('case', range(40))
def test_signflip_equals_brute_force_with_zeros(case):
    rng = np.random.default_rng(100 + case)
    g = int(rng.integers(1, 13))                       # G <= 12
    d = rng.integers(-3, 4, size=g)                    # many zero clusters
    assert S.signflip_exact(d) == pytest.approx(brute_signflip(d), abs=1e-12)


@pytest.mark.parametrize('m', [1, 2, 5, 9, 12, 17, 20])
def test_signflip_same_sign_clusters_gives_two_over_2m(m):
    d = np.r_[np.arange(1, m + 1) % 3 + 1, np.zeros(20 - m if m < 20 else 0)]   # m nonzero, rest 0
    assert S.signflip_exact(d) == pytest.approx(2.0 / 2 ** m, rel=1e-12)
    assert S.signflip_exact(-d) == pytest.approx(2.0 / 2 ** m, rel=1e-12)


def test_signflip_all_zero_and_empty_is_one():
    assert S.signflip_exact(np.zeros(20)) == 1.0
    assert S.signflip_exact(np.array([])) == 1.0


def test_signflip_balanced_sum_is_one():
    assert S.signflip_exact(np.array([2, -2, 1, -1])) == 1.0


def test_signflip_g20_matches_full_enumeration():
    rng = np.random.default_rng(7)
    d = rng.integers(-3, 4, size=20)
    # full vectorised enumeration over the nonzero clusters
    nz = d[d != 0].astype(float)
    m = len(nz)
    bits = ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(np.int8)
    sums = (np.where(bits == 1, -1.0, 1.0) * nz).sum(1)
    full = float((np.abs(sums) >= abs(nz.sum()) - 1e-9).mean())
    assert S.signflip_exact(d) == pytest.approx(full, abs=1e-12)


def test_signflip_one_cluster_against_many():
    # one large positive and five -1: |sum| = 5, patterns reaching |S| >= 5 counted exactly
    d = np.array([10, -1, -1, -1, -1, -1])
    assert S.signflip_exact(d) == pytest.approx(brute_signflip(d), abs=1e-12)


# ----------------------------------------------------------------- Holm
def test_holm_hand_values():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.2, 0.001, 0.5, 0.02]) == pytest.approx([0.4, 0.004, 0.5, 0.06])
    assert S.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])          # capped at 1
    assert S.holm([]) == []


def test_holm_nan_stays_nan_and_is_not_counted():
    out = S.holm([0.01, float('nan'), 0.04])
    assert out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.04)
    assert math.isnan(out[1])


# ----------------------------------------------------------------- McNemar
def test_mcnemar_exact_values():
    assert S.mcnemar_exact(9, 0) == pytest.approx(2 * 0.5 ** 9)
    assert S.mcnemar_exact(0, 9) == pytest.approx(2 * 0.5 ** 9)
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(3, 3) == 1.0
    # b=1, c=4: 2 * P(X <= 1 | n=5) = 2 * 6/32
    assert S.mcnemar_exact(1, 4) == pytest.approx(12 / 32)


# ----------------------------------------------------------------- Wilson
def test_wilson_values():
    lo, hi = S.wilson(0, 60)
    assert lo == 0.0
    assert hi == pytest.approx(0.0602, abs=5e-5)
    lo, hi = S.wilson(30, 60)
    assert lo == pytest.approx(1 - hi)
    lo, hi = S.wilson(60, 60)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(1 - 0.0602, abs=5e-5)
    assert all(math.isnan(v) for v in S.wilson(0, 0))


# ----------------------------------------------------------------- cluster bootstrap
def test_cluster_bootstrap_is_reproducible_and_resamples_clusters():
    clusters = [np.array([0.1, 0.2]), np.array([0.3]), np.array([0.5, 0.6, 0.7])]
    stat = lambda cl: float(np.median(np.concatenate(cl)))  # noqa: E731
    a = S.cluster_bootstrap(stat, clusters, B=2000, seed=0)
    b = S.cluster_bootstrap(stat, clusters, B=2000, seed=0)
    assert a == b
    assert a[0] <= a[1]
    assert len(S.cluster_bootstrap_dist(stat, clusters, B=500, seed=0)) == 500


def test_cluster_bootstrap_matches_direct_rng_draws():
    clusters = [np.array([float(i)]) for i in range(5)]
    stat = lambda cl: float(np.mean(np.concatenate(cl)))  # noqa: E731
    dist = S.cluster_bootstrap_dist(stat, clusters, B=50, seed=0)
    idx = np.random.default_rng(0).integers(0, 5, (50, 5))
    assert dist == pytest.approx(idx.mean(1))


def test_cluster_bootstrap_quantiles_and_empty():
    clusters = [np.array([float(i)]) for i in range(10)]
    stat = lambda cl: float(np.mean(np.concatenate(cl)))  # noqa: E731
    (u,) = S.cluster_bootstrap(stat, clusters, B=1000, seed=0, q=(95,))
    dist = S.cluster_bootstrap_dist(stat, clusters, B=1000, seed=0)
    assert u == pytest.approx(np.percentile(dist, 95))
    assert all(math.isnan(v) for v in S.cluster_bootstrap(stat, [], B=10, seed=0))
