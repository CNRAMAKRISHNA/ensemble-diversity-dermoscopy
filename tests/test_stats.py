import numpy as np
from scipy.special import log_softmax
from statsmodels.stats.multitest import multipletests

from ensdiv import stats
from ensdiv.evaluate import metrics

K = 8


def test_holm_matches_statsmodels():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 12):
        p = rng.random(n) ** 2
        assert np.allclose(stats.holm(p), multipletests(p, method="holm")[1])


def test_bootstrap_weights_reproducible_bit_for_bit():
    a = stats.bootstrap_weights(50, 30, 7)
    b = stats.bootstrap_weights(50, 30, 7)
    assert a.tobytes() == b.tobytes()
    assert (a.sum(1) == 50).all()
    assert a.tobytes() != stats.bootstrap_weights(50, 30, 8).tobytes()


def test_suff_stats_metrics_match_direct_metrics():
    rng = np.random.default_rng(0)
    n, g = 4000, 300
    y = rng.integers(0, K, n)
    logp = log_softmax(rng.normal(0, 1, (n, K)) + 1.2 * np.eye(K)[y], -1)
    gid = rng.integers(0, g, n)
    got = stats.metrics_from_stats(stats.suff_stats(logp, y, gid, g).sum(0))
    ref = metrics(logp, y, list(range(K)))
    for name in stats.BOOT_METRICS:
        assert np.isclose(got[name], ref[name]), name


def test_bootstrap_matches_explicit_resampling_and_interval_covers_point():
    rng = np.random.default_rng(1)
    n, g = 1500, 100
    y = rng.integers(0, K, n)
    logp = log_softmax(rng.normal(0, 1, (n, K)) + np.eye(K)[y], -1)
    gid = rng.integers(0, g, n)
    s = stats.suff_stats(logp, y, gid, g)
    w = stats.bootstrap_weights(g, 20, 3)
    fast = stats.metrics_from_stats(w @ s)["bal_acc"]
    for i in (0, 5):
        rows = np.concatenate([np.flatnonzero(gid == j).repeat(int(c)) for j, c in enumerate(w[i])])
        assert np.isclose(fast[i], metrics(logp[rows], y[rows], list(range(K)))["bal_acc"])
    lo, hi = stats.interval(stats.metrics_from_stats(stats.bootstrap_weights(g, 400, 0) @ s)["bal_acc"])
    assert lo < stats.metrics_from_stats(s.sum(0))["bal_acc"] < hi


def test_paired_difference_is_zero_for_identical_predictions_and_p_is_valid():
    d = np.zeros(100)
    assert stats.bootstrap_p(d) == 1.0
    assert stats.bootstrap_p(np.full(100, 0.1)) < 0.05
