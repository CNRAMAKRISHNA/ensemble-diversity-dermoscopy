import numpy as np
from scipy.special import log_softmax

from ensdiv import calibrate, stats
from ensdiv import recalibration as rc
from ensdiv.evaluate import balanced_ce, metrics

K = 8


def _data(n=3000, seed=0, scale=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    z = rng.normal(0, 1, (n, K)) + 1.5 * np.eye(K)[y]
    return z * scale, y


def test_shared_temperature_with_one_member_matches_member_fit():
    z, y = _data()
    for mode, offset in (("T", False), ("Tb", True)):
        a = rc.fit_shared(z[:, None], y, offset=offset)
        b = calibrate.fit(z, y, mode)
        assert np.isclose(a["T"], b["T"], rtol=1e-4)
        assert np.allclose(a["b"][0], b["b"], atol=1e-4)


def test_shared_temperature_recovers_common_overconfidence():
    z, y = _data(scale=1.0)
    members = np.stack([z * 3.0, z * 3.0 + np.random.default_rng(1).normal(0, 0.01, z.shape)], 1)
    t = rc.fit_shared(members, y)["T"]
    alone = calibrate.fit(z * 3.0, y, "T")["T"]
    assert np.isclose(t, alone, rtol=1e-2)
    assert t < 1


def test_vector_and_matrix_scaling_fit_no_worse_than_temperature():
    z, y = _data(seed=2)
    z[:, 1] *= 2.5
    tb = balanced_ce(log_softmax(calibrate.apply(z, calibrate.fit(z, y, "T")), -1), y)
    vec = balanced_ce(log_softmax(rc.apply_vector(z, rc.fit_vector(z, y)), -1), y)
    mat = balanced_ce(log_softmax(rc.apply_matrix(z, rc.fit_matrix(z, y, l2=1e-4)), -1), y)
    assert vec < tb and mat < tb


def test_matrix_scaling_stays_at_identity_under_strong_penalty():
    z, y = _data(seed=3)
    p = rc.fit_matrix(z, y, l2=1e6)
    assert np.allclose(p["W"], np.eye(K), atol=1e-3) and np.allclose(p["b"], 0, atol=1e-3)


def test_extra_stats_match_direct_metrics():
    rng = np.random.default_rng(4)
    n, g = 2000, 150
    y = rng.integers(0, K, n)
    logp = log_softmax(rng.normal(0, 1, (n, K)) + 1.2 * np.eye(K)[y], -1)
    gid = rng.integers(0, g, n)
    s = stats.suff_stats(logp, y, gid, g).sum(0)
    got = rc.extra_metrics(rc.extra_stats(logp, y, gid, g).sum(0), s[:K])
    ref = metrics(logp, y, list(range(K)))
    assert np.isclose(got["brier"], ref["brier"]) and np.isclose(got["cw_ece"], ref["cw_ece"])
