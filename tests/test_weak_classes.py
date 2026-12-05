import numpy as np
from scipy.special import log_softmax
from scipy.stats import rankdata

from ensdiv import config, diversity, ensemble, stats, weak_classes

K = 8
CFG = config.load()


def test_share_draws_point_and_unit_weights_agree():
    rng = np.random.default_rng(0)
    n, g = 3000, 400
    y = rng.integers(0, K, n)
    gid = rng.integers(0, g, n)
    mce = rng.gamma(2.0, 0.5, n)
    div = mce * rng.uniform(0.05, 0.3, n)
    point, draws = weak_classes.share_draws(y, gid, g, mce, div, np.ones((3, g)))
    direct = np.array([div[y == c].sum() / mce[y == c].sum() for c in range(K)])
    assert np.allclose(point, direct)
    assert np.allclose(draws, direct[None])


def test_share_draws_match_explicit_group_resample():
    rng = np.random.default_rng(1)
    n, g = 1000, 80
    y = rng.integers(0, K, n)
    gid = rng.integers(0, g, n)
    mce = rng.gamma(2.0, 0.5, n)
    div = mce * rng.uniform(0.05, 0.3, n)
    w = stats.bootstrap_weights(g, 5, 3)
    _, draws = weak_classes.share_draws(y, gid, g, mce, div, w)
    for b in range(5):
        rows = np.concatenate([np.repeat(np.flatnonzero(gid == j), int(w[b, j])) for j in range(g)])
        ref = [div[rows][y[rows] == c].sum() / mce[rows][y[rows] == c].sum() for c in range(K)]
        assert np.allclose(draws[b], ref)


def test_rank_summary_counts_smallest_and_pair():
    draws = np.array([[0.1, 0.2, 0.3, 0.9], [0.2, 0.1, 0.3, 0.9], [0.3, 0.1, 0.05, 0.9], [np.nan, 0.1, 0.2, 0.3]])
    r = weak_classes.rank_summary(draws, (1, 0))
    assert r["draws"] == 3
    assert np.allclose(r["p_smallest"], [1 / 3, 1 / 3, 1 / 3, 0])
    assert np.isclose(r["p_pair"], 2 / 3)


def test_partial_rank_matches_partial_spearman_for_one_control():
    rng = np.random.default_rng(2)
    z = rng.normal(size=200)
    x, y = z + rng.normal(size=200), z + rng.normal(size=200)
    assert np.isclose(weak_classes.partial_rank(x, y, [z]), diversity.partial_spearman(x, y, z))


def test_partial_rank_matches_precision_matrix_for_two_controls():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=500), rng.normal(size=500)
    x, y = a + b + rng.normal(size=500), a - b + rng.normal(size=500)
    p = np.linalg.inv(np.corrcoef([rankdata(v) for v in (x, y, a, b)]))
    assert np.isclose(weak_classes.partial_rank(x, y, [a, b]), -p[0, 1] / np.sqrt(p[0, 0] * p[1, 1]))


def test_member_bootstrap_keeps_only_rows_inside_the_resample():
    contains = np.zeros((6, 4), bool)
    for s, idx in enumerate([[0, 1], [0, 2], [1, 3], [2, 3], [0, 3], [1, 2]]):
        contains[s, idx] = True
    seen = weak_classes.member_bootstrap(contains, lambda inside: inside.copy(), 50, 0, min_rows=1)
    assert seen
    for inside in seen:
        members = np.flatnonzero(contains[inside].any(0))
        outside = np.setdiff1d(np.arange(4), members)
        assert not contains[inside][:, outside].any()


def test_fit_stack_defaults_reproduce_ensemble_stacking():
    rng = np.random.default_rng(4)
    y = rng.integers(0, K, 300)
    lp = log_softmax(rng.normal(0, 1, (300, 3, K)) + 2 * np.eye(K)[y][:, None], -1)
    predict, grad = weak_classes.fit_stack(lp, y, CFG.ensemble.l2)
    assert np.allclose(predict(lp), ensemble.stacking(lp, y, CFG).predict(lp))
    assert np.isfinite(grad)


def test_choose_l2_returns_one_row_per_grid_value():
    rng = np.random.default_rng(5)
    n = 400
    y = rng.integers(0, K, n)
    groups = rng.integers(0, 150, n)
    lp = log_softmax(rng.normal(0, 1, (n, 2, K)) + 1.5 * np.eye(K)[y][:, None], -1)
    grid = np.array([1e-3, 1e-1, 10.0])
    cv = weak_classes.choose_l2(lp, y, groups, grid, 0)
    assert np.allclose(cv.l2, grid)
    assert np.isfinite(cv[["bal_ce", "bal_acc"]].to_numpy()).all()
