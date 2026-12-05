import dataclasses

import numpy as np
import pytest
from scipy.special import log_softmax, logsumexp

from ensdiv import config, ensemble
from ensdiv.evaluate import balanced_ce
from ensdiv.pool import Pool

K = 8
CFG = config.load()


def make_pool(m=5, n_inner=500, n_test=400, seed=0, noise=None):
    rng = np.random.default_rng(seed)
    y_in, y_te = rng.integers(0, K, n_inner), rng.integers(0, K, n_test)
    scale = np.linspace(1.0, 2.0, m) if noise is None else noise

    def logits(y, n):
        return np.stack([scale[j] * 2 * np.eye(K)[y] + rng.normal(0, 1.5, (n, K)) for j in range(m)], 1)

    ext = {"ext": logits(rng.integers(0, K, 100), 100)}
    return Pool(
        [f"m{j}" for j in range(m)],
        "grouped",
        0,
        np.arange(n_test),
        np.arange(n_inner),
        logits(y_te, n_test),
        logits(y_in, n_inner),
        y_te,
        y_in,
        ext,
    )


@pytest.fixture(scope="module")
def pool():
    return make_pool()


def test_every_method_returns_normalised_logp_on_test_and_externals(pool):
    out = ensemble.run_fold(CFG, pool, list(ensemble.METHODS))
    assert set(out) == set(ensemble.METHODS)
    for name, r in out.items():
        for lp in (r["test"], r["ext"]["ext"]):
            assert np.isfinite(lp).all(), name
            assert np.allclose(logsumexp(lp, axis=1), 0, atol=1e-8), name
        assert r["test"].shape == (400, K) and r["ext"]["ext"].shape == (100, K)


def test_methods_never_read_test_labels(pool):
    blind = dataclasses.replace(pool, y_test=None)
    a = ensemble.run_fold(CFG, pool, list(ensemble.METHODS))
    b = ensemble.run_fold(CFG, blind, list(ensemble.METHODS))
    for name in a:
        assert np.array_equal(a[name]["test"], b[name]["test"]), name


def test_selection_methods_skip_single_member_pools_but_best_single_runs():
    single = make_pool(m=1)
    out = ensemble.run_fold(CFG, single, list(ensemble.METHODS))
    assert not set(out) & ensemble.SELECTING
    assert "best_single" in out and "uniform_bias" in out


def test_best_single_picks_strongest_member_on_inner(pool):
    lp = log_softmax(pool.inner, -1)
    fitted = ensemble.best_single(lp, pool.y_inner, CFG)
    assert fitted.info["members"] == [pool.inner.shape[1] - 1]


def test_uniform_bias_improves_inner_balanced_ce_over_uniform():
    rng = np.random.default_rng(0)
    prior = np.array([0.5, 0.2, 0.1, 0.08, 0.05, 0.04, 0.02, 0.01])
    y = rng.choice(K, 3000, p=prior)
    lp = log_softmax(np.stack([rng.normal(0, 1, (3000, K)) + 2 * np.eye(K)[y] + np.log(prior) for _ in range(3)], 1), -1)
    plain = ensemble.uniform(lp, y, CFG).predict(lp)
    biased = ensemble.uniform_bias(lp, y, CFG).predict(lp)
    assert balanced_ce(biased, y) < balanced_ce(plain, y)


def test_greedy_balanced_picks_the_complementary_member():
    rng = np.random.default_rng(0)
    n, k = 1500, 3
    y = rng.integers(0, k, n)
    signal = 2 * np.eye(k)[y]
    shared = rng.normal(0, 1.5, (n, k))
    a = signal + shared
    a_copy = a + rng.normal(0, 0.01, (n, k))
    other = signal * 0.9 + rng.normal(0, 1.5, (n, k))
    lp = log_softmax(np.stack([a, a_copy, other], 1), -1)
    fitted = ensemble.greedy_balanced(lp, y, CFG)
    chosen = set(fitted.info["order"])
    assert 2 in chosen and len(chosen & {0, 1}) == 1 and len(chosen) == 2


def test_caruana_and_topk_return_valid_selection(pool):
    lp = log_softmax(pool.inner, -1)
    car = ensemble.caruana(lp, pool.y_inner, CFG)
    assert np.isclose(np.sum(car.info["weights"]), 1) and len(car.info["members"]) >= 1
    top = ensemble.topk_accuracy(lp, pool.y_inner, CFG)
    assert 1 <= top.info["k"] <= CFG.ensemble.max_members
