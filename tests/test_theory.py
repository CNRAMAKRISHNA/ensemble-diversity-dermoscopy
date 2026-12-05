import numpy as np
from scipy.special import log_softmax, logsumexp

from ensdiv import calibrate
from ensdiv.diversity import calibrated_logits, shapley
from ensdiv.evaluate import decomposition, ensemble_logp, per_class_mean

K = 8


def members(n=400, m=4, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    z = rng.normal(0, 2, (n, m, K)) + 3 * np.eye(K)[y][:, None]
    return z, y


def test_identity_and_nonnegative_diversity():
    z, y = members()
    d = decomposition(z, y)
    ens = ensemble_logp(z)
    assert np.abs(-ens[np.arange(len(y)), y] - (d["member_ce"] - d["div"])).max() < 1e-10
    assert np.abs(d["ens_ce"] - (d["member_ce"] - d["div"])).max() < 1e-10
    assert (d["div"] >= -1e-12).all()


def test_diversity_is_mean_kl_to_members_and_lse_gap():
    z, y = members(seed=1)
    d = decomposition(z, y)["div"]
    lp = log_softmax(z, -1)
    q = ensemble_logp(z)
    kl = np.mean([(np.exp(q) * (q - lp[:, m])).sum(-1) for m in range(z.shape[1])], 0)
    gap = logsumexp(z, axis=-1).mean(1) - logsumexp(z.mean(1), axis=-1)
    assert np.abs(kl - d).max() < 1e-10
    assert np.abs(gap - d).max() < 1e-10


def test_identical_members_have_zero_diversity():
    z, y = members(m=1)
    d = decomposition(np.repeat(z, 3, 1), y)["div"]
    assert np.abs(d).max() < 1e-12


def prior_shift_pool(n, taus, seed):
    rng = np.random.default_rng(seed)
    log_pi = np.log(np.array([0.5, 0.2, 0.1, 0.08, 0.05, 0.04, 0.02, 0.01]))
    s = rng.normal(0, 1.5, (n, K))
    y = np.array([rng.choice(K, p=np.exp(log_softmax(row))) for row in s])
    z = np.stack([s + t * log_pi for t in taus], 1)
    return z, y, s, log_pi


def test_prior_shift_members_pool_to_one_model_and_recalibrate_to_identical():
    taus = np.array([0.0, 1.0, 2.0])
    z, y, s, log_pi = prior_shift_pool(20000, taus, 0)
    single = log_softmax(s + taus.mean() * log_pi, -1)
    assert np.abs(ensemble_logp(z) - single).max() < 1e-10
    d = decomposition(z, y)["div"]
    assert d.mean() > 0.01
    params = calibrate.fit_members(z, y, "b", True, l2=0.0)
    zc = calibrate.apply_members(z, params)
    assert decomposition(zc, y)["div"].mean() < 1e-3


def test_calibrated_identity_is_exact():
    z, y = members(n=600, m=3, seed=2)
    cal = calibrated_logits(z[:300], y[:300], {"test": z[300:]})
    for c in ("T", "b", "Tb"):
        d = decomposition(cal[c]["test"], y[300:])
        assert np.abs(d["ens_ce"] - (d["member_ce"] - d["div"])).max() < 1e-10
        assert (d["div"] >= -1e-12).all()


def test_shapley_split_sums_to_total_and_is_symmetric_without_interaction():
    parts = shapley(1.0, 0.7, 0.8, 0.5)
    assert abs(parts["shapley_T"] + parts["shapley_b"] - (1.0 - 0.5)) < 1e-12
    additive = shapley(1.0, 0.7, 0.6, 0.3)
    assert abs(additive["shapley_T"] - 0.3) < 1e-12 and abs(additive["shapley_b"] - 0.4) < 1e-12


def test_shapley_on_real_decomposition_sums_to_raw_minus_tb():
    z, y = members(n=800, m=4, seed=3)
    cal = calibrated_logits(z[:400], y[:400], {"test": z[400:]})
    bal = {c: np.nanmean(per_class_mean(decomposition(cal[c]["test"], y[400:])["div"], y[400:])) for c in ("raw", "T", "b", "Tb")}
    parts = shapley(bal["raw"], bal["T"], bal["b"], bal["Tb"])
    assert abs(parts["shapley_T"] + parts["shapley_b"] - (bal["raw"] - bal["Tb"])) < 1e-12


def test_temperature_fit_recovers_known_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (30000, K))
    y = np.array([rng.choice(K, p=np.exp(log_softmax(row * 0.5))) for row in z])
    fitted = calibrate.fit(z, y, "T", balanced=False, l2=0.0)
    assert abs(fitted["T"] - 0.5) < 0.03
