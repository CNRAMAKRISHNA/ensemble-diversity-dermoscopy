import numpy as np
from sklearn import metrics as skm

from ensdiv import clinical as rc
from ensdiv import stats
from ensdiv.evaluate import balanced_accuracy

K = 8


def _scores(n=600, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.random(n) < 0.3
    score = np.round(rng.normal(0, 1, n) + 1.2 * pos, 1)
    return score, pos


def test_balanced_draws_point_and_resample_match_direct():
    rng = np.random.default_rng(0)
    n, g = 2000, 150
    y = rng.integers(0, K, n)
    pred = np.where(rng.random(n) < 0.6, y, rng.integers(0, K, n))
    cid = rng.integers(0, g, n)
    w = stats.bootstrap_weights(g, 5, 1).astype(np.float32)
    point, draws = rc.balanced_draws(y, pred, cid, w)
    assert np.isclose(point, balanced_accuracy(pred, y))
    rows = np.concatenate([np.flatnonzero(cid == j).repeat(int(c)) for j, c in enumerate(w[2])])
    assert np.isclose(draws[2], balanced_accuracy(pred[rows], y[rows]), atol=1e-6)


def test_balanced_ignores_absent_classes():
    n = np.array([[10, 0, 5], [0, 0, 4]])
    hit = np.array([[5, 0, 5], [0, 0, 2]])
    assert np.allclose(rc.balanced(n, hit), [0.75, 0.5])


def test_operating_points_auroc_matches_sklearn_with_ties():
    score, pos = _scores()
    got = rc.operating_points(score, pos, np.ones((1, len(score))))
    assert np.isclose(got["auroc"][0], skm.roc_auc_score(pos, score))


def test_operating_points_sens_and_spec_match_roc_curve():
    score, pos = _scores(seed=3)
    fpr, tpr, _ = skm.roc_curve(pos, score)
    got = rc.operating_points(score, pos, np.ones((1, len(score))))
    assert np.isclose(got["sens_at_spec95"][0], tpr[fpr <= 0.05].max())
    assert np.isclose(got["spec_at_sens95"][0], (1 - fpr[tpr >= 0.95]).max())


def test_operating_points_integer_weights_equal_repetition():
    score, pos = _scores(n=200, seed=5)
    w = np.random.default_rng(1).integers(0, 3, (1, 200)).astype(float)
    rows = np.flatnonzero(w[0]).repeat(w[0][w[0] > 0].astype(int))
    got = rc.operating_points(score, pos, w)
    ref = rc.operating_points(score[rows], pos[rows], np.ones((1, len(rows))))
    for m in got:
        assert np.isclose(got[m][0], ref[m][0])


def test_operating_points_nan_without_positives_and_chunks_agree():
    score, pos = _scores(n=300, seed=2)
    assert np.isnan(rc.operating_points(score, np.zeros(300, bool), np.ones((1, 300)))["auroc"][0])
    cid = np.arange(300) // 3
    w = stats.bootstrap_weights(100, 7, 0)
    _, a = rc.operating_draws(score, pos, cid, w, chunk=2)
    _, b = rc.operating_draws(score, pos, cid, w, chunk=100)
    for m in a:
        assert np.allclose(a[m], b[m])


def test_bands_and_groups():
    assert list(rc.age_band([np.nan, 10, 39, 40, 59, 60, 85])) == ["missing", "<40", "<40", "40-59", "40-59", ">=60", ">=60"]
    assert list(rc.fitzpatrick_band([np.nan, 1, 2, 3, 4, 5, 6])) == ["missing", "I-II", "I-II", "III-IV", "III-IV", "V-VI", "V-VI"]
    site = ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + [None]
    assert list(rc.site_group(site, top=2)) == ["a"] * 5 + ["b"] * 4 + ["other"] * 3 + ["missing"]
    assert list(rc.category(["Male", None])) == ["male", "missing"]


def test_combine_averages_seeds_and_skips_missing():
    res = {"a": ({"m": 0.2}, {"m": np.array([0.1, 0.3])}), "b": ({"m": 0.4}, {"m": np.array([0.5, 0.5])})}
    point, draws = rc.combine(res, "a|b")
    assert np.isclose(point["m"], 0.3) and np.allclose(draws["m"], [0.3, 0.4])
    assert rc.combine(res, "a|c") is None


def test_summarise_drops_nonfinite_draws():
    lo, hi, p = rc.summarise(np.r_[np.full(99, 0.1), np.nan])
    assert np.isclose(lo, 0.1) and np.isclose(hi, 0.1) and p < 0.05
