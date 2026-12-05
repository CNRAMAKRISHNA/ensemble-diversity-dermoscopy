import numpy as np
from scipy.special import log_softmax
from sklearn import metrics as skm

from ensdiv.evaluate import CLASSES, balanced_accuracy, balanced_ce, metrics, restrict

K = len(CLASSES)


def synthetic(n=3000, seed=0, labels=None):
    rng = np.random.default_rng(seed)
    labels = labels or list(range(K))
    y = rng.choice(labels, n)
    z = rng.normal(0, 1, (n, K)) + 1.5 * np.eye(K)[y]
    return log_softmax(z, -1), y, labels


def test_metrics_agree_with_sklearn():
    logp, y, labels = synthetic()
    m = metrics(logp, y, labels)
    pred = logp.argmax(1)
    assert np.isclose(m["bal_acc"], skm.balanced_accuracy_score(y, pred))
    assert np.isclose(m["macro_f1"], skm.f1_score(y, pred, average="macro"))
    assert np.isclose(m["acc"], skm.accuracy_score(y, pred))
    assert np.isclose(m["mcc"], skm.matthews_corrcoef(y, pred))
    assert np.isclose(m["auroc_macro"], skm.roc_auc_score(y, np.exp(logp), multi_class="ovr", average="macro"))
    assert np.isclose(m["nll"], skm.log_loss(y, np.exp(logp), labels=labels))
    onehot = np.eye(K)[y]
    assert np.isclose(m["brier"], ((np.exp(logp) - onehot) ** 2).sum(1).mean())
    rec = skm.recall_score(y, pred, average=None)
    assert np.allclose([m[f"recall_{c}"] for c in CLASSES], rec)
    pos = y == CLASSES.index("MEL")
    fpr, tpr, _ = skm.roc_curve(pos, logp[:, CLASSES.index("MEL")])
    assert np.isclose(m["mel_sens_at_spec95"], tpr[fpr <= 0.05].max())


def test_balanced_helpers_match_metrics():
    logp, y, labels = synthetic(seed=1)
    m = metrics(logp, y, labels)
    assert np.isclose(balanced_accuracy(logp.argmax(1), y), m["bal_acc"])
    assert np.isclose(balanced_ce(logp, y), m["bal_nll"])


def test_label_subset_restricts_and_renormalises():
    labels = [0, 1, 2, 5]
    logp, y, _ = synthetic(seed=2, labels=labels)
    m = metrics(logp, y, labels)
    sub = restrict(logp, labels)
    assert np.isinf(sub[:, 3]).all() and np.allclose(np.exp(sub[:, labels]).sum(1), 1)
    assert np.isclose(m["bal_acc"], skm.balanced_accuracy_score(y, np.asarray(labels)[sub[:, labels].argmax(1)]))
    assert "mel_sens_at_spec95" in m and "recall_SCC" in m and "recall_NV" in m and "recall_AK" not in m


def test_perfectly_calibrated_has_small_ece():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(K, 0.3), 200000)
    y = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)
    m = metrics(np.log(p), y, list(range(K)))
    assert m["ece"] < 0.01 and m["cw_ece"] < 0.01


def test_overconfident_has_larger_ece_and_aurc_rewards_informative_confidence():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.full(K, 0.3), 50000)
    y = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)
    sharp = log_softmax(np.log(p) * 3, -1)
    assert metrics(sharp, y, list(range(K)))["ece"] > 0.05
    perfect = np.where(np.eye(K)[y] > 0, 0.0, -30.0)
    assert metrics(perfect, y, list(range(K)))["aurc"] == 0
    informative = metrics(np.log(p), y, list(range(K)))["aurc"]
    shuffled = metrics(np.log(p[rng.permutation(len(p))]), y, list(range(K)))["aurc"]
    assert informative < shuffled
