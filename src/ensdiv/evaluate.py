import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from sklearn import metrics as skm

from ensdiv import config, store
from ensdiv import pool as poolmod

CLASSES = config.load().data.classes
ALL = list(range(len(CLASSES)))
ECE_BINS = 15


def ensemble_logp(member_logits: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """normalised weighted mean of member log-softmax (geometric pooling); weights default to uniform."""
    lp = log_softmax(member_logits, axis=-1)
    w = np.full(lp.shape[1], 1 / lp.shape[1]) if weights is None else np.asarray(weights, float) / np.sum(weights)
    s = np.einsum("nmc,m->nc", lp, w)
    return s - logsumexp(s, axis=1, keepdims=True)


def decomposition(member_logits: np.ndarray, y: np.ndarray) -> dict:
    """per sample: mean member ce, ensemble ce and diversity div = -log Z, with ens_ce = member_ce - div."""
    lp = log_softmax(member_logits, axis=-1)
    log_z = logsumexp(lp.mean(1), axis=1)
    member_ce = -lp[np.arange(len(y)), :, y].mean(1)
    return {"member_ce": member_ce, "ens_ce": member_ce + log_z, "div": -log_z}


def per_class_mean(v: np.ndarray, y: np.ndarray, k: int = len(CLASSES)) -> np.ndarray:
    return np.array([v[y == c].mean() if (y == c).any() else np.nan for c in range(k)])


def restrict(logp: np.ndarray, labels: list[int]) -> np.ndarray:
    out = np.full_like(logp, -np.inf)
    sub = logp[:, labels]
    out[:, labels] = sub - logsumexp(sub, axis=1, keepdims=True)
    return out


def balanced_accuracy(pred: np.ndarray, y: np.ndarray, k: int = len(CLASSES)) -> float:
    n = np.bincount(y, minlength=k)
    hit = np.bincount(y[pred == y], minlength=k)
    return float((hit[n > 0] / n[n > 0]).mean())


def balanced_ce(logp: np.ndarray, y: np.ndarray, k: int = len(CLASSES)) -> float:
    n = np.bincount(y, minlength=k)
    s = np.bincount(y, weights=-logp[np.arange(len(y)), y], minlength=k)
    return float((s[n > 0] / n[n > 0]).mean())


def ece_bins(conf: np.ndarray, bins: int = ECE_BINS) -> np.ndarray:
    return np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)


def ece(conf: np.ndarray, hit: np.ndarray, bins: int = ECE_BINS) -> float:
    b = ece_bins(conf, bins)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, weights=hit, minlength=bins) - np.bincount(b, weights=conf, minlength=bins))
    return float(gap[n > 0].sum() / len(conf))


def aurc(conf: np.ndarray, err: np.ndarray) -> float:
    order = np.argsort(-conf, kind="stable")
    return float((np.cumsum(err[order]) / np.arange(1, len(err) + 1)).mean())


def _auroc(ys: np.ndarray, p: np.ndarray, idx: np.ndarray, present: np.ndarray) -> float:
    if len(idx) < 2 or not present.all():
        return np.nan
    if len(idx) == 2:
        return float(skm.roc_auc_score(ys, p[:, 1]))
    return float(skm.roc_auc_score(ys, p, multi_class="ovr", labels=idx, average="macro"))


def metrics(logp: np.ndarray, y: np.ndarray, labels: list[int]) -> dict:
    """metrics inside the label subset: logp is renormalised over labels, y must lie in labels."""
    labels = list(labels)
    sub = logp[:, labels] - logsumexp(logp[:, labels], axis=1, keepdims=True)
    ys = np.searchsorted(labels, y)
    p = np.exp(sub)
    pred = p.argmax(1)
    idx = np.arange(len(labels))
    count = np.bincount(ys, minlength=len(labels))
    present = count > 0
    recall = skm.recall_score(ys, pred, labels=idx, average=None, zero_division=0)
    f1 = skm.f1_score(ys, pred, labels=idx, average=None, zero_division=0)
    nll_each = -sub[np.arange(len(ys)), ys]
    out = {
        "bal_acc": float(recall[present].mean()),
        "macro_f1": float(f1.mean()),
        "acc": float((pred == ys).mean()),
        "mcc": float(skm.matthews_corrcoef(ys, pred)),
        "auroc_macro": _auroc(ys, p, idx, present),
    }
    mel = CLASSES.index("MEL")
    if mel in labels:
        j = labels.index(mel)
        pos = ys == j
        sens = np.nan
        if pos.any() and not pos.all():
            fpr, tpr, _ = skm.roc_curve(pos, sub[:, j])
            sens = float(tpr[fpr <= 0.05].max())
        out["mel_sens_at_spec95"] = sens
    out["nll"] = float(nll_each.mean())
    out["bal_nll"] = float((np.bincount(ys, weights=nll_each, minlength=len(labels))[present] / count[present]).mean())
    out["brier"] = float(((p - np.eye(len(labels))[ys]) ** 2).sum(1).mean())
    out["ece"] = ece(p.max(1), (pred == ys).astype(float))
    out["cw_ece"] = float(np.mean([ece(p[:, c], (ys == c).astype(float)) for c in idx[present]]))
    out["aurc"] = aurc(p.max(1), (pred != ys).astype(float))
    for j, c in enumerate(labels):
        out[f"recall_{CLASSES[c]}"] = float(recall[j]) if present[j] else np.nan
        out[f"f1_{CLASSES[c]}"] = float(f1[j])
    return out


def fold_mean_logp(logps: list[np.ndarray]) -> np.ndarray:
    m = np.mean(logps, axis=0)
    return m - logsumexp(m, axis=1, keepdims=True)


def external_tables(names: list[str]) -> dict:
    return {n: poolmod.external_table(n) for n in names}


def score_folds(y_all: np.ndarray, test: dict, ext: dict, tables: dict, per_fold: bool = True) -> list[dict]:
    """rows of metrics per fold and pooled out-of-fold, on isic (test rows) and on each external.

    test maps fold -> (row indices, logp); ext maps fold -> {external name: logp}. pooled external logp is the mean over fold models.
    """
    rows = []

    def add(scope, name, logp, y, labels):
        rows.append({"scope": scope, "set": name, **metrics(logp, y, labels)})

    if per_fold:
        for k, (idx, lp) in test.items():
            add(f"fold{k}", "isic", lp, y_all[idx], ALL)
    idx = np.concatenate([i for i, _ in test.values()])
    add("oof", "isic", np.concatenate([lp for _, lp in test.values()]), y_all[idx], ALL)
    for name, (y, keep, labels) in tables.items():
        if not all(name in e for e in ext.values()):
            continue
        if per_fold:
            for k, e in ext.items():
                add(f"fold{k}", name, e[name][keep], y[keep], labels)
        add("oof", name, fold_mean_logp([e[name] for e in ext.values()])[keep], y[keep], labels)
    return rows


def member_keys(out, ids: list[str], folds: list[int]) -> list:
    keys = []
    for i in ids:
        for k in folds:
            path = poolmod.logits_path(out, poolmod.parse(i), k).parent / "manifest.json"
            keys.append(store.load_json(path)["key"] if path.exists() else None)
    return keys


def _score_unit(cfg, ids: list[str], folds: list[int], tables: dict) -> pd.DataFrame:
    y_all = poolmod.folds_table().y.to_numpy().astype(int)
    test, ext = {}, {}
    for k in folds:
        p = poolmod.load(cfg.out, ids, k, list(tables))
        test[k] = (p.test_idx, ensemble_logp(p.test))
        ext[k] = {n: ensemble_logp(v) for n, v in p.external.items()}
    return pd.DataFrame(score_folds(y_all, test, ext, tables))


def _unit(cfg, folder, label: str, ids: list[str], folds: list[int], tables: dict) -> pd.DataFrame | None:
    folds = poolmod.folds_for(cfg, ids, folds)
    if not poolmod.available(cfg.out, ids, folds):
        print(f"evaluate: skip {label}, members not all available for folds {folds}")
        return None
    key = config.key("evaluate", ids, folds, member_keys(cfg.out, ids, folds), cfg.data.classes)
    path = folder / "metrics.csv"
    if store.is_done(folder, key, cfg.force):
        df = pd.read_csv(path)
        print(f"evaluate: {label} cached {df.shape}")
        return df
    started = time.time()
    df = _score_unit(cfg, ids, folds, tables)
    store.save_table(path, df)
    store.mark_done(folder, key, started)
    oof = df[(df.scope == "oof") & (df.set == "isic")].iloc[0]
    print(f"evaluate: {label} rows={len(df)} isic oof bal_acc={oof.bal_acc:.4f} nll={oof.nll:.4f} in {time.time() - started:.0f}s")
    return df


def run(cfg, folds: list[int]) -> None:
    root = cfg.out / "evaluate"
    tables = external_tables(cfg.data.external)
    member_ids = sorted({m for ids in cfg.raw["pools"].values() for m in ids})
    members = []
    for i in member_ids:
        df = _unit(cfg, root / "members" / i.replace(":", "_"), i, [i], folds, tables)
        if df is not None:
            members.append(df.assign(id=i))
    pools = []
    for name in cfg.ensemble.pools:
        df = _unit(cfg, root / "pools" / name, name, cfg.raw["pools"][name], folds, tables)
        if df is not None:
            pools.append(df.assign(id=name))
    for name, parts in (("members", members), ("pools_uniform", pools)):
        if parts:
            table = pd.concat(parts, ignore_index=True)
            store.save_table(
                root / f"{name}.csv", table[["id", "scope", "set", *[c for c in table.columns if c not in ("id", "scope", "set")]]]
            )
