import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

from ensdiv import calibrate, config, store
from ensdiv import pool as poolmod
from ensdiv.evaluate import (
    balanced_accuracy,
    balanced_ce,
    ensemble_logp,
    external_tables,
    fold_mean_logp,
    member_keys,
    score_folds,
)

SELECTING = {"topk_accuracy", "caruana", "greedy_balanced"}


@dataclass
class Fitted:
    """predict maps member log-probs (n, m, k) to normalised ensemble log-probs; info records what was selected."""

    predict: callable
    info: dict


def _bias(score: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    return calibrate.fit(score, y, "b", True, l2)["b"]


def _weighted(lp: np.ndarray, w: np.ndarray, y: np.ndarray, l2: float) -> Fitted:
    w = np.asarray(w, float) / np.sum(w)
    b = _bias(np.einsum("nmc,m->nc", lp, w), y, l2)
    return Fitted(lambda x: log_softmax(np.einsum("nmc,m->nc", x, w) + b, -1), {"members": np.flatnonzero(w > 0), "weights": w})


def _bias_ensemble_logp(lp: np.ndarray, w: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    return _weighted(lp, w, y, l2).predict(lp)


def _member_accuracy(lp: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([balanced_accuracy(lp[:, m].argmax(1), y) for m in range(lp.shape[1])])


def best_single(lp, y, cfg) -> Fitted:
    w = np.eye(lp.shape[1])[int(np.argmax(_member_accuracy(lp, y)))]
    return _weighted(lp, w, y, cfg.ensemble.l2)


def uniform(lp, y, cfg) -> Fitted:
    return Fitted(lambda x: ensemble_logp(x), {"members": list(range(lp.shape[1]))})


def uniform_bias(lp, y, cfg) -> Fitted:
    return _weighted(lp, np.ones(lp.shape[1]), y, cfg.ensemble.l2)


def _fit_torch_affine(lp, y, l2, per_class: bool) -> Fitted:
    x = torch.as_tensor(lp, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    n, m, k = x.shape
    w = torch.zeros(m, k if per_class else 1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)

    def score(v):
        return (v * torch.softmax(w, 0)[None]).sum(1) + b

    calibrate.lbfgs([w, b], lambda: calibrate.balanced_cross_entropy(score(x), yt) + l2 * (w.pow(2).sum() + b.pow(2).sum()))
    weights = torch.softmax(w, 0).detach()

    def predict(v):
        with torch.no_grad():
            return log_softmax(score(torch.as_tensor(v, dtype=torch.float64)).numpy(), -1)

    return Fitted(predict, {"weights": weights.numpy(), "bias": b.detach().numpy()})


def global_weights(lp, y, cfg) -> Fitted:
    return _fit_torch_affine(lp, y, cfg.ensemble.l2, False)


def classwise_weights(lp, y, cfg) -> Fitted:
    return _fit_torch_affine(lp, y, cfg.ensemble.l2, True)


def stacking(lp, y, cfg) -> Fitted:
    x = torch.as_tensor(lp.reshape(len(lp), -1), dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    lin = torch.nn.Linear(x.shape[1], lp.shape[-1]).double()
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    calibrate.lbfgs(
        list(lin.parameters()), lambda: calibrate.balanced_cross_entropy(lin(x), yt) + cfg.ensemble.l2 * lin.weight.pow(2).sum()
    )

    def predict(v):
        with torch.no_grad():
            return log_softmax(lin(torch.as_tensor(v.reshape(len(v), -1), dtype=torch.float64)).numpy(), -1)

    return Fitted(predict, {})


def temperature_average(lp, y, cfg) -> Fitted:
    temps = [calibrate.fit(lp[:, m], y, "T", False, 0.0)["T"] for m in range(lp.shape[1])]

    def scaled(v):
        return log_softmax(v * np.array(temps)[None, :, None], -1)

    b = _bias(scaled(lp).mean(1), y, cfg.ensemble.l2)
    return Fitted(lambda v: log_softmax(scaled(v).mean(1) + b, -1), {"temperatures": temps})


def topk_accuracy(lp, y, cfg) -> Fitted:
    order = np.argsort(-_member_accuracy(lp, y), kind="stable")
    scores = []
    for k in range(1, min(cfg.ensemble.max_members, lp.shape[1]) + 1):
        w = np.zeros(lp.shape[1])
        w[order[:k]] = 1
        scores.append(balanced_accuracy(_bias_ensemble_logp(lp, w, y, cfg.ensemble.l2).argmax(1), y))
    k = int(np.argmax(scores)) + 1
    w = np.zeros(lp.shape[1])
    w[order[:k]] = 1
    fitted = _weighted(lp, w, y, cfg.ensemble.l2)
    fitted.info["k"] = k
    return fitted


def caruana(lp, y, cfg) -> Fitted:
    m = lp.shape[1]
    counts = np.zeros(m)
    counts[int(np.argmax(_member_accuracy(lp, y)))] = 1

    def objective(c):
        return balanced_accuracy(_bias_ensemble_logp(lp, c, y, cfg.ensemble.l2).argmax(1), y)

    best_counts, best = counts.copy(), objective(counts)
    for _ in range(2 * cfg.ensemble.max_members):
        trial = [objective(counts + np.eye(m)[j]) for j in range(m)]
        counts = counts + np.eye(m)[int(np.argmax(trial))]
        if max(trial) > best:
            best, best_counts = max(trial), counts.copy()
    return _weighted(lp, best_counts, y, cfg.ensemble.l2)


def greedy_balanced(lp, y, cfg) -> Fitted:
    m = lp.shape[1]
    chosen = np.zeros(m)
    best = np.inf
    order = []
    while len(order) < min(cfg.ensemble.max_members, m):
        trial = {j: balanced_ce(_bias_ensemble_logp(lp, chosen + np.eye(m)[j], y, cfg.ensemble.l2), y) for j in range(m) if chosen[j] == 0}
        j = min(trial, key=trial.get)
        if trial[j] >= best:
            break
        best = trial[j]
        chosen[j] = 1
        order.append(j)
    fitted = _weighted(lp, chosen, y, cfg.ensemble.l2)
    fitted.info.update({"order": order, "inner_bal_ce": best})
    return fitted


METHODS = {
    "best_single": best_single,
    "uniform": uniform,
    "uniform_bias": uniform_bias,
    "global_weights": global_weights,
    "classwise_weights": classwise_weights,
    "stacking": stacking,
    "temperature_average": temperature_average,
    "topk_accuracy": topk_accuracy,
    "caruana": caruana,
    "greedy_balanced": greedy_balanced,
}


def run_fold(cfg, pool: poolmod.Pool, methods: list[str]) -> dict:
    """fit every method on inner only and apply it to test and externals; test labels are never read."""
    lp_inner = log_softmax(pool.inner, -1)
    lp_test = log_softmax(pool.test, -1)
    lp_ext = {n: log_softmax(v, -1) for n, v in pool.external.items()}
    out = {}
    for name in methods:
        if name in SELECTING and lp_inner.shape[1] < 2:
            continue
        fitted = METHODS[name](lp_inner, pool.y_inner, cfg)
        out[name] = {"test": fitted.predict(lp_test), "ext": {n: fitted.predict(v) for n, v in lp_ext.items()}, "info": fitted.info}
    return out


def _selected(info: dict, names: list[str]) -> dict:
    idx = [int(i) for i in info.get("members", [])]
    out = {k: v for k, v in info.items() if k != "members"}
    out["members"] = [names[i] for i in idx]
    if "order" in info:
        out["order"] = [names[i] for i in info["order"]]
    return out


def _pool_unit(cfg, name: str, ids: list[str], folds: list[int]) -> None:
    folds = poolmod.folds_for(cfg, ids, folds)
    if not poolmod.available(cfg.out, ids, folds):
        print(f"ensemble: skip {name}, members not all available for folds {folds}")
        return
    folder = cfg.out / "ensemble" / name
    key = config.key(
        "ensemble",
        ids,
        folds,
        member_keys(cfg.out, ids, folds),
        cfg.ensemble.methods,
        cfg.ensemble.max_members,
        cfg.ensemble.l2,
        cfg.data.external,
    )
    if store.is_done(folder, key, cfg.force):
        print(f"ensemble: {name} cached")
        return
    started = time.time()
    for k in folds:
        pool = poolmod.load(cfg.out, ids, k, cfg.data.external)
        for method, r in run_fold(cfg, pool, cfg.ensemble.methods).items():
            fold_dir = folder / method / f"fold{k}"
            store.save_npz(fold_dir / "pred.npz", test_idx=pool.test_idx, test=r["test"], **r["ext"])
            store.save_json(fold_dir / "selected.json", _selected(r["info"], ids))
    store.save_table(folder / "metrics.csv", _pool_metrics(cfg, name, folds))
    store.mark_done(folder, key, started)
    print(f"ensemble: {name} M={len(ids)} folds={folds} in {time.time() - started:.0f}s")


def load_oof(out, pool: str, method: str, folds: list[int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """isic row indices sorted ascending, their out-of-fold log-probs, and per-external log-probs averaged over fold models."""
    parts = [store.load_npz(out / "ensemble" / pool / method / f"fold{k}" / "pred.npz") for k in folds]
    idx = np.concatenate([p["test_idx"] for p in parts])
    order = np.argsort(idx, kind="stable")
    logp = np.concatenate([p["test"] for p in parts])[order]
    names = [n for n in parts[0] if n not in ("test_idx", "test")]
    ext = {n: fold_mean_logp([p[n] for p in parts]) for n in names}
    return idx[order], logp, ext


def _pool_metrics(cfg, pool: str, folds: list[int]) -> pd.DataFrame:
    y_all = poolmod.folds_table().y.to_numpy().astype(int)
    tables = external_tables(cfg.data.external)
    rows = []
    for method in cfg.ensemble.methods:
        if not (cfg.out / "ensemble" / pool / method / f"fold{folds[0]}" / "pred.npz").exists():
            continue
        parts = {k: store.load_npz(cfg.out / "ensemble" / pool / method / f"fold{k}" / "pred.npz") for k in folds}
        test = {k: (p["test_idx"], p["test"]) for k, p in parts.items()}
        ext = {k: {n: p[n] for n in tables} for k, p in parts.items()}
        for r in score_folds(y_all, test, ext, tables, per_fold=True):
            rows.append({"pool": pool, "method": method, **r})
    return pd.DataFrame(rows)


def run(cfg, folds: list[int]) -> None:
    for name in cfg.ensemble.pools:
        _pool_unit(cfg, name, cfg.raw["pools"][name], folds)
    parts = [pd.read_csv(p) for name in cfg.ensemble.pools if (p := cfg.out / "ensemble" / name / "metrics.csv").exists()]
    if parts:
        store.save_table(cfg.out / "ensemble" / "metrics.csv", pd.concat(parts, ignore_index=True))
