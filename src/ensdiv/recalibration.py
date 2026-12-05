import time

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax, logsumexp

from ensdiv import calibrate, ensemble, stats, store
from ensdiv import pool as poolmod
from ensdiv.analysis import Systems
from ensdiv.evaluate import CLASSES, ECE_BINS, decomposition, ece_bins, per_class_mean

K = len(CLASSES)
SHARED_POOLS = ["seeds_convnext", "seeds_swin", "seeds_dinov2", "trio_s0", "fine_tuned", "frozen", "frozen_tau", "mixed"]
LADDER_POOLS = ["trio_s0", "fine_tuned", "mixed"]
SHARED_CALS = ["raw", "shared_T", "member_T", "shared_T_member_b", "member_Tb"]
LADDER = ["raw", "T_plain", "T_balanced", "Tb", "vector", "matrix"]
COMBINE_SYSTEMS = {
    "three": "trio_s0",
    "three_s1": "trio_s1",
    "six": "fine_tuned",
    "all": "mixed",
    "two_convnext_b": ["ft:convnext_b:s0", "ft:convnext_b:s1"],
    "two_dinov2_b": ["ft:dinov2_b:s0", "ft:dinov2_b:s1"],
}
COMBINERS = ["temperature", "pool_then_cal", "prob_avg", "prob_temperature", "prob_then_cal"]
METRICS = ["bal_acc", "bal_nll", "ece", "cw_ece", "brier"]


def _tensors(z: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.as_tensor(np.asarray(z), dtype=torch.float64), torch.as_tensor(np.asarray(y), dtype=torch.long)


def fit_shared(z: np.ndarray, y: np.ndarray, offset: bool = False, balanced: bool = True, l2: float = 1e-3) -> dict:
    """one temperature for all members of z (n, m, k), optionally with a class offset per member; minimises the mean over members
    of (balanced) cross entropy plus l2 on the offsets."""
    x, yt = _tensors(z, y)
    n, m, k = x.shape
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(m, k, dtype=torch.float64, requires_grad=offset)
    params = [log_t, b] if offset else [log_t]
    yy = yt.repeat_interleave(m)

    def loss():
        score = (x * log_t.exp() + b[None]).reshape(n * m, k)
        return calibrate.balanced_cross_entropy(score, yy, balanced) + l2 * b.pow(2).sum() / m

    calibrate.lbfgs(params, loss)
    return {"T": float(log_t.detach().exp()), "b": b.detach().numpy().copy()}


def apply_shared(z: np.ndarray, params: dict) -> np.ndarray:
    return params["T"] * z + params["b"][None]


def fit_vector(z: np.ndarray, y: np.ndarray, balanced: bool = True, l2: float = 1e-3) -> dict:
    """vector scaling z -> a * z + b with l2 on (a - 1) and b."""
    x, yt = _tensors(z, y)
    a = torch.ones(x.shape[-1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(x.shape[-1], dtype=torch.float64, requires_grad=True)

    def loss():
        return calibrate.balanced_cross_entropy(x * a + b, yt, balanced) + l2 * ((a - 1).pow(2).sum() + b.pow(2).sum())

    calibrate.lbfgs([a, b], loss)
    return {"a": a.detach().numpy().copy(), "b": b.detach().numpy().copy()}


def apply_vector(z: np.ndarray, params: dict) -> np.ndarray:
    return z * params["a"] + params["b"]


def fit_matrix(z: np.ndarray, y: np.ndarray, balanced: bool = True, l2: float = 1e-2) -> dict:
    """matrix scaling on log-probabilities: log_softmax(z) -> log_softmax(z) @ W.T + b, with l2 on (W - I) and b."""
    x, yt = _tensors(log_softmax(np.asarray(z), -1), y)
    k = x.shape[-1]
    eye = torch.eye(k, dtype=torch.float64)
    w = eye.clone().requires_grad_(True)
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)

    def loss():
        return calibrate.balanced_cross_entropy(x @ w.T + b, yt, balanced) + l2 * ((w - eye).pow(2).sum() + b.pow(2).sum())

    calibrate.lbfgs([w, b], loss)
    return {"W": w.detach().numpy().copy(), "b": b.detach().numpy().copy()}


def apply_matrix(z: np.ndarray, params: dict) -> np.ndarray:
    return log_softmax(z, -1) @ params["W"].T + params["b"]


def balanced_div(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.nanmean(per_class_mean(decomposition(z, y)["div"], y)))


def _per_member(z: np.ndarray, params: list[dict], apply) -> np.ndarray:
    return np.stack([apply(z[:, m], p) for m, p in enumerate(params)], 1)


def _shared_cals(p) -> tuple[dict, dict]:
    t = calibrate.fit_members(p.inner, p.y_inner, "T")
    tb = calibrate.fit_members(p.inner, p.y_inner, "Tb")
    s = fit_shared(p.inner, p.y_inner)
    sb = fit_shared(p.inner, p.y_inner, offset=True)
    out = {
        "raw": p.test,
        "shared_T": apply_shared(p.test, s),
        "member_T": calibrate.apply_members(p.test, t),
        "shared_T_member_b": apply_shared(p.test, sb),
        "member_Tb": calibrate.apply_members(p.test, tb),
    }
    temps = {"shared_T": s["T"], "shared_T_with_b": sb["T"], "member_T": [q["T"] for q in t]}
    return out, temps


def shared_temperature(cfg, folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, temp_rows = [], []
    for name in SHARED_POOLS:
        ids = cfg.raw["pools"][name]
        parts, ys, temps = {c: [] for c in SHARED_CALS}, [], []
        for k in folds:
            p = poolmod.load(cfg.out, ids, k)
            cal, t = _shared_cals(p)
            for c in SHARED_CALS:
                parts[c].append(cal[c])
            ys.append(p.y_test)
            temps.append(t)
        y = np.concatenate(ys)
        d = {c: balanced_div(np.concatenate(v), y) for c, v in parts.items()}
        member_t = np.array([t["member_T"] for t in temps]).mean(0)
        shared_t = float(np.mean([t["shared_T"] for t in temps]))
        rows.append(
            {
                "pool": name,
                "members": len(ids),
                **{f"D_{c}": d[c] for c in SHARED_CALS},
                "share_T": (d["raw"] - d["shared_T"]) / (d["raw"] - d["member_T"]),
                "share_Tb": (d["raw"] - d["shared_T_member_b"]) / (d["raw"] - d["member_Tb"]),
                "removed_shared_T": 1 - d["shared_T"] / d["raw"],
                "removed_member_T": 1 - d["member_T"] / d["raw"],
                "shared_T_value": shared_t,
                "shared_T_with_b_value": float(np.mean([t["shared_T_with_b"] for t in temps])),
                "member_T_mean": float(member_t.mean()),
                "member_T_sd": float(member_t.std()),
                "member_T_min": float(member_t.min()),
                "member_T_max": float(member_t.max()),
                "member_logT_sd": float(np.log(member_t).std()),
            }
        )
        fold_t = np.array([t["member_T"] for t in temps])
        for m, i in enumerate(ids):
            temp_rows.append(
                {
                    "pool": name,
                    "member": i,
                    "T_mean": float(fold_t[:, m].mean()),
                    "T_sd_folds": float(fold_t[:, m].std()),
                    "shared_T": shared_t,
                }
            )
        print(f"recalibration: shared {name} " + " ".join(f"{c}={d[c]:.4f}" for c in SHARED_CALS))
    return pd.DataFrame(rows), pd.DataFrame(temp_rows)


def _ladder_cals(p) -> dict:
    out = {"raw": p.test}
    plain = [calibrate.fit(p.inner[:, m], p.y_inner, "T", False, 0.0) for m in range(p.inner.shape[1])]
    out["T_plain"] = calibrate.apply_members(p.test, plain)
    out["T_balanced"] = calibrate.apply_members(p.test, calibrate.fit_members(p.inner, p.y_inner, "T"))
    out["Tb"] = calibrate.apply_members(p.test, calibrate.fit_members(p.inner, p.y_inner, "Tb"))
    m = p.inner.shape[1]
    out["vector"] = _per_member(p.test, [fit_vector(p.inner[:, j], p.y_inner) for j in range(m)], apply_vector)
    out["matrix"] = _per_member(p.test, [fit_matrix(p.inner[:, j], p.y_inner) for j in range(m)], apply_matrix)
    return out


def ladder(cfg, folds: list[int]) -> pd.DataFrame:
    rows = []
    for name in LADDER_POOLS:
        ids = cfg.raw["pools"][name]
        parts, ys = {c: [] for c in LADDER}, []
        for k in folds:
            p = poolmod.load(cfg.out, ids, k)
            for c, z in _ladder_cals(p).items():
                parts[c].append(z)
            ys.append(p.y_test)
        y = np.concatenate(ys)
        raw = balanced_div(np.concatenate(parts["raw"]), y)
        for c in LADDER:
            zc = np.concatenate(parts[c])
            dec = decomposition(zc, y)
            d = float(np.nanmean(per_class_mean(dec["div"], y)))
            rows.append(
                {
                    "pool": name,
                    "calibrator": c,
                    "D": d,
                    "removed_pct": 100 * (1 - d / raw),
                    "member_bal_ce": float(np.nanmean(per_class_mean(dec["member_ce"], y))),
                    "ens_bal_ce": float(np.nanmean(per_class_mean(dec["ens_ce"], y))),
                }
            )
        print(f"recalibration: ladder {name} " + " ".join(f"{r['calibrator']}={r['D']:.4f}" for r in rows if r["pool"] == name))
    return pd.DataFrame(rows)


def pool_then_cal(lp, y, cfg) -> ensemble.Fitted:
    params = calibrate.fit(lp.mean(1), y, "Tb", True, cfg.ensemble.l2)
    return ensemble.Fitted(lambda v: log_softmax(calibrate.apply(v.mean(1), params), -1), {"T": params["T"]})


def _prob_pool(v):
    return logsumexp(v, axis=1) - np.log(v.shape[1])


def prob_avg(lp, y, cfg) -> ensemble.Fitted:
    b = ensemble._bias(_prob_pool(lp), y, cfg.ensemble.l2)
    return ensemble.Fitted(lambda v: log_softmax(_prob_pool(v) + b, -1), {})


def prob_temperature(lp, y, cfg) -> ensemble.Fitted:
    """same member temperatures and class offset as temperature_average, but averaging probabilities."""
    temps = np.array([calibrate.fit(lp[:, m], y, "T", False, 0.0)["T"] for m in range(lp.shape[1])])

    def scaled(v):
        return log_softmax(v * temps[None, :, None], -1)

    b = ensemble._bias(_prob_pool(scaled(lp)), y, cfg.ensemble.l2)
    return ensemble.Fitted(lambda v: log_softmax(_prob_pool(scaled(v)) + b, -1), {"temperatures": temps.tolist()})


def prob_then_cal(lp, y, cfg) -> ensemble.Fitted:
    """same post-pool scale and offset as pool_then_cal, but averaging probabilities."""
    params = calibrate.fit(_prob_pool(lp), y, "Tb", True, cfg.ensemble.l2)
    return ensemble.Fitted(lambda v: log_softmax(calibrate.apply(_prob_pool(v), params), -1), {"T": params["T"]})


FITS = {
    "temperature": ensemble.temperature_average,
    "pool_then_cal": pool_then_cal,
    "prob_avg": prob_avg,
    "prob_temperature": prob_temperature,
    "prob_then_cal": prob_then_cal,
}
MATCHED = [("prob_temperature", "temperature"), ("prob_then_cal", "pool_then_cal")]


def _oof(cfg, ids: list[str], fit, folds: list[int]) -> tuple[np.ndarray, np.ndarray, dict]:
    idx, out = [], []
    for k in folds:
        p = poolmod.load(cfg.out, ids, k)
        lp_in, lp_te = log_softmax(p.inner, -1), log_softmax(p.test, -1)
        idx.append(p.test_idx)
        out.append(fit(lp_in, p.y_inner, cfg).predict(lp_te))
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    return idx[order], np.concatenate(out)[order], {}


def extra_stats(logp: np.ndarray, y: np.ndarray, gid: np.ndarray, n_groups: int) -> np.ndarray:
    """per-group sums for brier and class-wise ece: brier, then per class and bin the count, label hits and probability."""
    p = np.exp(logp)
    onehot = np.eye(K)[y]
    brier = ((p - onehot) ** 2).sum(1)
    cells = (np.arange(K)[None] * ECE_BINS + ece_bins(p)).ravel()
    rows = np.repeat(gid, K)
    width = K * ECE_BINS

    def grid(weights):
        return np.bincount(rows * width + cells, weights=weights, minlength=n_groups * width).reshape(n_groups, width)

    b = np.bincount(gid, weights=brier, minlength=n_groups)[:, None]
    return np.hstack([b, grid(np.ones(len(cells))), grid(onehot.ravel()), grid(p.ravel())])


def extra_metrics(t: np.ndarray, n_class: np.ndarray) -> dict:
    width = K * ECE_BINS
    hit, conf = t[..., 1 + width : 1 + 2 * width], t[..., 1 + 2 * width :]
    gap = np.abs(hit - conf).reshape(*t.shape[:-1], K, ECE_BINS).sum(-1)
    total = n_class.sum(-1, keepdims=True)
    present = n_class > 0
    return {"brier": t[..., 0] / total[..., 0], "cw_ece": (gap / total * present).sum(-1) / present.sum(-1)}


class RecalibratedSystems(Systems):
    """Systems with its own predictions, adding brier and class-wise ece to the group-bootstrap metrics."""

    def __init__(self, cfg, preds: dict):
        self.cfg = cfg
        meta = poolmod.folds_table()
        self.y = meta.y.to_numpy().astype(int)
        _, self.gid = np.unique(meta.group.to_numpy(), return_inverse=True)
        self.n_groups = int(self.gid.max()) + 1
        self.weights = stats.bootstrap_weights(self.n_groups, cfg.stats.bootstrap, cfg.stats.seed)
        self.preds = preds

    def _draws(self, key) -> tuple[dict, dict]:
        idx, lp, _ = self.preds[key]
        y, g = self.y[idx], self.gid[idx]
        s = stats.suff_stats(lp, y, g, self.n_groups)
        e = extra_stats(lp, y, g, self.n_groups)
        ws, we = self.weights @ s, self.weights @ e
        point = {**stats.metrics_from_stats(s.sum(0)), **extra_metrics(e.sum(0), s.sum(0)[:K])}
        draws = {**stats.metrics_from_stats(ws), **extra_metrics(we, ws[:, :K])}
        return {m: point[m] for m in METRICS}, {m: draws[m] for m in METRICS}

    def table(self) -> pd.DataFrame:
        self.cache = {k: self._draws(k) for k in self.preds}
        rows = []
        for (name, cal), (point, draws) in self.cache.items():
            for m in METRICS:
                lo, hi = stats.interval(draws[m])
                rows.append({"system": name, "calibration": cal, "metric": m, "est": float(point[m]), "lo": lo, "hi": hi})
        return pd.DataFrame(rows)

    def versus(self, pairs: list[tuple[tuple, tuple]], family: str) -> pd.DataFrame:
        rows = []
        for a, b in pairs:
            (pa, da), (pb, db) = self.cache[a], self.cache[b]
            for m in METRICS:
                d = da[m] - db[m]
                lo, hi = stats.interval(d)
                rows.append(
                    {
                        "system": a[0],
                        "calibration": a[1],
                        "reference": b[0],
                        "ref_calibration": b[1],
                        "metric": m,
                        "diff": float(pa[m] - pb[m]),
                        "lo": lo,
                        "hi": hi,
                        "p": stats.bootstrap_p(d),
                        "family": family,
                    }
                )
        df = pd.DataFrame(rows)
        if len(df):
            df["p_holm"] = df.groupby("metric")["p"].transform(lambda s: stats.holm(s.to_numpy()))
        return df


def combination(cfg, folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    preds, skipped = {}, []
    for name, ids in COMBINE_SYSTEMS.items():
        ids = cfg.raw["pools"][ids] if isinstance(ids, str) else ids
        if not poolmod.available(cfg.out, ids, list(range(cfg.groups.folds))):
            skipped.append(name)
            print(f"recalibration: skip {name}, members not all available")
            continue
        for c in COMBINERS:
            preds[(name, c)] = _oof(cfg, ids, FITS[c], folds)
    sys = RecalibratedSystems(cfg, preds)
    table = sys.table()
    names = sorted({n for n, _ in preds}, key=list(COMBINE_SYSTEMS).index)
    vs_temp = [((n, c), (n, "temperature")) for n in names for c in COMBINERS if c != "temperature"]
    large = [((n, c), (ref, c)) for n in names if n.startswith("two_") for ref in ("three", "three_s1") for c in COMBINERS]
    matched = [((n, a), (n, b)) for n in names for a, b in MATCHED]
    paired = pd.concat(
        [sys.versus(vs_temp, "vs_temperature"), sys.versus(large, "two_seed_large_vs_three"), sys.versus(matched, "prob_vs_log_matched")],
        ignore_index=True,
    )
    return table, paired, skipped


def run(cfg, folds: list[int] | None = None) -> None:
    folds = list(range(cfg.groups.folds)) if folds is None else list(folds)
    folder = cfg.out / "recalibration"
    started = time.time()
    shared, temps = shared_temperature(cfg, folds)
    store.save_table(folder / "shared_temperature.csv", shared)
    store.save_table(folder / "member_temperatures.csv", temps)
    store.save_table(folder / "ladder.csv", ladder(cfg, folds))
    table, paired, skipped = combination(cfg, folds)
    store.save_table(folder / "combination_systems.csv", table)
    store.save_table(folder / "combination_paired.csv", paired)
    store.save_json(folder / "summary.json", {"folds": folds, "skipped_systems": skipped, "bootstrap": cfg.stats.bootstrap})
    print(f"recalibration: done in {time.time() - started:.0f}s")
