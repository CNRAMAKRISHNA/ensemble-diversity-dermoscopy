import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp

from ensdiv import ensemble, stats, store
from ensdiv import pool as poolmod
from ensdiv.analysis import CALIBRATIONS
from ensdiv.analysis import SYSTEMS as POOLS
from ensdiv.evaluate import CLASSES, balanced_accuracy, fold_mean_logp, restrict

K = len(CLASSES)
MEL = CLASSES.index("MEL")
MALIGNANT = [CLASSES.index(c) for c in ("MEL", "BCC", "SCC")]
CALIBRATION = "temperature"
TARGET = 0.95
MIN_CLASS = 30
IN_DISTRIBUTION = "isic2019_oof"
SYSTEMS = ["three", "three_s1", "six", "all", "convnext_b", "dinov2_b", "convnext_b_s1", "dinov2_b_s1"]
SEED_MEANS = ["three|three_s1", "convnext_b|convnext_b_s1", "dinov2_b|dinov2_b_s1"]
PAIRS = [
    ("three", "convnext_b"),
    ("three", "dinov2_b"),
    ("six", "convnext_b"),
    ("six", "dinov2_b"),
    ("all", "convnext_b"),
    ("all", "dinov2_b"),
    ("three_s1", "convnext_b_s1"),
    ("three_s1", "dinov2_b_s1"),
    ("three|three_s1", "convnext_b|convnext_b_s1"),
    ("three|three_s1", "dinov2_b|dinov2_b_s1"),
    ("six", "convnext_b|convnext_b_s1"),
    ("six", "dinov2_b|dinov2_b_s1"),
]
SUBGROUP_SYSTEMS = ["three", "six", "convnext_b", "dinov2_b", "three_s1", "convnext_b_s1", "dinov2_b_s1", *SEED_MEANS]
SUBGROUP_PAIRS = [
    ("three", "convnext_b"),
    ("three", "dinov2_b"),
    ("six", "convnext_b"),
    ("six", "dinov2_b"),
    ("three|three_s1", "convnext_b|convnext_b_s1"),
    ("three|three_s1", "dinov2_b|dinov2_b_s1"),
]
CLUSTERS = {"pad_ufes": "patient_id", "derm7pt": "case_num", "isic2018_test": "lesion_id", "ph2": "image"}


def balanced(n: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """balanced accuracy from per-class image and correct counts (..., k): mean recall over the classes present in each row."""
    present = n > 0
    return (hit / np.maximum(n, 1) * present).sum(-1) / present.sum(-1)


def balanced_draws(y: np.ndarray, pred: np.ndarray, cid: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray]:
    """point balanced accuracy and its value under each row of cluster resample counts weights (draws, clusters)."""
    width = weights.shape[1] * K
    n = np.bincount(cid * K + y, minlength=width).reshape(-1, K).astype(weights.dtype)
    h = np.bincount(cid * K + y, weights=(pred == y).astype(float), minlength=width).reshape(-1, K).astype(weights.dtype)
    return float(balanced(n.sum(0), h.sum(0))), balanced(weights @ n, weights @ h)


def operating_points(score: np.ndarray, positive: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """per row of image weights w (draws, n): sensitivity at 95% specificity, specificity at 95% sensitivity and auroc of a
    score; tied scores share one threshold and the thresholds are chosen on the weighted data itself."""
    order = np.argsort(-score, kind="stable")
    s, pos = score[order], positive[order].astype(bool)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wo = w[:, order]
    pw = np.add.reduceat(wo * pos, starts, axis=1).astype(np.float64)
    nw = np.add.reduceat(wo * ~pos, starts, axis=1).astype(np.float64)
    p_tot, n_tot = pw.sum(1), nw.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cum = np.cumsum(pw, 1)
        tp, fp = cum / p_tot[:, None], np.cumsum(nw, 1) / n_tot[:, None]
        sens = np.where(fp <= 1 - TARGET + 1e-12, tp, 0).max(1)
        spec = np.where(tp >= TARGET - 1e-12, 1 - fp, 0).max(1)
        auc = (nw * (cum - 0.5 * pw)).sum(1) / (p_tot * n_tot)
    bad = (p_tot == 0) | (n_tot == 0)
    return {
        "sens_at_spec95": np.where(bad, np.nan, sens),
        "spec_at_sens95": np.where(bad, np.nan, spec),
        "auroc": np.where(bad, np.nan, auc),
    }


def operating_draws(score, positive, cid, weights, chunk: int = 200) -> tuple[dict, dict]:
    point = {m: float(v[0]) for m, v in operating_points(score, positive, np.ones((1, len(score)))).items()}
    parts = [operating_points(score, positive, weights[i : i + chunk][:, cid]) for i in range(0, len(weights), chunk)]
    return point, {m: np.concatenate([p[m] for p in parts]) for m in point}


def summarise(draws: np.ndarray) -> tuple[float, float, float]:
    """95% percentile interval and two-sided bootstrap p (for differences) over the finite draws."""
    d = draws[np.isfinite(draws)]
    if not len(d):
        return np.nan, np.nan, np.nan
    lo, hi = stats.interval(d)
    return lo, hi, stats.bootstrap_p(d)


def age_band(age) -> np.ndarray:
    a = pd.Series(age, dtype=float).to_numpy()
    return np.select([np.isnan(a), a < 40, a < 60], ["missing", "<40", "40-59"], ">=60")


def fitzpatrick_band(f) -> np.ndarray:
    f = pd.Series(f, dtype=float).to_numpy()
    return np.select([np.isnan(f), f <= 2, f <= 4], ["missing", "I-II", "III-IV"], "V-VI")


def site_group(site, top: int = 5) -> np.ndarray:
    s = pd.Series(site, dtype=object)
    common = s.dropna().value_counts().index[:top]
    return np.where(s.isna(), "missing", np.where(s.isin(common), s, "other")).astype(str)


def category(v) -> np.ndarray:
    return pd.Series(v, dtype=object).fillna("missing").astype(str).str.lower().to_numpy()


def combine(results: dict, name: str):
    """point and draws of a system, or the mean over systems joined by '|' (training seeds); None if a part is missing."""
    parts = name.split("|")
    if any(p not in results for p in parts):
        return None
    first = results[parts[0]][0]
    point = {m: float(np.mean([results[p][0][m] for p in parts])) for m in first}
    draws = {m: np.mean([results[p][1][m] for p in parts], 0) for m in first}
    return point, draws


def predict(cfg, ids: list[str], folds: list[int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """recalibrated out-of-fold isic 2019 log-probs (sorted rows) and, per external set, the log-probs of each fold model."""
    fit = ensemble.METHODS[CALIBRATIONS[CALIBRATION]]
    idx, oof, ext = [], [], {}
    for k in folds:
        p = poolmod.load(cfg.out, ids, k, cfg.data.external)
        fitted = fit(log_softmax(p.inner, -1), p.y_inner, cfg)
        idx.append(p.test_idx)
        oof.append(fitted.predict(log_softmax(p.test, -1)))
        for n, v in p.external.items():
            ext.setdefault(n, []).append(fitted.predict(log_softmax(v, -1)))
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    return idx[order], np.concatenate(oof)[order], ext


class Scored:
    """one evaluation set: labels, cluster ids, shared cluster resample counts and each system's log-probs over covered labels."""

    def __init__(self, y, cid, weights, logp: dict, labels: list[int]):
        self.y, self.cid, self.weights, self.logp, self.labels = y, cid, weights, logp, labels

    def results(self) -> dict:
        out = {}
        malignant = [c for c in MALIGNANT if c in self.labels]
        for name, lp in self.logp.items():
            point, draws = {}, {}
            point["bal_acc"], draws["bal_acc"] = balanced_draws(self.y, lp.argmax(1), self.cid, self.weights)
            for task, score, pos in (
                ("mel", lp[:, MEL], self.y == MEL),
                ("malignant", logsumexp(lp[:, malignant], 1), np.isin(self.y, malignant)),
            ):
                p, d = operating_draws(score, pos, self.cid, self.weights)
                point |= {f"{task}_{m}": v for m, v in p.items()}
                draws |= {f"{task}_{m}": v for m, v in d.items()}
            out[name] = (point, draws)
        return out

    def subgroups(self, source: str, factors: dict[str, np.ndarray]) -> tuple[list, list]:
        rows, paired = [], []
        for factor, strata in factors.items():
            for stratum in sorted(set(strata.tolist())):
                m = strata == stratum
                y = self.y[m]
                counts = np.bincount(y, minlength=K)
                present = counts[counts > 0]
                keys = {
                    "source": source,
                    "factor": factor,
                    "stratum": stratum,
                    "n": int(m.sum()),
                    "clusters": len(np.unique(self.cid[m])),
                    "counts": " ".join(f"{CLASSES[c]}:{counts[c]}" for c in np.flatnonzero(counts)),
                    "min_class_n": int(present.min()),
                    "reliable": bool(present.min() >= MIN_CLASS),
                }
                res = {}
                for name, lp in self.logp.items():
                    point, draws = balanced_draws(y, lp[m].argmax(1), self.cid[m], self.weights)
                    res[name] = ({"bal_acc": point}, {"bal_acc": draws})
                rows += interval_rows(res, SUBGROUP_SYSTEMS, keys)
                paired += paired_rows(res, SUBGROUP_PAIRS, keys)
        return rows, paired


def interval_rows(results: dict, names: list[str], keys: dict) -> list[dict]:
    rows = []
    for name in names:
        r = combine(results, name)
        if r is None:
            continue
        for m, v in r[0].items():
            lo, hi, _ = summarise(r[1][m])
            rows.append({**keys, "system": name, "metric": m, "est": v, "lo": lo, "hi": hi})
    return rows


def paired_rows(results: dict, pairs: list[tuple[str, str]], keys: dict) -> list[dict]:
    rows = []
    for a, b in pairs:
        ra, rb = combine(results, a), combine(results, b)
        if ra is None or rb is None:
            continue
        for m in ra[0]:
            lo, hi, p = summarise(ra[1][m] - rb[1][m])
            rows.append({**keys, "system": a, "reference": b, "metric": m, "diff": ra[0][m] - rb[0][m], "lo": lo, "hi": hi, "p": p})
    return rows


def with_holm(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if len(df):
        df["p_holm"] = df.groupby(by)["p"].transform(lambda s: stats.holm(s.to_numpy()))
    return df


def weights_for(n_clusters: int, boot: int, seed: int) -> np.ndarray:
    return stats.bootstrap_weights(n_clusters, boot, seed).astype(np.float32)


def run(cfg, folds: list[int] | None = None) -> None:
    started = time.time()
    folds = list(range(cfg.groups.folds)) if folds is None else list(folds)
    folder = cfg.out / "clinical"
    boot = cfg.smoke.bootstrap if cfg.is_smoke else cfg.stats.bootstrap
    names = [n for n in SYSTEMS if poolmod.available(cfg.out, cfg.raw["pools"][POOLS[n][0]], folds)]
    skipped = [n for n in SYSTEMS if n not in names]
    print(f"clinical: systems {names}, skipped (pools not available) {skipped}")
    preds = {n: predict(cfg, cfg.raw["pools"][POOLS[n][0]], folds) for n in names}

    meta = poolmod.folds_table()
    info = pd.read_csv(store.DATA / "isic2019" / "ISIC_2019_Training_Metadata.csv").set_index("image").loc[meta.image]
    idx = preds[names[0]][0]
    _, gid = np.unique(meta.group.to_numpy(), return_inverse=True)
    sets = {
        IN_DISTRIBUTION: Scored(
            meta.y.to_numpy().astype(int)[idx],
            gid[idx],
            weights_for(int(gid.max()) + 1, boot, cfg.stats.seed),
            {n: p[1] for n, p in preds.items()},
            list(range(K)),
        )
    }
    fold_mean = []
    for ext in cfg.data.external:
        y, keep, labels = poolmod.external_table(ext)
        table = pd.read_parquet(store.CACHE / f"{ext}.parquet")
        _, cid = np.unique(table[CLUSTERS[ext]].astype(str).to_numpy()[keep], return_inverse=True)
        sets[ext] = Scored(
            y[keep],
            cid,
            weights_for(int(cid.max()) + 1, boot, cfg.stats.seed),
            {n: restrict(fold_mean_logp(p[2][ext]), labels)[keep] for n, p in preds.items()},
            labels,
        )
        accs = {
            n: [balanced_accuracy(np.asarray(labels)[lp[:, labels].argmax(1)][keep], y[keep]) for lp in p[2][ext]] for n, p in preds.items()
        }
        for name in SYSTEMS + SEED_MEANS:
            parts = name.split("|")
            if all(q in accs for q in parts):
                fold_mean.append({"set": ext, "system": name, "fold_mean_bal_acc": float(np.mean([np.mean(accs[q]) for q in parts]))})

    rows, paired = [], []
    for set_name, s in sets.items():
        res = s.results()
        keys = {
            "set": set_name,
            "n": len(s.y),
            "clusters": len(np.unique(s.cid)),
            "n_mel": int((s.y == MEL).sum()),
            "n_malignant": int(np.isin(s.y, MALIGNANT).sum()),
        }
        rows += interval_rows(res, SYSTEMS + SEED_MEANS, keys)
        paired += paired_rows(res, PAIRS, keys)
        print(f"clinical: {set_name} scored in {time.time() - started:.0f}s")
    rows, paired = pd.DataFrame(rows), pd.DataFrame(paired)
    bal = rows[rows.metric == "bal_acc"].merge(pd.DataFrame(fold_mean), on=["set", "system"], how="left")
    store.save_table(folder / "balanced_accuracy.csv", bal)
    store.save_table(folder / "balanced_accuracy_paired.csv", with_holm(paired[paired.metric == "bal_acc"].copy(), ["set"]))
    store.save_table(folder / "operating_points.csv", rows[rows.metric != "bal_acc"])
    store.save_table(folder / "operating_points_paired.csv", with_holm(paired[paired.metric != "bal_acc"].copy(), ["set", "metric"]))

    isic = sets[IN_DISTRIBUTION]
    rows_meta = info.iloc[idx]
    sub, sub_paired = isic.subgroups(
        IN_DISTRIBUTION,
        {"age": age_band(rows_meta.age_approx), "sex": category(rows_meta.sex), "site": site_group(rows_meta.anatom_site_general)},
    )
    pad = pd.read_parquet(store.CACHE / "pad_ufes.parquet")
    keep = poolmod.external_table("pad_ufes")[1]
    s2, p2 = sets["pad_ufes"].subgroups("pad_ufes", {"fitzpatrick": fitzpatrick_band(pad.fitspatrick.to_numpy()[keep])})
    store.save_table(folder / "subgroups.csv", pd.DataFrame(sub + s2))
    store.save_table(folder / "subgroups_paired.csv", pd.DataFrame(sub_paired + p2))
    store.save_json(
        folder / "run.json",
        {
            "calibration": CALIBRATION,
            "bootstrap": boot,
            "seed": cfg.stats.seed,
            "folds": folds,
            "systems": names,
            "skipped": skipped,
            "clusters": {IN_DISTRIBUTION: "folds.parquet group", **CLUSTERS},
            "thresholds": "chosen on the evaluated data in every resample (optimistic, not pre-specified)",
            "external_predictor": "mean of fold-model log-probs, renormalised over the labels the set covers, near-duplicates removed",
            "seconds": round(time.time() - started),
        },
    )
    print(f"clinical: done in {time.time() - started:.0f}s")
