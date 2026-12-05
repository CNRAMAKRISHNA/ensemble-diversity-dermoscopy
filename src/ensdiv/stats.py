import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ensdiv import config, store
from ensdiv import pool as poolmod
from ensdiv.ensemble import load_oof
from ensdiv.evaluate import CLASSES, ECE_BINS, ece_bins

K = len(CLASSES)
BOOT_METRICS = ["bal_acc", "macro_f1", "acc", "nll", "bal_nll", "ece"]
PRIMARY = [
    (("mixed", "greedy_balanced"), ("mixed", "uniform_bias")),
    (("mixed", "greedy_balanced"), ("single_convnext_b", "best_single")),
    (("mixed", "greedy_balanced"), ("single_dinov2_b", "best_single")),
    (("mixed", "greedy_balanced"), ("trio_s0", "uniform_bias")),
    (("mixed", "greedy_balanced"), ("fine_tuned", "uniform_bias")),
]
LEAKAGE = [("frozen4", ["frozen4_lesion", "frozen4_image"]), ("trio_s0", ["trio_s0_image"])]
LEAKAGE_METHOD = "uniform_bias"


def bootstrap_weights(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_groups) resample counts of groups drawn with replacement."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(n_boot)]).astype(np.float64)


def suff_stats(logp: np.ndarray, y: np.ndarray, gid: np.ndarray, n_groups: int) -> np.ndarray:
    """per-group sums (n, correct, predicted, nll per class, ece bin count, hits, confidence);
    any resample's metrics are weights @ stats."""
    pred = logp.argmax(1)
    conf = np.exp(logp.max(1))
    hit = (pred == y).astype(float)
    nll = -logp[np.arange(len(y)), y]
    bins = ece_bins(conf)

    def grid(weights, cell, width):
        return np.bincount(gid * width + cell, weights=weights, minlength=n_groups * width).reshape(n_groups, width)

    one = np.ones(len(y))
    return np.hstack(
        [
            grid(one, y, K),
            grid(hit, y, K),
            grid(one, pred, K),
            grid(nll, y, K),
            grid(one, bins, ECE_BINS),
            grid(hit, bins, ECE_BINS),
            grid(conf, bins, ECE_BINS),
        ]
    )


def metrics_from_stats(t: np.ndarray) -> dict:
    n, corr, pc, nll = (t[..., i * K : (i + 1) * K] for i in range(4))
    rest = t[..., 4 * K :]
    bh, bc = rest[..., ECE_BINS : 2 * ECE_BINS], rest[..., 2 * ECE_BINS :]
    present = n > 0
    safe = np.maximum(n, 1)
    den = pc + n
    return {
        "bal_acc": (corr / safe * present).sum(-1) / present.sum(-1),
        "macro_f1": np.where(den > 0, 2 * corr / np.maximum(den, 1), 0).mean(-1),
        "acc": corr.sum(-1) / n.sum(-1),
        "nll": nll.sum(-1) / n.sum(-1),
        "bal_nll": (nll / safe * present).sum(-1) / present.sum(-1),
        "ece": np.abs(bh - bc).sum(-1) / n.sum(-1),
    }


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def interval(draws: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def bootstrap_p(diff: np.ndarray) -> float:
    return float(min(1.0, 2 * (min((diff <= 0).sum(), (diff >= 0).sum()) + 1) / (len(diff) + 1)))


class Data:
    def __init__(self, cfg, folds: list[int]):
        meta = poolmod.folds_table()
        self.y = meta.y.to_numpy().astype(int)
        _, self.gid = np.unique(meta.group.to_numpy(), return_inverse=True)
        self.n_groups = int(self.gid.max()) + 1
        boot = cfg.smoke.bootstrap if cfg.is_smoke else cfg.stats.bootstrap
        self.weights = bootstrap_weights(self.n_groups, boot, cfg.stats.seed)
        self.preds = {}
        for pool in cfg.ensemble.pools:
            pool_folds = poolmod.folds_for(cfg, cfg.raw["pools"][pool], folds)
            for method in cfg.ensemble.methods:
                if all((cfg.out / "ensemble" / pool / method / f"fold{k}" / "pred.npz").exists() for k in pool_folds):
                    self.preds[(pool, method)] = load_oof(cfg.out, pool, method, pool_folds)
        self.tables = {n: poolmod.external_table(n) for n in cfg.data.external}

    def stats(self, key: tuple, rows: np.ndarray | None = None) -> np.ndarray:
        idx, logp, _ = self.preds[key]
        if rows is not None:
            keep = np.searchsorted(idx, rows)
            idx, logp = idx[keep], logp[keep]
        return suff_stats(logp, self.y[idx], self.gid[idx], self.n_groups)

    def common(self, a: tuple, b: tuple) -> np.ndarray:
        return np.intersect1d(self.preds[a][0], self.preds[b][0])

    def interval_rows(self, key: tuple) -> list[dict]:
        s = self.stats(key)
        point = metrics_from_stats(s.sum(0))
        draws = metrics_from_stats(self.weights @ s)
        rows = []
        for m in BOOT_METRICS:
            lo, hi = interval(draws[m])
            rows.append({"pool": key[0], "method": key[1], "metric": m, "est": float(point[m]), "lo": lo, "hi": hi})
        return rows

    def paired_rows(self, a: tuple, b: tuple) -> list[dict]:
        common = self.common(a, b)
        sa, sb = self.stats(a, common), self.stats(b, common)
        point_a, point_b = metrics_from_stats(sa.sum(0)), metrics_from_stats(sb.sum(0))
        da, db = metrics_from_stats(self.weights @ sa), metrics_from_stats(self.weights @ sb)
        rows = []
        for m in BOOT_METRICS:
            d = da[m] - db[m]
            lo, hi = interval(d)
            rows.append(
                {
                    "pool": a[0],
                    "method": a[1],
                    "ref_pool": b[0],
                    "ref_method": b[1],
                    "metric": m,
                    "diff": float(point_a[m] - point_b[m]),
                    "lo": lo,
                    "hi": hi,
                    "p": bootstrap_p(d),
                    "rows": len(common),
                }
            )
        return rows

    def mcnemar_rows(self, a: tuple, b: tuple) -> list[dict]:
        rows = []
        for name, (y, keep, labels) in self.tables.items():
            if name not in self.preds[a][2] or name not in self.preds[b][2]:
                continue

            ca = _correct(self.preds[a][2][name], y, keep, labels)
            cb = _correct(self.preds[b][2][name], y, keep, labels)
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            total = only_a + only_b
            p = float(binomtest(min(only_a, only_b), total, 0.5).pvalue) if total else 1.0
            rows.append(
                {
                    "pool": a[0],
                    "method": a[1],
                    "ref_pool": b[0],
                    "ref_method": b[1],
                    "set": name,
                    "only_method": only_a,
                    "only_ref": only_b,
                    "p": p,
                }
            )
        return rows


def _correct(logp: np.ndarray, y: np.ndarray, keep: np.ndarray, labels: list[int]) -> np.ndarray:
    pred = np.asarray(labels)[logp[:, labels].argmax(1)]
    return (pred == y)[keep]


def _with_holm(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if len(df):
        df["p_holm"] = df.groupby(by)["p"].transform(lambda s: holm(s.to_numpy()))
    return df


def _leakage(data: Data) -> pd.DataFrame:
    rows = []
    for base, others in LEAKAGE:
        keys = [(p, LEAKAGE_METHOD) for p in [base, *others]]
        if any(k not in data.preds for k in keys):
            print(f"stats: skip leakage family {base}, predictions missing")
            continue
        for k in keys:
            for r in data.interval_rows(k):
                rows.append({"family": base, **r, "diff": 0.0 if k == keys[0] else np.nan, "diff_lo": np.nan, "diff_hi": np.nan})
        for k in keys[1:]:
            for r in data.paired_rows(k, keys[0]):
                hit = next(x for x in rows if x["pool"] == k[0] and x["metric"] == r["metric"] and x["family"] == base)
                hit.update({"diff": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"]})
    return pd.DataFrame(rows)


def run(cfg, folds: list[int]) -> None:
    folder = cfg.out / "stats"
    manifests = [cfg.out / "ensemble" / p / "manifest.json" for p in cfg.ensemble.pools]
    keys = [store.load_json(m)["key"] if m.exists() else None for m in manifests]
    boot = cfg.smoke.bootstrap if cfg.is_smoke else cfg.stats.bootstrap
    key = config.key("stats", folds, keys, cfg.raw["stats"], boot, cfg.ensemble.methods)
    if store.is_done(folder, key, cfg.force):
        print("stats: cached")
        return
    started = time.time()
    data = Data(cfg, folds)
    if not data.preds:
        print("stats: no ensemble predictions yet")
        return
    ref = cfg.stats.reference
    ci, paired, mcnemar = [], [], []
    for key_ in data.preds:
        ci += data.interval_rows(key_)
        if key_[1] != ref and (key_[0], ref) in data.preds:
            paired += data.paired_rows(key_, (key_[0], ref))
            mcnemar += data.mcnemar_rows(key_, (key_[0], ref))
    primary, primary_mc = [], []
    for a, b in PRIMARY:
        if a in data.preds and b in data.preds:
            primary += data.paired_rows(a, b)
            primary_mc += data.mcnemar_rows(a, b)
        else:
            print(f"stats: skip primary {a} vs {b}, predictions missing")
    tables = {
        "ci": pd.DataFrame(ci),
        "paired": _with_holm(pd.DataFrame(paired), ["pool", "metric"]),
        "primary": _with_holm(pd.DataFrame(primary), ["metric"]),
        "leakage": _leakage(data),
        "mcnemar": _with_holm(pd.DataFrame(mcnemar), ["pool", "set"]),
        "primary_mcnemar": _with_holm(pd.DataFrame(primary_mc), ["set"]),
    }
    for name, df in tables.items():
        if len(df):
            store.save_table(folder / f"{name}.csv", df)
    store.mark_done(folder, key, started)
    print(
        f"stats: {len(data.preds)} pool-method predictions, bootstrap={boot}, "
        f"tables={[n for n, d in tables.items() if len(d)]} in {time.time() - started:.0f}s"
    )
