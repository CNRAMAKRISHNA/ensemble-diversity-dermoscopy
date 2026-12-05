import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from scipy.stats import rankdata

from ensdiv import calibrate, config, store
from ensdiv import pool as poolmod
from ensdiv.evaluate import CLASSES, decomposition, member_keys, per_class_mean

CALS = ("raw", "T", "b", "Tb")
K = len(CLASSES)


def calibrated_logits(inner: np.ndarray, y_inner: np.ndarray, others: dict[str, np.ndarray], l2: float = 1e-3) -> dict:
    """member logits per calibration (raw, T, b, Tb), fitted on inner only: {cal: {data name: logits}} including the inner data itself."""
    data = {"inner": inner, **others}
    out = {"raw": data}
    for mode in ("T", "b", "Tb"):
        params = calibrate.fit_members(inner, y_inner, mode, True, l2)
        out[mode] = {name: calibrate.apply_members(z, params) for name, z in data.items()}
    return out


def shapley(d_raw: float, d_t: float, d_b: float, d_tb: float) -> dict:
    """split d_raw - d_tb into temperature and bias parts, averaging both orders of the 2x2 table."""
    t = 0.5 * ((d_raw - d_t) + (d_b - d_tb))
    b = 0.5 * ((d_t - d_tb) + (d_raw - d_b))
    return {"shapley_T": t, "shapley_b": b}


def _rows(scope: str, data: str, cal: str, dec: dict, y: np.ndarray) -> list[dict]:
    per = {name: per_class_mean(dec[name], y) for name in ("member_ce", "ens_ce", "div")}
    count = np.bincount(y, minlength=K)
    rows = []
    for c in range(K):
        rows.append({"scope": scope, "data": data, "cal": cal, "cls": CLASSES[c], "n": int(count[c]), **{k: v[c] for k, v in per.items()}})
    rows.append(
        {"scope": scope, "data": data, "cal": cal, "cls": "balanced", "n": len(y), **{k: float(np.nanmean(v)) for k, v in per.items()}}
    )
    for r in rows:
        r["rel_div"] = r["div"] / r["member_ce"]
    return rows


def _summary(table: pd.DataFrame) -> dict:
    out = {}
    bal = table[table.cls == "balanced"]
    for (scope, data), g in bal.groupby(["scope", "data"]):
        d = g.set_index("cal")
        entry = {f"D_{c}": float(d.loc[c, "div"]) for c in CALS}
        entry.update({"member_ce_raw": float(d.loc["raw", "member_ce"]), "ens_ce_raw": float(d.loc["raw", "ens_ce"])})
        entry.update({k: float(v) for k, v in shapley(entry["D_raw"], entry["D_T"], entry["D_b"], entry["D_Tb"]).items()})
        out.setdefault(scope, {})[data] = entry
    return out


def pool_table(cfg, ids: list[str], folds: list[int]) -> pd.DataFrame:
    rows = []
    pooled = {}
    for k in folds:
        p = poolmod.load(cfg.out, ids, k)
        cal = calibrated_logits(p.inner, p.y_inner, {"test": p.test})
        for c in CALS:
            for data, y in (("test", p.y_test), ("inner", p.y_inner)):
                z = cal[c][data]
                rows += _rows(f"fold{k}", data, c, decomposition(z, y), y)
                pooled.setdefault((data, c), []).append((z, y))
    for (data, c), parts in pooled.items():
        z = np.concatenate([a for a, _ in parts])
        y = np.concatenate([b for _, b in parts])
        rows += _rows("oof", data, c, decomposition(z, y), y)
    return pd.DataFrame(rows)


def _run_pool(cfg, name: str, ids: list[str], folds: list[int]) -> None:
    folds = poolmod.folds_for(cfg, ids, folds)
    if len(ids) < 2:
        print(f"diversity: skip {name}, one member")
        return
    if not poolmod.available(cfg.out, ids, folds):
        print(f"diversity: skip {name}, members not all available for folds {folds}")
        return
    folder = cfg.out / "diversity" / name
    key = config.key("diversity", ids, folds, member_keys(cfg.out, ids, folds))
    if store.is_done(folder, key, cfg.force):
        print(f"diversity: {name} cached")
        return
    started = time.time()
    table = pool_table(cfg, ids, folds)
    summary = {"pool": name, "members": ids, "folds": folds, "scopes": _summary(table)}
    store.save_table(folder / "table.csv", table)
    store.save_json(folder / "summary.json", summary)
    store.mark_done(folder, key, started)
    s = summary["scopes"]["oof"]["test"]
    print(
        f"diversity: {name} M={len(ids)} oof test D raw={s['D_raw']:.4f} T={s['D_T']:.4f} b={s['D_b']:.4f} Tb={s['D_Tb']:.4f} "
        f"in {time.time() - started:.0f}s"
    )


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(control)
    c = np.corrcoef([rx, ry, rz])
    return float((c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2)))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def sample_subsets(m: int, count: int, sizes: list[int], seed: int) -> list[np.ndarray]:
    """distinct random subsets; the size is drawn uniformly, then the members."""
    rng = np.random.default_rng(seed)
    hi = min(sizes[1], m)
    lo = min(sizes[0], hi)
    seen, out = set(), []
    for _ in range(100 * count):
        idx = tuple(sorted(rng.choice(m, int(rng.integers(lo, hi + 1)), replace=False).tolist()))
        if idx not in seen:
            seen.add(idx)
            out.append(np.array(idx))
        if len(out) == count:
            break
    return out


def _halves(groups: np.ndarray, seed: int) -> np.ndarray:
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(len(ug))
    chosen = ug[perm[: len(ug) // 2]]
    return np.isin(groups, chosen)


def _class_means(total: np.ndarray, count: np.ndarray) -> float:
    return float((total[count > 0] / count[count > 0]).mean())


def subset_rows(cfg, ids: list[str], folds: list[int]) -> pd.DataFrame:
    """non-circular protocol: recalibrate on inner, D on test half b, gain on test half c, split by group."""
    meta = poolmod.folds_table()
    groups = meta.group.to_numpy()
    n_sub = cfg.smoke.subsets if cfg.is_smoke else cfg.diversity.subsets
    subsets = sample_subsets(len(ids), n_sub, cfg.diversity.subset_sizes, cfg.diversity.seed)
    S, M = len(subsets), len(ids)
    d_raw, d_cal = np.zeros((S, K)), np.zeros((S, K))
    nb = np.zeros(K)
    ens_hit, ens_ce = np.zeros((S, K)), np.zeros((S, K))
    mem_hit, mem_ce, mem_hit_b = np.zeros((M, K)), np.zeros((M, K)), np.zeros((M, K))
    nc = np.zeros(K)
    for k in folds:
        p = poolmod.load(cfg.out, ids, k)
        in_b = _halves(groups[p.test_idx], config.seed_for("subsets", cfg.diversity.seed, k))
        params = calibrate.fit_members(p.inner, p.y_inner, "Tb")
        lp_in = log_softmax(calibrate.apply_members(p.inner, params), -1)
        lp_te = log_softmax(calibrate.apply_members(p.test, params), -1)
        lp_raw = log_softmax(p.test, -1)
        yb, yc = p.y_test[in_b], p.y_test[~in_b]
        nb += np.bincount(yb, minlength=K)
        nc += np.bincount(yc, minlength=K)
        rows_c = np.arange(len(yc))
        for m in range(M):
            bias = calibrate.fit(lp_in[:, m], p.y_inner, "b")["b"]
            mem_hit_b[m] += np.bincount(yb[(lp_te[in_b][:, m] + bias).argmax(1) == yb], minlength=K)
            lp = log_softmax(lp_te[~in_b][:, m] + bias, -1)
            mem_hit[m] += np.bincount(yc[lp.argmax(1) == yc], minlength=K)
            mem_ce[m] += np.bincount(yc, weights=-lp[rows_c, yc], minlength=K)
        for s, idx in enumerate(subsets):
            d_raw[s] += np.bincount(yb, weights=-logsumexp(lp_raw[in_b][:, idx].mean(1), axis=1), minlength=K)
            d_cal[s] += np.bincount(yb, weights=-logsumexp(lp_te[in_b][:, idx].mean(1), axis=1), minlength=K)
            bias = calibrate.fit(lp_in[:, idx].mean(1), p.y_inner, "b")["b"]
            lp = log_softmax(lp_te[~in_b][:, idx].mean(1) + bias, -1)
            ens_hit[s] += np.bincount(yc[lp.argmax(1) == yc], minlength=K)
            ens_ce[s] += np.bincount(yc, weights=-lp[rows_c, yc], minlength=K)
    mem_acc = np.array([_class_means(h, nc) for h in mem_hit])
    mem_bce = np.array([_class_means(c, nc) for c in mem_ce])
    mem_acc_b = np.array([_class_means(h, nb) for h in mem_hit_b])
    rows = []
    for s, idx in enumerate(subsets):
        raw, cal = _class_means(d_raw[s], nb), _class_means(d_cal[s], nb)
        rows.append(
            {
                "subset": s,
                "size": len(idx),
                "members": "|".join(ids[i] for i in idx),
                "D_raw": raw,
                "D_cal": cal,
                "D_vac": raw - cal,
                "mean_member_bal_acc": mem_acc[idx].mean(),
                "mean_member_bal_ce": mem_bce[idx].mean(),
                "ens_bal_acc": _class_means(ens_hit[s], nc),
                "ens_bal_ce": _class_means(ens_ce[s], nc),
                "gain_acc": _class_means(ens_hit[s], nc) - mem_acc[idx].mean(),
                "gain_ce": mem_bce[idx].mean() - _class_means(ens_ce[s], nc),
                "best_member_bal_acc": mem_acc[idx[mem_acc_b[idx].argmax()]],
                "gain_best": _class_means(ens_hit[s], nc) - mem_acc[idx[mem_acc_b[idx].argmax()]],
                "gain_oracle": _class_means(ens_hit[s], nc) - mem_acc[idx].max(),
                "member_idx": [int(i) for i in idx],
            }
        )
    return pd.DataFrame(rows)


def _correlations(df: pd.DataFrame) -> dict:
    out = {}
    for target in ("gain_acc", "gain_ce"):
        for col in ("D_raw", "D_cal", "D_vac"):
            out[f"{target}~{col}"] = spearman(df[col].to_numpy(), df[target].to_numpy())
            out[f"{target}~{col}|member_bal_acc"] = partial_spearman(
                df[col].to_numpy(), df[target].to_numpy(), df.mean_member_bal_acc.to_numpy()
            )
    return out


def subset_summary(df: pd.DataFrame, n_members: int, boot: int, seed: int) -> dict:
    """spearman and partial spearman of gain vs diversity, with a bootstrap-over-members interval (subsets inside the resampled members)."""
    contains = np.zeros((len(df), n_members), bool)
    for s, idx in enumerate(df.member_idx):
        contains[s, idx] = True
    point = _correlations(df)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        drawn = np.zeros(n_members, bool)
        drawn[rng.integers(0, n_members, n_members)] = True
        inside = ~(contains & ~drawn).any(1)
        if inside.sum() >= 10:
            draws.append(_correlations(df[inside]))
    summary = {"subsets": len(df), "bootstrap_draws": len(draws), "correlations": {}}
    for name, v in point.items():
        vals = np.array([d[name] for d in draws])
        ok = vals[np.isfinite(vals)]
        ci = [float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))] if len(ok) else [np.nan, np.nan]
        summary["correlations"][name] = {"rho": v, "ci95": ci}
    return summary


def _run_subsets(cfg, folds: list[int]) -> None:
    name = cfg.diversity.subsets_pool
    ids = cfg.raw["pools"][name]
    if not poolmod.available(cfg.out, ids, folds):
        print(f"diversity: skip subsets of {name}, members not all available for folds {folds}")
        return
    folder = cfg.out / "diversity" / "subsets"
    boot = cfg.smoke.bootstrap if cfg.is_smoke else cfg.stats.bootstrap
    key = config.key("subsets", ids, folds, member_keys(cfg.out, ids, folds), cfg.raw["diversity"], boot, cfg.is_smoke)
    if store.is_done(folder, key, cfg.force):
        print("diversity: subsets cached")
        return
    started = time.time()
    df = subset_rows(cfg, ids, folds)
    summary = subset_summary(df, len(ids), boot, cfg.diversity.seed)
    summary.update({"pool": name, "members": ids})
    store.save_table(folder / "rows.csv", df.drop(columns="member_idx"))
    store.save_json(folder / "summary.json", summary)
    store.mark_done(folder, key, started)
    c = summary["correlations"]
    print(
        f"diversity: subsets {name} n={len(df)} gain_acc rho D_raw={c['gain_acc~D_raw']['rho']:.3f} D_cal={c['gain_acc~D_cal']['rho']:.3f} "
        f"D_vac={c['gain_acc~D_vac']['rho']:.3f} in {time.time() - started:.0f}s"
    )


def run(cfg, folds: list[int]) -> None:
    for name in cfg.diversity.pools:
        _run_pool(cfg, name, cfg.raw["pools"][name], folds)
    _run_subsets(cfg, folds)
