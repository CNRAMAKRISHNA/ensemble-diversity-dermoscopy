import time

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

from ensdiv import calibrate, config, diversity, ensemble, stats, store
from ensdiv import pool as poolmod
from ensdiv.evaluate import CLASSES, balanced_accuracy, balanced_ce, decomposition

K = len(CLASSES)
SHARE_POOLS = ["trio_s0", "fine_tuned", "mixed"]
SHARE_BOOT = 2000
LOW_PAIR = ("AK", "MEL")
CONTRASTS = [("NV", "AK"), ("NV", "MEL")]
STACK_POOL = "mixed"
GRID = np.logspace(-4, 2, 8)
MIN_ROWS = 10
MIN_DRAWS = 200


def share_draws(y, gid, n_groups, member_ce, div, weights) -> tuple[np.ndarray, np.ndarray]:
    """per-class share of member loss removed by averaging (sum div / sum member ce): point (k,) and group-bootstrap draws (b, k)."""

    def grid(v):
        return np.bincount(gid * K + y, weights=v, minlength=n_groups * K).reshape(n_groups, K)

    sm, sd = grid(member_ce), grid(div)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sd.sum(0) / sm.sum(0), (weights @ sd) / (weights @ sm)


def rank_summary(draws: np.ndarray, pair: tuple[int, int]) -> dict:
    """probability over draws that each class has the smallest share, and that the two smallest are exactly pair."""
    ok = np.isfinite(draws).all(1)
    d = draws[ok]
    order = np.argsort(d, 1)
    smallest = np.bincount(order[:, 0], minlength=d.shape[1]) / len(d)
    two = np.sort(order[:, :2], 1)
    hit = (two == np.sort(pair)).all(1)
    return {"p_smallest": smallest, "p_pair": float(hit.mean()), "draws": int(len(d))}


def partial_rank(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> float:
    """spearman of x and y after removing a linear fit on the ranks of every control from both ranks."""
    rx, ry = rankdata(x), rankdata(y)
    z = np.column_stack([np.ones(len(rx)), *[rankdata(c) for c in controls]])
    ex = rx - z @ np.linalg.lstsq(z, rx, rcond=None)[0]
    ey = ry - z @ np.linalg.lstsq(z, ry, rcond=None)[0]
    den = np.sqrt((ex**2).sum() * (ey**2).sum())
    return float((ex * ey).sum() / den) if den > 0 else np.nan


def member_bootstrap(contains: np.ndarray, fn, boot: int, seed: int, min_rows: int = MIN_ROWS) -> list[dict]:
    """fn on the rows whose members all lie in a resample of members, as in diversity.subset_summary; skips draws with too few rows."""
    rng = np.random.default_rng(seed)
    m = contains.shape[1]
    draws = []
    for _ in range(boot):
        drawn = np.zeros(m, bool)
        drawn[rng.integers(0, m, m)] = True
        inside = ~(contains & ~drawn).any(1)
        if inside.sum() >= min_rows:
            draws.append(fn(inside))
    return draws


def summarise(point: dict, draws: list[dict], scope: str) -> list[dict]:
    rows = []
    for name, v in point.items():
        vals = np.array([d[name] for d in draws]) if draws else np.array([])
        vals = vals[np.isfinite(vals)]
        lo, hi = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) >= MIN_DRAWS else (np.nan, np.nan)
        rows.append({"scope": scope, "stat": name, "rho": v, "lo": lo, "hi": hi, "draws": len(vals)})
    return rows


def fit_stack(lp: np.ndarray, y: np.ndarray, l2: float, scale: bool = False, balanced: bool = True, steps: int = 300):
    """ensemble.stacking with its l2 as an argument; scale standardises features on the fitting rows, balanced=False drops class weights.
    returns predict and the final gradient norm."""
    x = lp.reshape(len(lp), -1)
    mu, sd = (x.mean(0), x.std(0) + 1e-8) if scale else (np.zeros(x.shape[1]), np.ones(x.shape[1]))
    xt = torch.as_tensor((x - mu) / sd, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    lin = torch.nn.Linear(xt.shape[1], lp.shape[-1]).double()
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)

    def loss():
        return calibrate.balanced_cross_entropy(lin(xt), yt, balanced) + l2 * lin.weight.pow(2).sum()

    calibrate.lbfgs(list(lin.parameters()), loss, steps)
    lin.zero_grad()
    loss().backward()
    grad = float(torch.cat([p.grad.flatten() for p in lin.parameters()]).norm())

    def predict(v):
        z = (v.reshape(len(v), -1) - mu) / sd
        with torch.no_grad():
            return log_softmax(lin(torch.as_tensor(z, dtype=torch.float64)).numpy(), -1)

    return predict, grad


def choose_l2(lp, y, groups, grid, seed: int, scale: bool = False) -> pd.DataFrame:
    """5-fold group cross-validation (stratified by class) inside one inner split: balanced log loss and accuracy per l2."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    rows = []
    for j, (tr, va) in enumerate(cv.split(lp, y, groups)):
        for l2 in grid:
            predict, _ = fit_stack(lp[tr], y[tr], l2, scale)
            out = predict(lp[va])
            rows.append({"split": j, "l2": l2, "bal_ce": balanced_ce(out, y[va]), "bal_acc": balanced_accuracy(out.argmax(1), y[va])})
    return pd.DataFrame(rows).groupby("l2", as_index=False)[["bal_ce", "bal_acc"]].mean()


def _shares(cfg, folds, y_all, gid, n_groups, weights) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    share_rows, contrast_rows, ranks = [], [], {}
    pair = tuple(CLASSES.index(c) for c in LOW_PAIR)
    for name in SHARE_POOLS:
        ids = cfg.raw["pools"][name]
        parts = {c: [] for c in ("raw", "Tb")}
        for k in poolmod.folds_for(cfg, ids, folds):
            p = poolmod.load(cfg.out, ids, k)
            cal = diversity.calibrated_logits(p.inner, p.y_inner, {"test": p.test})
            for c in parts:
                d = decomposition(cal[c]["test"], p.y_test)
                parts[c].append((p.test_idx, d["member_ce"], d["div"]))
        for c, chunks in parts.items():
            idx = np.concatenate([a for a, _, _ in chunks])
            point, draws = share_draws(
                y_all[idx],
                gid[idx],
                n_groups,
                np.concatenate([b for _, b, _ in chunks]),
                np.concatenate([d for _, _, d in chunks]),
                weights,
            )
            r = rank_summary(draws, pair)
            order = np.argsort(point)
            ranks[f"{name}|{c}"] = {
                "order_smallest_first": [CLASSES[j] for j in order],
                f"p_two_smallest_{'_'.join(LOW_PAIR)}": r["p_pair"],
                "draws": r["draws"],
            }
            for j in range(K):
                lo, hi = stats.interval(draws[:, j][np.isfinite(draws[:, j])])
                share_rows.append(
                    {
                        "pool": name,
                        "cal": c,
                        "cls": CLASSES[j],
                        "share": float(point[j]),
                        "lo": lo,
                        "hi": hi,
                        "rank": int(np.flatnonzero(order == j)[0]) + 1,
                        "p_smallest": float(r["p_smallest"][j]),
                    }
                )
            for a, b in CONTRASTS:
                ia, ib = CLASSES.index(a), CLASSES.index(b)
                d = draws[:, ia] - draws[:, ib]
                d = d[np.isfinite(d)]
                lo, hi = stats.interval(d)
                contrast_rows.append(
                    {
                        "pool": name,
                        "cal": c,
                        "contrast": f"{a}-{b}",
                        "diff": float(point[ia] - point[ib]),
                        "lo": lo,
                        "hi": hi,
                        "p": stats.bootstrap_p(d),
                    }
                )
            print(f"weak_classes: shares {name} {c} order={ranks[f'{name}|{c}']['order_smallest_first']} p_pair={r['p_pair']:.3f}")
    return pd.DataFrame(share_rows), pd.DataFrame(contrast_rows), ranks


def _member_acc_oof(cfg, ids, folds) -> np.ndarray:
    hits, ys = [[] for _ in ids], []
    for k in folds:
        p = poolmod.load(cfg.out, ids, k)
        lp_in, lp_te = log_softmax(p.inner, -1), log_softmax(p.test, -1)
        ys.append(p.y_test)
        for m in range(len(ids)):
            hits[m].append(ensemble.uniform_bias(lp_in[:, [m]], p.y_inner, cfg).predict(lp_te[:, [m]]).argmax(1))
    y = np.concatenate(ys)
    return np.array([balanced_accuracy(np.concatenate(h), y) for h in hits])


def _pair_stats(df: pd.DataFrame) -> dict:
    d, gap = df.div_cal.to_numpy(), df.gap.to_numpy()
    out = {"div~gap": diversity.spearman(d, gap)}
    for target in ("gain_mean", "gain_best"):
        g = df[target].to_numpy()
        out[f"{target}~gap"] = diversity.spearman(gap, g)
        out[f"{target}~div"] = diversity.spearman(d, g)
        out[f"{target}~div|gap"] = diversity.partial_spearman(d, g, gap)
        out[f"{target}~div|gap,mean_acc"] = partial_rank(d, g, [gap, df.mean_acc.to_numpy()])
    return out


def _pairs(cfg, folds, boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ids = cfg.raw["pools"]["mixed"]
    acc = _member_acc_oof(cfg, ids, folds)
    df = pd.read_csv(cfg.out / "analysis" / "pairs.csv")
    pos = {m: i for i, m in enumerate(ids)}
    ia, ib = df.a.map(pos).to_numpy(), df.b.map(pos).to_numpy()
    df = df.assign(acc_a=acc[ia], acc_b=acc[ib], gap=np.abs(acc[ia] - acc[ib]))
    check = {"max_abs_mean_acc_mismatch": float(np.abs(0.5 * (df.acc_a + df.acc_b) - df.mean_acc).max())}
    contains = np.zeros((len(df), len(ids)), bool)
    contains[np.arange(len(df)), ia] = True
    contains[np.arange(len(df)), ib] = True
    draws = member_bootstrap(contains, lambda inside: _pair_stats(df[inside]), boot, cfg.diversity.seed)
    return df, pd.DataFrame(summarise(_pair_stats(df), draws, "pairs")), check


def _subset_member_acc(cfg, ids, folds) -> np.ndarray:
    """each member's balanced accuracy on test half c, exactly as diversity.subset_rows computes mem_acc."""
    groups = poolmod.folds_table().group.to_numpy()
    hit, nc = np.zeros((len(ids), K)), np.zeros(K)
    for k in folds:
        p = poolmod.load(cfg.out, ids, k)
        in_b = diversity._halves(groups[p.test_idx], config.seed_for("subsets", cfg.diversity.seed, k))
        params = calibrate.fit_members(p.inner, p.y_inner, "Tb")
        lp_in = log_softmax(calibrate.apply_members(p.inner, params), -1)
        lp_te = log_softmax(calibrate.apply_members(p.test, params), -1)
        yc = p.y_test[~in_b]
        nc += np.bincount(yc, minlength=K)
        for m in range(len(ids)):
            bias = calibrate.fit(lp_in[:, m], p.y_inner, "b")["b"]
            pred = log_softmax(lp_te[~in_b][:, m] + bias, -1).argmax(1)
            hit[m] += np.bincount(yc[pred == yc], minlength=K)
    return np.array([diversity._class_means(h, nc) for h in hit])


def _subset_stats(df: pd.DataFrame, pooled: bool) -> dict:
    d, spread, mean_acc = df.D_cal.to_numpy(), df.spread.to_numpy(), df.mean_member_bal_acc.to_numpy()
    out = {"D_cal~spread": diversity.spearman(d, spread)}
    for target in ("gain_acc", "gain_best"):
        g = df[target].to_numpy()
        out[f"{target}~spread"] = diversity.spearman(spread, g)
        out[f"{target}~D_cal"] = diversity.spearman(d, g)
        out[f"{target}~D_cal|spread"] = diversity.partial_spearman(d, g, spread)
        out[f"{target}~D_cal|spread,mean_acc"] = partial_rank(d, g, [spread, mean_acc])
        if pooled:
            size = df["size"].to_numpy()
            out[f"{target}~D_cal|size"] = diversity.partial_spearman(d, g, size)
            out[f"{target}~D_cal|spread,size"] = partial_rank(d, g, [spread, size])
            out[f"{target}~D_cal|spread,size,mean_acc"] = partial_rank(d, g, [spread, size, mean_acc])
    return out


def _subsets(cfg, folds, boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ids = cfg.raw["pools"][cfg.diversity.subsets_pool]
    acc = _subset_member_acc(cfg, ids, folds)
    df = pd.read_csv(cfg.out / "diversity" / "subsets" / "rows.csv")
    pos = {m: i for i, m in enumerate(ids)}
    members = [[pos[m] for m in s.split("|")] for s in df.members]
    df = df.assign(
        spread=[acc[i].max() - acc[i].min() for i in members],
        recomputed_mean=[acc[i].mean() for i in members],
    )
    check = {"max_abs_mean_member_acc_mismatch": float(np.abs(df.recomputed_mean - df.mean_member_bal_acc).max())}
    contains = np.zeros((len(df), len(ids)), bool)
    for s, i in enumerate(members):
        contains[s, i] = True
    rows = summarise(
        _subset_stats(df, True),
        member_bootstrap(contains, lambda inside: _subset_stats(df[inside], True), boot, cfg.diversity.seed),
        "pooled",
    )
    for size, g in df.groupby("size"):
        sub = contains[g.index.to_numpy()]
        draws = member_bootstrap(sub, lambda inside, g=g: _subset_stats(g[inside], False), boot, cfg.diversity.seed)
        rows += summarise(_subset_stats(g, False), draws, f"size{size}")
    return df.drop(columns="recomputed_mean"), pd.DataFrame(rows), check


def _oof(chunks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    idx = np.concatenate([a for a, _ in chunks])
    order = np.argsort(idx, kind="stable")
    return idx[order], np.concatenate([b for _, b in chunks])[order]


def _stacking(cfg, folds, y_all, gid, n_groups, weights) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = cfg.raw["pools"][STACK_POOL]
    groups = poolmod.folds_table().group.to_numpy()
    l2 = cfg.ensemble.l2
    preds, cv_rows, path_rows, fold_rows = {}, [], [], []

    def add(name, idx, out):
        preds.setdefault(name, []).append((idx, out))

    for k in poolmod.folds_for(cfg, ids, folds):
        started = time.time()
        p = poolmod.load(cfg.out, ids, k)
        lp_in, lp_te = log_softmax(p.inner, -1), log_softmax(p.test, -1)
        add("uniform_bias", p.test_idx, ensemble.uniform_bias(lp_in, p.y_inner, cfg).predict(lp_te))
        add("stacking_ensemble_py", p.test_idx, ensemble.stacking(lp_in, p.y_inner, cfg).predict(lp_te))
        for name, kw in {
            "stacking_cfg": {},
            "stacking_cfg_unweighted": {"balanced": False},
            "stacking_cfg_long": {"steps": 3000},
            "stacking_cfg_scaled": {"scale": True},
        }.items():
            predict, grad = fit_stack(lp_in, p.y_inner, l2, **kw)
            add(name, p.test_idx, predict(lp_te))
            fold_rows.append(
                {
                    "fold": k,
                    "variant": name,
                    "l2": l2,
                    "grad_norm": grad,
                    "inner_bal_acc": balanced_accuracy(predict(lp_in).argmax(1), p.y_inner),
                }
            )
        for scale in (False, True):
            tag = "scaled" if scale else "raw"
            cv = choose_l2(lp_in, p.y_inner, groups[p.inner_idx], GRID, config.seed_for("review_weak", k), scale)
            for crit, col, best in (("ce", "bal_ce", cv.bal_ce.idxmin()), ("acc", "bal_acc", cv.bal_acc.idxmax())):
                chosen = float(cv.l2[best])
                predict, _ = fit_stack(lp_in, p.y_inner, chosen, scale)
                add(f"stacking_tuned_{crit}_{tag}", p.test_idx, predict(lp_te))
                fold_rows.append({"fold": k, "variant": f"stacking_tuned_{crit}_{tag}", "l2": chosen, "criterion": col})
            cv_rows += [{"fold": k, "features": tag, **r} for r in cv.to_dict("records")]
            for value in GRID:
                predict, grad = fit_stack(lp_in, p.y_inner, value, scale)
                out = predict(lp_te)
                path_rows.append(
                    {
                        "fold": k,
                        "features": tag,
                        "l2": value,
                        "test_bal_acc": balanced_accuracy(out.argmax(1), p.y_test),
                        "test_bal_ce": balanced_ce(out, p.y_test),
                        "inner_bal_acc": balanced_accuracy(predict(lp_in).argmax(1), p.y_inner),
                        "grad_norm": grad,
                    }
                )
        print(f"weak_classes: stacking fold {k} in {time.time() - started:.0f}s")
    oof = {name: _oof(chunks) for name, chunks in preds.items()}
    ref_idx, ref_lp = oof["uniform_bias"]
    s_ref = stats.suff_stats(ref_lp, y_all[ref_idx], gid[ref_idx], n_groups)
    m_ref, d_ref = stats.metrics_from_stats(s_ref.sum(0)), stats.metrics_from_stats(weights @ s_ref)
    rows = []
    for name, (idx, lp) in oof.items():
        assert np.array_equal(idx, ref_idx)
        s = stats.suff_stats(lp, y_all[idx], gid[idx], n_groups)
        m, d = stats.metrics_from_stats(s.sum(0)), stats.metrics_from_stats(weights @ s)
        for metric in ("bal_acc", "bal_nll"):
            diff = d[metric] - d_ref[metric]
            lo, hi = stats.interval(diff)
            rows.append(
                {
                    "variant": name,
                    "metric": metric,
                    "est": float(m[metric]),
                    "diff_vs_uniform_bias": float(m[metric] - m_ref[metric]),
                    "lo": lo,
                    "hi": hi,
                    "p": stats.bootstrap_p(diff) if name != "uniform_bias" else np.nan,
                }
            )
        y = y_all[idx]
        pred = lp.argmax(1)
        rows += [{"variant": name, "metric": f"recall_{CLASSES[c]}", "est": float((pred[y == c] == c).mean())} for c in range(K)]
    path = (
        pd.DataFrame(path_rows)
        .groupby(["features", "l2"], as_index=False)[["test_bal_acc", "test_bal_ce", "inner_bal_acc", "grad_norm"]]
        .mean()
    )
    return pd.DataFrame(rows), pd.DataFrame(fold_rows), pd.DataFrame(cv_rows), path


def run(cfg, folds: list[int] | None = None) -> None:
    torch.set_num_threads(4)
    folds = list(range(cfg.groups.folds)) if folds is None else folds
    folder = cfg.out / "weak_classes"
    started = time.time()
    meta = poolmod.folds_table()
    y_all = meta.y.to_numpy().astype(int)
    _, gid = np.unique(meta.group.to_numpy(), return_inverse=True)
    n_groups = int(gid.max()) + 1
    weights = stats.bootstrap_weights(n_groups, cfg.stats.bootstrap, cfg.stats.seed)
    summary = {"share_bootstrap": SHARE_BOOT, "bootstrap": cfg.stats.bootstrap, "grid": GRID, "folds": folds}

    shares, contrasts, ranks = _shares(cfg, folds, y_all, gid, n_groups, weights[:SHARE_BOOT])
    store.save_table(folder / "shares.csv", shares)
    store.save_table(folder / "share_contrasts.csv", contrasts)
    summary["ranks"] = ranks

    pairs_df, pair_corr, pair_check = _pairs(cfg, folds, cfg.stats.bootstrap)
    store.save_table(folder / "pairs.csv", pairs_df)
    store.save_table(folder / "pairs_corr.csv", pair_corr)
    subsets_df, subset_corr, subset_check = _subsets(cfg, folds, cfg.stats.bootstrap)
    store.save_table(folder / "subsets.csv", subsets_df)
    store.save_table(folder / "subsets_corr.csv", subset_corr)
    summary["checks"] = {**pair_check, **subset_check}
    print(f"weak_classes: confound checks {summary['checks']}")

    stack, stack_folds, stack_cv, stack_path = _stacking(cfg, folds, y_all, gid, n_groups, weights)
    store.save_table(folder / "stacking.csv", stack)
    store.save_table(folder / "stacking_folds.csv", stack_folds)
    store.save_table(folder / "stacking_cv.csv", stack_cv)
    store.save_table(folder / "stacking_path.csv", stack_path)
    store.save_json(folder / "summary.json", summary)
    print(f"weak_classes: done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    run(config.load())
