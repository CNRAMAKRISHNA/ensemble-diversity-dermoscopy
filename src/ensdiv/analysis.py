import itertools
import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from ensdiv import diversity, ensemble, explain, stats, store
from ensdiv import pool as poolmod
from ensdiv.evaluate import CLASSES, balanced_accuracy, decomposition, per_class_mean

K = len(CLASSES)
MEL = CLASSES.index("MEL")
SYSTEMS = {
    "convnext_b": ("single_convnext_b", None),
    "dinov2_b": ("single_dinov2_b", None),
    "convnext_b_s1": ("single_convnext_b_s1", None),
    "dinov2_b_s1": ("single_dinov2_b_s1", None),
    "two_convnext_b": ("seeds_convnext_b", None),
    "two_dinov2_b": ("seeds_dinov2_b", None),
    "three_tta": ("trio_s0_tta", None),
    "three_s1_tta": ("trio_s1_tta", None),
    "convnext_b_tta": ("single_convnext_b_tta", None),
    "dinov2_b_tta": ("single_dinov2_b_tta", None),
    "convnext_b_s1_tta": ("single_convnext_b_s1_tta", None),
    "dinov2_b_s1_tta": ("single_dinov2_b_s1_tta", None),
    "best_small": ("trio_s0", "best"),
    "seeds_convnext": ("seeds_convnext", None),
    "seeds_swin": ("seeds_swin", None),
    "seeds_dinov2": ("seeds_dinov2", None),
    "three": ("trio_s0", None),
    "three_s1": ("trio_s1", None),
    "six": ("fine_tuned", None),
    "frozen": ("frozen", None),
    "all": ("mixed", None),
}
CALIBRATIONS = {"offset": "uniform_bias", "temperature": "temperature_average"}
VERSUS = [
    ("three|three_s1", "convnext_b|convnext_b_s1"),
    ("three|three_s1", "dinov2_b|dinov2_b_s1"),
    ("six", "convnext_b|convnext_b_s1"),
    ("six", "dinov2_b|dinov2_b_s1"),
]
SEED_MATCHED = [
    ("three", "convnext_b"),
    ("three", "dinov2_b"),
    ("three_s1", "convnext_b_s1"),
    ("three_s1", "dinov2_b_s1"),
]
BASELINES = [
    ("six", "two_convnext_b"),
    ("six", "two_dinov2_b"),
    ("three_tta|three_s1_tta", "convnext_b_tta|convnext_b_s1_tta"),
    ("three_tta|three_s1_tta", "dinov2_b_tta|dinov2_b_s1_tta"),
    ("three_tta|three_s1_tta", "three|three_s1"),
    ("convnext_b_tta|convnext_b_s1_tta", "convnext_b|convnext_b_s1"),
    ("dinov2_b_tta|dinov2_b_s1_tta", "dinov2_b|dinov2_b_s1"),
]
WITHIN = [("three", "best_small"), ("six", "three"), ("all", "six")]
DIVERSITY_POOLS = ["trio_s0", "fine_tuned", "mixed"]
TAU_ENCODERS = ["dinov2_l", "siglip2_b", "monet", "convnext_b"]


def _predict(cfg, ids: list[str], pick: str | None, method: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """out-of-fold log-probs of one system: a method fitted on each fold's inner split; pick='best' keeps the inner-best member."""
    idx, out, ext = [], [], {}
    for k in poolmod.folds_for(cfg, ids, list(range(cfg.groups.folds))):
        p = poolmod.load(cfg.out, ids, k, cfg.data.external)
        lp_in, lp_te = log_softmax(p.inner, -1), log_softmax(p.test, -1)
        lp_ext = {n: log_softmax(v, -1) for n, v in p.external.items()}
        if pick == "best":
            j = int(np.argmax(ensemble._member_accuracy(lp_in, p.y_inner)))
            lp_in, lp_te = lp_in[:, [j]], lp_te[:, [j]]
            lp_ext = {n: v[:, [j]] for n, v in lp_ext.items()}
        fitted = ensemble.METHODS[method](lp_in, p.y_inner, cfg)
        idx.append(p.test_idx)
        out.append(fitted.predict(lp_te))
        for n, v in lp_ext.items():
            ext.setdefault(n, []).append(fitted.predict(v))
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    return idx[order], np.concatenate(out)[order], ext


def sensitivity_at_specificity(score: np.ndarray, positive: np.ndarray, weights: np.ndarray, spec: float = 0.95) -> np.ndarray:
    """per row of weights (draws, n): the largest true-positive rate whose false-positive rate is at most 1 - spec."""
    order = np.argsort(-score, kind="stable")
    pos = positive[order].astype(float)
    w = weights[:, order]
    tp = np.cumsum(w * pos, 1) / (w * pos).sum(1, keepdims=True)
    fp = np.cumsum(w * (1 - pos), 1) / (w * (1 - pos)).sum(1, keepdims=True)
    return np.where(fp <= 1 - spec + 1e-12, tp, 0).max(1)


class Systems:
    def __init__(self, cfg):
        self.cfg = cfg
        meta = poolmod.folds_table()
        self.y = meta.y.to_numpy().astype(int)
        _, self.gid = np.unique(meta.group.to_numpy(), return_inverse=True)
        self.n_groups = int(self.gid.max()) + 1
        self.weights = stats.bootstrap_weights(self.n_groups, cfg.stats.bootstrap, cfg.stats.seed)
        self.preds = {}
        for name, (pool, pick) in SYSTEMS.items():
            if not poolmod.available(cfg.out, cfg.raw["pools"][pool], list(range(cfg.groups.folds))):
                print(f"analysis: skip {name}, members not all available")
                continue
            for cal, method in CALIBRATIONS.items():
                self.preds[(name, cal)] = _predict(cfg, cfg.raw["pools"][pool], pick, method)

    def _draws(self, key) -> tuple[dict, dict]:
        idx, lp, _ = self.preds[key]
        s = stats.suff_stats(lp, self.y[idx], self.gid[idx], self.n_groups)
        point, draws = stats.metrics_from_stats(s.sum(0)), stats.metrics_from_stats(self.weights @ s)
        pos = self.y[idx] == MEL
        point["mel_sens95"] = float(sensitivity_at_specificity(lp[:, MEL], pos, np.ones((1, len(idx))))[0])
        gid = self.gid[idx]
        draws["mel_sens95"] = np.concatenate(
            [sensitivity_at_specificity(lp[:, MEL], pos, self.weights[i : i + 100][:, gid]) for i in range(0, len(self.weights), 100)]
        )
        return point, draws

    def table(self) -> pd.DataFrame:
        rows = []
        self.cache = {k: self._draws(k) for k in self.preds}
        for (name, cal), (point, draws) in self.cache.items():
            for m, v in point.items():
                lo, hi = stats.interval(draws[m])
                rows.append({"system": name, "calibration": cal, "metric": m, "est": float(v), "lo": lo, "hi": hi})
        return pd.DataFrame(rows)

    def _seed_mean(self, name: str, cal: str) -> tuple[dict, dict]:
        """point estimates and bootstrap draws of a system, or the mean over systems joined by '|' (training seeds)."""
        parts = [self.cache[(n, cal)] for n in name.split("|")]
        point = {m: float(np.mean([p[0][m] for p in parts])) for m in parts[0][0]}
        draws = {m: np.mean([p[1][m] for p in parts], 0) for m in parts[0][0]}
        return point, draws

    def paired(self, pairs: list[tuple[str, str]], family: str = "main") -> pd.DataFrame:
        rows = []
        for cal in CALIBRATIONS:
            for a, b in pairs:
                (pa, da), (pb, db) = self._seed_mean(a, cal), self._seed_mean(b, cal)
                for m in pa:
                    d = da[m] - db[m]
                    lo, hi = stats.interval(d)
                    rows.append(
                        {
                            "system": a,
                            "reference": b,
                            "calibration": cal,
                            "metric": m,
                            "diff": pa[m] - pb[m],
                            "lo": lo,
                            "hi": hi,
                            "p": stats.bootstrap_p(d),
                            "family": family,
                        }
                    )
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["p_holm"] = df.groupby(["calibration", "metric"])["p"].transform(lambda s: stats.holm(s.to_numpy()))
        return df

    def recall(self) -> pd.DataFrame:
        rows = []
        for (name, cal), (idx, lp, _) in self.preds.items():
            y, pred = self.y[idx], lp.argmax(1)
            rows += [{"system": name, "calibration": cal, "cls": CLASSES[c], "recall": float((pred[y == c] == c).mean())} for c in range(K)]
        return pd.DataFrame(rows)

    def external(self) -> pd.DataFrame:
        tables = {n: poolmod.external_table(n) for n in self.cfg.data.external}
        rows = []
        for (name, cal), (_, _, ext) in self.preds.items():
            for n, parts in ext.items():
                y, keep, labels = tables[n]
                accs = [balanced_accuracy(np.asarray(labels)[lp[:, labels].argmax(1)][keep], y[keep]) for lp in parts]
                rows.append({"system": name, "calibration": cal, "set": n, "bal_acc": float(np.mean(accs)), "sd": float(np.std(accs))})
        return pd.DataFrame(rows)

    def mcnemar(self, pairs: list[tuple[str, str]]) -> pd.DataFrame:
        from scipy.stats import binomtest

        tables = {n: poolmod.external_table(n) for n in self.cfg.data.external}
        rows = []
        for cal in CALIBRATIONS:
            for a, b in pairs:
                for n, (y, keep, labels) in tables.items():
                    hit = {}
                    for s in (a, b):
                        lp = np.mean(self.preds[(s, cal)][2][n], 0)
                        hit[s] = (np.asarray(labels)[lp[:, labels].argmax(1)] == y)[keep]
                    only_a, only_b = int((hit[a] & ~hit[b]).sum()), int((~hit[a] & hit[b]).sum())
                    p = float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
                    rows.append(
                        {"system": a, "reference": b, "calibration": cal, "set": n, "only_system": only_a, "only_reference": only_b, "p": p}
                    )
        df = pd.DataFrame(rows)
        df["p_holm"] = df.groupby(["calibration", "set"])["p"].transform(lambda s: stats.holm(s.to_numpy()))
        return df


def per_class_diversity(cfg, sys: Systems) -> pd.DataFrame:
    """per class and calibration: member loss, diversity and the fraction of member loss it removes, with group-bootstrap intervals."""
    rows = []
    for name in DIVERSITY_POOLS:
        ids = cfg.raw["pools"][name]
        parts = {c: [] for c in ("raw", "Tb")}
        for k in range(cfg.groups.folds):
            p = poolmod.load(cfg.out, ids, k)
            cal = diversity.calibrated_logits(p.inner, p.y_inner, {"test": p.test})
            for c in parts:
                d = decomposition(cal[c]["test"], p.y_test)
                parts[c].append((p.test_idx, d["member_ce"], d["div"]))
        for c, chunks in parts.items():
            idx = np.concatenate([a for a, _, _ in chunks])
            mce = np.concatenate([b for _, b, _ in chunks])
            div = np.concatenate([d for _, _, d in chunks])
            y, g = sys.y[idx], sys.gid[idx]

            def grid(v, y=y, g=g):
                return np.bincount(g * K + y, weights=v, minlength=sys.n_groups * K).reshape(sys.n_groups, K)

            n, sm, sd = grid(np.ones(len(y))), grid(mce), grid(div)
            pn, pm, pd_ = n.sum(0), sm.sum(0), sd.sum(0)
            bn, bm, bd = sys.weights @ n, sys.weights @ sm, sys.weights @ sd
            for j in range(K + 1):
                if j < K:
                    est = {"member_ce": pm[j] / pn[j], "div": pd_[j] / pn[j], "frac": pd_[j] / pm[j]}
                    dr = {"member_ce": bm[:, j] / bn[:, j], "div": bd[:, j] / bn[:, j], "frac": bd[:, j] / bm[:, j]}
                    cls = CLASSES[j]
                else:
                    est = {"member_ce": np.mean(pm / pn), "div": np.mean(pd_ / pn), "frac": np.mean(pd_ / pn) / np.mean(pm / pn)}
                    dr = {"member_ce": (bm / bn).mean(1), "div": (bd / bn).mean(1), "frac": (bd / bn).mean(1) / (bm / bn).mean(1)}
                    cls = "balanced"
                for m in est:
                    lo, hi = stats.interval(dr[m])
                    rows.append({"pool": name, "cal": c, "cls": cls, "metric": m, "est": float(est[m]), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _kind(a: str, b: str) -> str:
    pa, pb = poolmod.parse(a), poolmod.parse(b)
    fa, fb = a.startswith("ft:"), b.startswith("ft:")
    if fa and fb:
        return "seed" if pa.model == pb.model else "architecture"
    return "fine-tuned + frozen" if fa != fb else "frozen + frozen"


def pairs(cfg, sys: Systems) -> pd.DataFrame:
    """every pair of the 13-member pool: recalibrated diversity and the balanced-accuracy gain of the offset average
    over the inner-best member and over the mean member."""
    ids = cfg.raw["pools"]["mixed"]
    folds = list(range(cfg.groups.folds))
    loaded = [poolmod.load(cfg.out, ids, k) for k in folds]
    y = np.concatenate([p.y_test for p in loaded])
    cal = [diversity.calibrated_logits(p.inner, p.y_inner, {"test": p.test})["Tb"]["test"] for p in loaded]
    rows = []
    for a, b in itertools.combinations(range(len(ids)), 2):
        sel = [a, b]
        d = decomposition(np.concatenate([z[:, sel] for z in cal]), y)
        div = np.mean([d["div"][y == c].mean() for c in range(K)])
        mce = np.mean([d["member_ce"][y == c].mean() for c in range(K)])
        preds = {"ens": [], "best": [], "a": [], "b": []}
        for p in loaded:
            lp_in, lp_te = log_softmax(p.inner[:, sel], -1), log_softmax(p.test[:, sel], -1)
            preds["ens"].append(ensemble.uniform_bias(lp_in, p.y_inner, cfg).predict(lp_te))
            preds["best"].append(ensemble.best_single(lp_in, p.y_inner, cfg).predict(lp_te))
            for i, key in enumerate(("a", "b")):
                preds[key].append(ensemble.uniform_bias(lp_in[:, [i]], p.y_inner, cfg).predict(lp_te[:, [i]]))
        acc = {k: balanced_accuracy(np.concatenate(v).argmax(1), y) for k, v in preds.items()}
        rows.append(
            {
                "a": ids[a],
                "b": ids[b],
                "kind": _kind(ids[a], ids[b]),
                "div_cal": float(div),
                "frac_cal": float(div / mce),
                "ens_acc": acc["ens"],
                "best_acc": acc["best"],
                "mean_acc": 0.5 * (acc["a"] + acc["b"]),
                "gain_best": acc["ens"] - acc["best"],
                "gain_mean": acc["ens"] - 0.5 * (acc["a"] + acc["b"]),
            }
        )
    return pd.DataFrame(rows)


def subsets(cfg) -> dict:
    """within-size spearman of gain against recalibrated diversity for the sub-ensemble rows."""
    df = pd.read_csv(cfg.out / "diversity" / "subsets" / "rows.csv")
    out = {"size_vs_div_cal": diversity.spearman(df["size"].to_numpy(), df.D_cal.to_numpy())}
    for target in [t for t in ("gain_acc", "gain_best", "gain_oracle") if t in df]:
        out[f"size_vs_{target}"] = diversity.spearman(df["size"].to_numpy(), df[target].to_numpy())
        for col in ("D_raw", "D_cal"):
            per = {int(s): diversity.spearman(g[col].to_numpy(), g[target].to_numpy()) for s, g in df.groupby("size")}
            out[f"{target}~{col}_within_size"] = per
            out[f"{target}~{col}_within_size_range"] = [min(per.values()), max(per.values())]
    return out


def tau(cfg) -> pd.DataFrame:
    """for each encoder's three heads trained with prior corrections 0, 1, 2: measured diversity and its bias part,
    against the prediction 0.5 var(tau) E_x var_{k~q}(log prior_k) for exact prior-shift members."""
    prior = np.bincount(poolmod.folds_table().y.to_numpy().astype(int), minlength=K)
    log_prior = np.log(prior / prior.sum())
    taus = np.array([0.0, 1.0, 2.0])
    rows = []
    for enc in TAU_ENCODERS:
        ids = [f"head:{enc}:mlp:{t:g}:s0" for t in taus]
        meas = {c: [] for c in diversity.CALS}
        pred, ys = [], []
        for k in range(cfg.groups.folds):
            p = poolmod.load(cfg.out, ids, k)
            cal = diversity.calibrated_logits(p.inner, p.y_inner, {"test": p.test})
            for c in diversity.CALS:
                meas[c].append(decomposition(cal[c]["test"], p.y_test)["div"])
            lp = log_softmax(p.test, -1)
            q = np.exp(log_softmax(lp.mean(1), -1))
            var_q = (q * log_prior**2).sum(1) - (q * log_prior).sum(1) ** 2
            pred.append(0.5 * taus.var() * var_q)
            ys.append(p.y_test)
        y = np.concatenate(ys)

        def bal(v, y=y):
            return float(np.mean([v[y == c].mean() for c in range(K)]))

        d = {c: bal(np.concatenate(v)) for c, v in meas.items()}
        sh = diversity.shapley(d["raw"], d["T"], d["b"], d["Tb"])
        rows.append(
            {
                "encoder": enc,
                "D_raw": d["raw"],
                "D_Tb": d["Tb"],
                "bias_part": sh["shapley_b"],
                "temperature_part": sh["shapley_T"],
                "predicted": bal(np.concatenate(pred)),
            }
        )
    return pd.DataFrame(rows)


def localisation(cfg) -> pd.DataFrame:
    """share of attribution inside the lesion against the lesion's share of the image, per explained image."""
    src = explain.Sources()
    rows = []
    for k in range(cfg.groups.folds):
        im = pd.read_parquet(cfg.out / "explain" / f"fold{k}" / "images.parquet")
        uniq = np.unique(im.row.to_numpy())
        area = {}
        for s in range(0, len(uniq), 64):
            b = uniq[s : s + 64]
            m = explain.mask_view(explain.gather(src.lesion, b))[:, 0].float().mean((1, 2)).cpu().numpy()
            area.update(dict(zip(b.tolist(), m.tolist(), strict=True)))
        im = im.assign(area=im.row.map(area), fold=k)
        rows.append(im[["fold", "row", "y", "member", "area", "cam_energy", "ig_blur_energy", "ig_black_energy"]])
    return pd.concat(rows, ignore_index=True)


def attribution_vs_diversity(cfg) -> pd.DataFrame:
    """per explained image and member pair: pair diversity (raw and recalibrated) against the agreement of their
    attribution maps; spearman with a group-bootstrap interval, and mean agreement when the pair predicts the same or
    different classes."""
    from scipy.special import logsumexp

    ids = list(cfg.explain.members)
    groups = poolmod.folds_table().group.to_numpy()
    parts = []
    for k in range(cfg.groups.folds):
        pr = pd.read_parquet(cfg.out / "explain" / f"fold{k}" / "pairs.parquet")
        p = poolmod.load(cfg.out, ids, k)
        cal = diversity.calibrated_logits(p.inner, p.y_inner, {"test": p.test})
        pos = {r: i for i, r in enumerate(p.test_idx)}
        for (a, b), g in pr.groupby(["member_a", "member_b"]):
            sel = np.array([pos[r] for r in g.row])
            cols = {}
            for c in ("raw", "Tb"):
                lp = log_softmax(cal[c]["test"][sel][:, [ids.index(a), ids.index(b)]], -1)
                cols[f"D_{c}"] = -logsumexp(lp.mean(1), axis=1)
            cols["same_class"] = lp[:, 0].argmax(1) == lp[:, 1].argmax(1)
            parts.append(g.assign(**cols, group=groups[g.row.to_numpy()]))
    df = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(0)
    members = df.groupby("group").indices
    ug = np.array(list(members))
    draws = [np.concatenate([members[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
    same = df.same_class.to_numpy()
    rows = []
    for d in ("D_raw", "D_Tb"):
        for m in ("ig_blur_spearman", "cam_spearman"):
            x, y = df[d].to_numpy(), df[m].to_numpy()
            boot = [diversity.spearman(x[t], y[t]) for t in draws]
            rows.append(
                {
                    "diversity": d,
                    "agreement": m,
                    "rho": diversity.spearman(x, y),
                    "lo": float(np.percentile(boot, 2.5)),
                    "hi": float(np.percentile(boot, 97.5)),
                }
            )
    for m in ("ig_blur_spearman", "cam_spearman"):
        y = df[m].to_numpy()
        for s in (True, False):
            rows.append(
                {
                    "diversity": "same_class" if s else "different_class",
                    "agreement": m,
                    "rho": float(y[same == s].mean()),
                    "n": int((same == s).sum()),
                }
            )
        gap = y[same].mean() - y[~same].mean()
        boot = [y[t][same[t]].mean() - y[t][~same[t]].mean() for t in draws]
        rows.append(
            {
                "diversity": "same_minus_different",
                "agreement": m,
                "rho": float(gap),
                "lo": float(np.percentile(boot, 2.5)),
                "hi": float(np.percentile(boot, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def structures(cfg) -> pd.DataFrame:
    """for explained images with isic 2018 dermoscopic-structure masks: share of attribution on each structure relative to
    its share of the lesion (1 = no preference within the lesion), median over images with a 95% bootstrap interval."""
    import torch
    import torch.nn.functional as F

    idx = np.load(store.CACHE / "mask_attr_idx.npy")
    masks = np.load(store.CACHE / "mask_attr.npy", mmap_mode="r")
    loc = localisation(cfg)
    im = pd.concat([pd.read_parquet(cfg.out / "explain" / f"fold{k}" / "images.parquet") for k in range(cfg.groups.folds)])
    im = im.merge(loc[["row", "member", "area"]], on=["row", "member"])
    im = im[im.row.isin(idx)]
    rows = np.sort(im.row.unique())
    m = torch.from_numpy(np.ascontiguousarray(masks[np.searchsorted(idx, rows)])).float()
    area = (F.interpolate(m, size=(224, 224), mode="bilinear", align_corners=False) > 0.5).flatten(2).float().mean(2).numpy()
    im = im.merge(pd.DataFrame(area, columns=explain.STRUCTURES).assign(row=rows), on="row")
    rng = np.random.default_rng(0)
    out = []
    for s in explain.STRUCTURES:
        g = im[im[s] > 0.005]
        for name, energy in (("ig", "ig_blur_energy"), ("cam", "cam_energy")):
            ratio = ((g[f"{name if name == 'cam' else 'ig_blur'}_structure_{s}"] / g[energy]) / (g[s] / g.area)).to_numpy()
            ratio = ratio[np.isfinite(ratio)]
            boot = [np.median(rng.choice(ratio, len(ratio))) for _ in range(2000)]
            out.append(
                {
                    "structure": s,
                    "map": name,
                    "images": g.row.nunique(),
                    "ratio": float(np.median(ratio)),
                    "lo": float(np.percentile(boot, 2.5)),
                    "hi": float(np.percentile(boot, 97.5)),
                }
            )
    return pd.DataFrame(out)


EXTERNAL_POOLS = ["seeds_convnext", "seeds_swin", "seeds_dinov2", "trio_s0", "fine_tuned", "frozen", "frozen_tau", "mixed"]


def external_diversity(cfg) -> pd.DataFrame:
    """balanced diversity of each pool on each external set before and after member recalibration fitted on the isic inner
    split, with its temperature and offset parts; balanced over the classes the set covers, mean over the 5 fold models."""
    rows = []
    for name in EXTERNAL_POOLS:
        ids = cfg.raw["pools"][name]
        for ext in cfg.data.external:
            y_all, keep, _ = poolmod.external_table(ext)
            per_fold = []
            for k in range(cfg.groups.folds):
                p = poolmod.load(cfg.out, ids, k, [ext])
                cal = diversity.calibrated_logits(p.inner, p.y_inner, {ext: p.external[ext][keep]})
                y = y_all[keep]
                d = {}
                for c in diversity.CALS:
                    dec = decomposition(cal[c][ext], y)
                    present = np.bincount(y, minlength=K) > 0
                    d[c] = float(per_class_mean(dec["div"], y)[present].mean())
                    if c == "raw":
                        d["member_ce"] = float(per_class_mean(dec["member_ce"], y)[present].mean())
                per_fold.append(d)
            m = {key: float(np.mean([f[key] for f in per_fold])) for key in per_fold[0]}
            parts = diversity.shapley(m["raw"], m["T"], m["b"], m["Tb"])
            rows.append({"pool": name, "set": ext, "D_raw": m["raw"], "D_Tb": m["Tb"], "removed": 1 - m["Tb"] / m["raw"], **parts})
    return pd.DataFrame(rows)


def run(cfg, folds: list[int] | None = None) -> None:
    folder = cfg.out / "analysis"
    started = time.time()
    sys = Systems(cfg)
    store.save_table(folder / "systems.csv", sys.table())
    present = {name for name, _ in sys.preds}

    def ready(pairs):
        return [(a, b) for a, b in pairs if all(n in present for n in a.split("|") + b.split("|"))]

    store.save_table(
        folder / "paired.csv",
        pd.concat(
            [sys.paired(ready(VERSUS + WITHIN)), sys.paired(ready(SEED_MATCHED), "seed_matched"), sys.paired(ready(BASELINES), "baselines")]
        ),
    )
    store.save_table(folder / "recall.csv", sys.recall())
    store.save_table(folder / "external.csv", sys.external())
    store.save_table(folder / "mcnemar.csv", sys.mcnemar(ready(SEED_MATCHED)))
    store.save_table(folder / "class_diversity.csv", per_class_diversity(cfg, sys))
    store.save_table(folder / "pairs.csv", pairs(cfg, sys))
    store.save_table(folder / "tau.csv", tau(cfg))
    store.save_table(folder / "external_diversity.csv", external_diversity(cfg))
    store.save_table(folder / "structures.csv", structures(cfg))
    store.save_table(folder / "attribution_diversity.csv", attribution_vs_diversity(cfg))
    store.save_table(folder / "localisation.csv", localisation(cfg))
    store.save_json(folder / "subsets.json", subsets(cfg))
    print(f"analysis: done in {time.time() - started:.0f}s")
