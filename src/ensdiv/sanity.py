import copy
import time

import numpy as np
import pandas as pd
import torch

from ensdiv import attribution as attr
from ensdiv import config, explain, queue, store
from ensdiv import pool as poolmod

LEVELS = ("head", "last", "all")


def ig_map(model, x: torch.Tensor, target: torch.Tensor, steps: int) -> torch.Tensor:
    def logit(u):
        return model(u).gather(1, target[:, None])[:, 0]

    return attr.integrated_gradients(logit, x, attr.blur(x), steps)[0]


def cascade(model, arch: str, x: torch.Tensor, target: torch.Tensor, steps: int, seed: int) -> dict[str, np.ndarray]:
    """spearman of the integrated-gradients map (absolute and positive part) with the original after re-initialising
    the head, then also the last stage or block, then the whole network."""
    ref = ig_map(model, x, target, steps)
    clone = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for level, group in zip(LEVELS, attr.randomisation_groups(clone.net, arch), strict=True):
        attr._reinit(group, gen)
        sal = ig_map(clone, x, target, steps)
        out[f"abs_{level}"] = attr.spearman(ref.abs(), sal.abs())
        out[f"pos_{level}"] = attr.spearman(ref.clamp(min=0), sal.clamp(min=0))
    return out


def run_fold(cfg, fold: int, src: explain.Sources, meta: pd.DataFrame) -> pd.DataFrame:
    rows = np.sort(pd.read_parquet(cfg.out / "explain" / f"fold{fold}" / "randomisation.parquet").row.unique())
    models = explain.load_models(cfg.explain.members, cfg.out, fold)
    y = meta.y.to_numpy()
    out = []
    for s in range(0, len(rows), cfg.explain.batch):
        b = rows[s : s + cfg.explain.batch]
        x = explain.pixel_view(explain.gather(src.images, b))
        target = explain.ensemble_logp(explain.member_logp(models, x)).argmax(1)
        for mid, arch, model in models:
            rho = cascade(model, arch, x, target, cfg.explain.ig_steps, cfg.explain.seed)
            out.append(pd.DataFrame({"fold": fold, "row": b, "y": y[b], "member": mid, **rho}))
    return pd.concat(out, ignore_index=True)


def run(cfg, folds: list[int]) -> None:
    folder = cfg.out / "sanity"
    src, meta = explain.Sources(), poolmod.folds_table()
    parts = []
    for k in folds:
        sub = folder / f"fold{k}"
        key = config.key("sanity", k, cfg.explain.members, cfg.explain.ig_steps, cfg.explain.seed, LEVELS)
        if not store.is_done(sub, key, cfg.force):
            queue.guard(cfg)
            started = time.time()
            part = run_fold(cfg, k, src, meta)
            store.save_table(sub / "ig_randomisation.parquet", part)
            store.mark_done(sub, key, started, rows=len(part))
            print(f"sanity fold{k} in {time.time() - started:.0f}s", flush=True)
        parts.append(pd.read_parquet(sub / "ig_randomisation.parquet"))
    table = pd.concat(parts, ignore_index=True)
    store.save_table(folder / "ig_randomisation.parquet", table)
    print(table.groupby("member")[[c for c in table.columns if c.startswith(("abs_", "pos_"))]].mean().round(3).to_string())


def agreement_control(cfg, folds: list[int], limit: int | None = None) -> pd.DataFrame:
    """per image: spearman agreement of absolute integrated-gradients maps between member pairs, for trained members
    and for the same members with all weights re-initialised, and of each map with the image's own edge map
    |x - blur(x)|, which integrated gradients multiplies into every map."""
    src = explain.Sources()
    out = []
    for k in folds:
        rows = np.sort(pd.read_parquet(cfg.out / "explain" / f"fold{k}" / "randomisation.parquet").row.unique())[:limit]
        models = explain.load_models(cfg.explain.members, cfg.out, k)
        random = []
        gen = torch.Generator().manual_seed(cfg.explain.seed)
        for mid, arch, model in models:
            clone = copy.deepcopy(model)
            attr._reinit(clone.net, gen)
            random.append((mid, arch, clone))
        for s in range(0, len(rows), cfg.explain.batch):
            b = rows[s : s + cfg.explain.batch]
            x = explain.pixel_view(explain.gather(src.images, b))
            target = explain.ensemble_logp(explain.member_logp(models, x)).argmax(1)
            edge = (x - attr.blur(x)).abs().sum(1)
            maps = {
                kind: {mid: ig_map(m, x, target, cfg.explain.ig_steps).abs() for mid, _, m in group}
                for kind, group in (("trained", models), ("random", random))
            }
            for kind, mm in maps.items():
                ids = list(mm)
                for i, a in enumerate(ids):
                    out.append(pd.DataFrame({"fold": k, "row": b, "kind": kind, "a": a, "b": "edge", "rho": attr.spearman(mm[a], edge)}))
                    for c in ids[i + 1 :]:
                        out.append(pd.DataFrame({"fold": k, "row": b, "kind": kind, "a": a, "b": c, "rho": attr.spearman(mm[a], mm[c])}))
        del models, random
        torch.cuda.empty_cache()
    return pd.concat(out, ignore_index=True)
