import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ensdiv import attribution as attr
from ensdiv import config, explain, queue, store
from ensdiv import pool as poolmod

MARGINS = (15, 30, 45)


def views(x: torch.Tensor, lesion: torch.Tensor, other: torch.Tensor) -> dict[str, torch.Tensor]:
    """blurred views of a batch: the background beyond several lesion margins, the background beyond another image's lesion,
    the whole image, and the lesion itself."""
    blurred = attr.blur(x)
    out = {"original": x}
    for m in MARGINS:
        near = (F.max_pool2d(lesion, 2 * m + 1, 1, m) > 0).float()
        out[f"background_{m}"] = x * near + blurred * (1 - near)
    near = (F.max_pool2d(other, 2 * MARGINS[0] + 1, 1, MARGINS[0]) > 0).float()
    out["background_misplaced"] = x * near + blurred * (1 - near)
    out["whole"] = blurred
    out["lesion"] = x * (1 - lesion) + blurred * lesion
    return out


def run_fold(cfg, fold: int, src: explain.Sources, meta: pd.DataFrame) -> pd.DataFrame:
    models = explain.load_models(cfg.explain.members, cfg.out, fold)
    y = meta.y.to_numpy()
    test = poolmod.indices(meta, "grouped", fold)[2]
    masked = test[src.has_lesion[test]]
    rng = np.random.default_rng(config.seed_for("controls", fold))
    out = []
    step = cfg.explain.batch * 4
    for s in range(0, len(masked), step):
        b = masked[s : s + step]
        x = explain.pixel_view(explain.gather(src.images, b))
        lesion = explain.mask_view(explain.gather(src.lesion, b)).float()
        other = lesion[torch.as_tensor(np.roll(np.arange(len(b)), 1 + int(rng.integers(0, max(len(b) - 1, 1)))))]
        for view, xv in views(x, lesion, other).items():
            logp = explain.member_logp(models, xv)
            per = [(mid, logp[:, i]) for i, (mid, _, _) in enumerate(models)] + [("ensemble", explain.ensemble_logp(logp))]
            for name, lp in per:
                out.append(
                    pd.DataFrame({"fold": fold, "row": b, "y": y[b], "view": view, "member": name, "pred": lp.argmax(1).cpu().numpy()})
                )
    return pd.concat(out, ignore_index=True)


def run(cfg, folds: list[int]) -> None:
    folder = cfg.out / "controls"
    key = config.key("controls", folds, cfg.explain.members, MARGINS)
    if store.is_done(folder, key, cfg.force):
        print("controls: cached")
        return
    queue.guard(cfg)
    started = time.time()
    src, meta = explain.Sources(), poolmod.folds_table()
    table = pd.concat([run_fold(cfg, k, src, meta) for k in folds], ignore_index=True)
    store.save_table(folder / "predictions.parquet", table)
    store.mark_done(folder, key, started, rows=len(table))
    print(f"controls: {table.row.nunique()} images, {table.view.nunique()} views in {time.time() - started:.0f}s")
