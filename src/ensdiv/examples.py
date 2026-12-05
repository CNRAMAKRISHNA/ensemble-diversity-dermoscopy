import numpy as np
import pandas as pd
import torch.nn.functional as F

from ensdiv import attribution as attr
from ensdiv import config, explain, queue, store
from ensdiv import pool as poolmod
from ensdiv.evaluate import CLASSES

CASES = [("NV", False), ("BCC", False), ("MEL", True), ("SCC", True)]


def pick(cf: pd.DataFrame, seed: int) -> list[int]:
    """one masked test image per case: the ensemble is right on the original, and the background blur flips it or not."""
    ens = cf[cf.member == "ensemble"].pivot_table(index=["row", "y"], columns="view", values="correct").reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    for name, flipped in CASES:
        c = CLASSES.index(name)
        ok = ens[(ens.y == c) & (ens.original == 1) & (ens.background_blur == (0 if flipped else 1))]
        rows.append(int(rng.choice(ok.row.to_numpy())))
    return rows


def run(cfg, fold: int = 0) -> dict:
    """grad-cam and integrated-gradient maps of the explained members for a few test images; cached in outputs/examples."""
    path = cfg.out / "examples" / f"fold{fold}.npz"
    if path.exists() and not cfg.force:
        return store.load_npz(path)
    queue.guard(cfg)
    cf = pd.read_parquet(cfg.out / "explain" / f"fold{fold}" / "counterfactual.parquet")
    rows = np.array(pick(cf, config.seed_for("examples", fold)))
    src = explain.Sources()
    models = explain.load_models(cfg.explain.members, cfg.out, fold)
    x = explain.pixel_view(explain.gather(src.images, rows))
    lesion = explain.mask_view(explain.gather(src.lesion, rows)).float()
    margin = cfg.explain.counterfactual_margin
    near = (F.max_pool2d(lesion, 2 * margin + 1, 1, margin) > 0).float()
    blurred = attr.blur(x)
    background = x * near + blurred * (1 - near)
    target = explain.ensemble_logp(explain.member_logp(models, x)).argmax(1)
    probs = {}
    for view, xv in (("original", x), ("background_blur", background)):
        probs[view] = explain.ensemble_logp(explain.member_logp(models, xv)).exp().cpu().numpy()
    cams, igs = [], []
    for _, arch, model in models:
        cams.append(attr.gradcam(model, arch, x, target).cpu().numpy())

        def logit(u, model=model):
            return model(u).gather(1, target[:, None])[:, 0]

        sal, _ = attr.integrated_gradients(logit, x, attr.blur(x), cfg.explain.ig_steps)
        igs.append(sal.abs().cpu().numpy())
    meta = poolmod.folds_table()
    out = {
        "rows": rows,
        "y": meta.y.to_numpy()[rows],
        "image": x.permute(0, 2, 3, 1).cpu().numpy(),
        "background": background.permute(0, 2, 3, 1).cpu().numpy(),
        "lesion": lesion[:, 0].cpu().numpy(),
        "cam": np.stack(cams, 1),
        "ig": np.stack(igs, 1),
        "prob_original": probs["original"],
        "prob_background": probs["background_blur"],
    }
    store.save_npz(path, **out)
    return out


def random_ig(cfg, fold: int = 0) -> np.ndarray:
    """integrated-gradient maps of the first explained member with all weights re-initialised, for the example images
    and the trained ensemble's target; cached in outputs/examples."""
    import copy

    import torch

    path = cfg.out / "examples" / f"fold{fold}_random_ig.npz"
    if path.exists() and not cfg.force:
        return store.load_npz(path)["ig"]
    rows = run(cfg, fold)["rows"]
    src = explain.Sources()
    models = explain.load_models(cfg.explain.members, cfg.out, fold)
    x = explain.pixel_view(explain.gather(src.images, rows))
    target = explain.ensemble_logp(explain.member_logp(models, x)).argmax(1)
    model = copy.deepcopy(models[0][2])
    attr._reinit(model.net, torch.Generator().manual_seed(cfg.explain.seed))

    def logit(u):
        return model(u).gather(1, target[:, None])[:, 0]

    sal, _ = attr.integrated_gradients(logit, x, attr.blur(x), cfg.explain.ig_steps)
    ig = sal.abs().cpu().numpy()
    store.save_npz(path, ig=ig)
    return ig
