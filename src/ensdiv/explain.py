import time
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ensdiv import attribution as attr
from ensdiv import config, members, pool, queue, store

STRUCTURES = ["pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"]
VIEWS = ["original", "background_blur", "lesion_blur"]
SIZE = 224


def pixel_view(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255)
    return F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)


def mask_view(m_uint8: torch.Tensor) -> torch.Tensor:
    return F.interpolate(m_uint8.float().unsqueeze(1), size=(SIZE, SIZE), mode="bilinear", align_corners=False) > 0.5


def load_models(ids: list[str], out, fold: int) -> list[tuple[str, str, attr.Pixel]]:
    loaded = []
    for mid in ids:
        m = pool.parse(mid)
        net, mean, std = members.make(m.model, pretrained=False)
        net.load_state_dict(torch.load(out / m.folder / f"fold{fold}" / "model.pt", map_location="cpu"))
        for p in net.parameters():
            p.requires_grad_(False)
        loaded.append((mid, m.model, attr.Pixel(net, mean, std).cuda().eval()))
    return loaded


def forward_bf16(model: attr.Pixel, x: torch.Tensor, arch: str) -> torch.Tensor:
    if not members.is_vit(arch):
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x).float()


def member_logp(models, x: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.log_softmax(forward_bf16(m, x, arch), 1) for _, arch, m in models], 1)


def ensemble_logp(logp: torch.Tensor) -> torch.Tensor:
    mean = logp.mean(1)
    return mean - torch.logsumexp(mean, 1, keepdim=True)


def disagreement(logp: torch.Tensor) -> torch.Tensor:
    return -torch.logsumexp(logp.mean(1), 1)


def pick_images(y: np.ndarray, rows: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(y[rows]):
        cand = rows[y[rows] == c]
        chosen.append(rng.choice(cand, min(per_class, len(cand)), replace=False))
    return np.sort(np.concatenate(chosen))


def gather(array, rows: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array[rows])).cuda()


class Sources:
    def __init__(self):
        c = store.CACHE
        self.images = np.load(c / "isic2019.npy", mmap_mode="r")
        self.lesion = np.load(c / "mask_lesion.npy", mmap_mode="r")
        self.has_lesion = np.load(c / "mask_has_lesion.npy")
        self.attr_idx = np.load(c / "mask_attr_idx.npy")
        self.attr = np.load(c / "mask_attr.npy", mmap_mode="r")

    def structures(self, rows: np.ndarray) -> tuple[np.ndarray, torch.Tensor | None]:
        """which of rows have structure masks, and their (k, 5, 224, 224) masks."""
        pos = np.searchsorted(self.attr_idx, rows)
        pos[pos >= len(self.attr_idx)] = 0
        has = self.attr_idx[pos] == rows
        if not has.any():
            return has, None
        m = gather(self.attr, pos[has]).float()
        return has, F.interpolate(m, size=(SIZE, SIZE), mode="bilinear", align_corners=False) > 0.5


def explain_batch(models, rows: np.ndarray, y: np.ndarray, src: Sources, cfg) -> tuple[list[dict], list[dict], torch.Tensor]:
    e = cfg.explain
    x = pixel_view(gather(src.images, rows))
    lesion = mask_view(gather(src.lesion, rows))[:, 0]
    has_struct, struct = src.structures(rows)
    target = ensemble_logp(member_logp(models, x)).argmax(1)
    baselines = {name: fn(x) for name, fn in attr.BASELINES.items() if name in e.ig_baselines}
    blurred = attr.blur(x)
    records, maps = [], {}
    for mid, arch, model in models:
        rec = {"row": rows, "y": y[rows], "member": mid, "target": target.cpu().numpy()}
        m_maps = {"cam": attr.gradcam(model, arch, x, target)}

        def logit(u, model=model):
            return model(u).gather(1, target[:, None])[:, 0]

        def prob(u, model=model, arch=arch):
            return F.softmax(forward_bf16(model, u, arch), 1).gather(1, target[:, None])[:, 0]

        for name, base in baselines.items():
            sal, err = attr.integrated_gradients(logit, x, base, e.ig_steps)
            m_maps[f"ig_{name}"], rec[f"ig_{name}_completeness_error"] = sal, err.cpu().numpy()
        for name, sal in m_maps.items():
            for k, v in attr.localisation(sal, lesion, x).items():
                rec[f"{name}_{k}"] = v
            for si, sname in enumerate(STRUCTURES):
                energy = np.full(len(rows), np.nan)
                if struct is not None:
                    energy[has_struct] = attr.mask_energy(sal[torch.as_tensor(has_struct).cuda()], struct[:, si])
                rec[f"{name}_structure_{sname}"] = energy
        for name, sal in (("cam", m_maps["cam"]), ("ig_blur", m_maps["ig_blur"].clamp(min=0))):
            di = attr.deletion_insertion(prob, x, blurred, sal, e.grid, e.deletion_steps, seed=config.seed_for("deletion", int(rows[0])))
            rec[f"{name}_deletion"], rec[f"{name}_insertion"] = di["deletion"], di["insertion"]
            if name == "cam":
                rec["deletion_random"], rec["insertion_random"] = di["deletion_random"], di["insertion_random"]
        records.append(pd.DataFrame(rec))
        maps[mid] = {k: (v.abs() if k.startswith("ig") else v) for k, v in m_maps.items()}
    pairs = []
    for (a, _), (b, _) in combinations(maps.items(), 2):
        rec = {"row": rows, "y": y[rows], "member_a": a, "member_b": b}
        for name in maps[a]:
            rec[f"{name}_spearman"] = attr.spearman(maps[a][name], maps[b][name], e.grid)
            rec[f"{name}_iou"] = attr.topk_iou(maps[a][name], maps[b][name], 0.2, e.grid)
        pairs.append(pd.DataFrame(rec))
    return records, pairs, target


def counterfactuals(models, rows: np.ndarray, y: np.ndarray, src: Sources, cfg) -> pd.DataFrame:
    margin = cfg.explain.counterfactual_margin
    out = []
    for s in range(0, len(rows), cfg.explain.batch * 4):
        b = rows[s : s + cfg.explain.batch * 4]
        x = pixel_view(gather(src.images, b))
        lesion = mask_view(gather(src.lesion, b)).float()
        near = (F.max_pool2d(lesion, 2 * margin + 1, 1, margin) > 0).float()
        blurred = attr.blur(x)
        views = {"original": x, "background_blur": x * near + blurred * (1 - near), "lesion_blur": x * (1 - lesion) + blurred * lesion}
        yb = torch.as_tensor(y[b]).cuda()
        for view, xv in views.items():
            logp = member_logp(models, xv)
            d = disagreement(logp).cpu().numpy()
            per = [(mid, logp[:, i]) for i, (mid, _, _) in enumerate(models)] + [("ensemble", ensemble_logp(logp))]
            for name, lp in per:
                out.append(
                    pd.DataFrame(
                        {
                            "row": b,
                            "y": y[b],
                            "view": view,
                            "member": name,
                            "pred": lp.argmax(1).cpu().numpy(),
                            "correct": (lp.argmax(1) == yb).cpu().numpy(),
                            "logp_true": lp.gather(1, yb[:, None])[:, 0].cpu().numpy(),
                            "D": d,
                        }
                    )
                )
    return pd.concat(out, ignore_index=True)


def randomisation(models, rows: np.ndarray, y: np.ndarray, src: Sources, cfg) -> pd.DataFrame:
    out = []
    for s in range(0, len(rows), cfg.explain.batch):
        b = rows[s : s + cfg.explain.batch]
        x = pixel_view(gather(src.images, b))
        target = ensemble_logp(member_logp(models, x)).argmax(1)
        for mid, arch, model in models:
            rho = attr.cascading_randomisation(model, arch, x, target, seed=cfg.explain.seed)
            out.append(
                pd.DataFrame(
                    {"row": b, "y": y[b], "member": mid, "spearman_head": rho[:, 0], "spearman_last": rho[:, 1], "spearman_all": rho[:, 2]}
                )
            )
    return pd.concat(out, ignore_index=True)


def summarise(images: pd.DataFrame, pairs: pd.DataFrame, cf: pd.DataFrame, rand: pd.DataFrame) -> dict:
    classes = config.load().raw["data"]["classes"]
    num = [c for c in images.columns if c not in ("row", "y", "target", "member")]
    by_class = images.groupby(["y", "member"])[num].mean()
    pair_cols = [c for c in pairs.columns if c.endswith(("_spearman", "_iou"))]
    pairs = pairs.assign(pair=pairs.member_a + " | " + pairs.member_b)
    cf_by = cf.groupby(["view", "member"])[["correct", "logp_true", "D"]].mean()
    return {
        "images": int(images.row.nunique()),
        "by_member": images.groupby("member")[num].mean().to_dict("index"),
        "by_class": {classes[int(c)]: g.droplevel(0)[num].to_dict("index") for c, g in by_class.groupby(level=0)},
        "pairs": pairs.groupby("pair")[pair_cols].mean().to_dict("index"),
        "counterfactual": {f"{v}|{m}": r for (v, m), r in cf_by.to_dict("index").items()},
        "randomisation": rand.groupby("member")[["spearman_head", "spearman_last", "spearman_all"]].mean().to_dict("index"),
    }


def run_fold(cfg, fold: int, ids: list[str], src: Sources, meta: pd.DataFrame) -> None:
    folder = cfg.out / "explain" / f"fold{fold}"
    e = cfg.explain
    sm = cfg.smoke
    n_images = sm.explain_images if cfg.is_smoke else e.images_per_fold
    n_random = sm.randomisation_images if cfg.is_smoke else e.randomisation_images
    key = config.key("explain", fold, ids, cfg.raw["explain"], n_images, n_random)
    if store.is_done(folder, key, cfg.force):
        print(f"explain fold {fold} done already")
        return
    missing = [i for i in ids if not (cfg.out / pool.parse(i).folder / f"fold{fold}" / "model.pt").exists()]
    if missing:
        print(f"explain fold {fold} skipped, missing {missing}")
        return
    queue.guard(cfg)
    started = time.time()
    log = store.Log(folder / "log.jsonl", f"explain fold{fold}")
    models = load_models(ids, cfg.out, fold)
    y = meta.y.to_numpy()
    test = pool.indices(meta, "grouped", fold)[2]
    masked = test[src.has_lesion[test]]
    chosen = pick_images(y, masked, max(n_images // 8, 1), config.seed_for("explain", fold, e.seed))
    log(masked_test=len(masked), explained=len(chosen), members=ids)
    records, pairs = [], []
    for s in range(0, len(chosen), e.batch):
        r, p, _ = explain_batch(models, chosen[s : s + e.batch], y, src, cfg)
        records += r
        pairs += p
    log(stage="attribution", seconds=round(time.time() - started))
    cf = counterfactuals(models, masked, y, src, cfg)
    log(stage="counterfactual", rows=len(cf), seconds=round(time.time() - started))
    rng = np.random.default_rng(config.seed_for("randomisation", fold, e.seed))
    rand = randomisation(models, np.sort(rng.choice(chosen, min(n_random, len(chosen)), replace=False)), y, src, cfg)
    images, pair_table = pd.concat(records, ignore_index=True), pd.concat(pairs, ignore_index=True)
    store.save_table(folder / "images.parquet", images)
    store.save_table(folder / "pairs.parquet", pair_table)
    store.save_table(folder / "counterfactual.parquet", cf)
    store.save_table(folder / "randomisation.parquet", rand)
    summary = summarise(images, pair_table, cf, rand)
    store.save_json(folder / "summary.json", summary)
    store.mark_done(folder, key, started, images=len(chosen), counterfactual_images=len(masked))
    describe(fold, images, pair_table, cf, rand)


def describe(fold: int, images: pd.DataFrame, pairs: pd.DataFrame, cf: pd.DataFrame, rand: pd.DataFrame) -> None:
    cols = [
        "cam_energy",
        "cam_pointing",
        "ig_blur_energy",
        "cam_deletion",
        "cam_insertion",
        "deletion_random",
        "ig_blur_completeness_error",
    ]
    cols = [c for c in cols if c in images.columns]
    print(f"explain fold {fold} images {images.row.nunique()} rows {len(images)}")
    print(images.groupby("member")[cols].mean().round(3).to_string())
    print(pairs[[c for c in pairs.columns if c.endswith("_spearman")]].mean().round(3).to_string())
    print(cf.groupby(["view", "member"])[["correct", "logp_true", "D"]].mean().round(3).to_string())
    print(rand.groupby("member")[["spearman_head", "spearman_last", "spearman_all"]].mean().round(3).to_string())


def run(cfg, folds: list[int]) -> None:
    ids = list(cfg.explain.members)
    meta = pool.folds_table()
    src = Sources()
    for fold in folds:
        run_fold(cfg, fold, ids, src, meta)
