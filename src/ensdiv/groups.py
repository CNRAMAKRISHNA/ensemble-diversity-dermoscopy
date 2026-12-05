import time
from multiprocessing import Pool

import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ensdiv import config, queue, store
from ensdiv.cache import save_npy

CHUNK = 2048
WORKERS = 12


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def union_lesions(uf: UnionFind, lesion_id) -> None:
    first = {}
    for i, lid in enumerate(lesion_id):
        if isinstance(lid, str):
            if lid in first:
                uf.union(i, first[lid])
            else:
                first[lid] = i


def roots(uf: UnionFind, n: int) -> np.ndarray:
    return np.array([uf.find(i) for i in range(n)])


def _hash_chunk(args) -> np.ndarray:
    name, lo, hi = args
    x = np.load(store.CACHE / f"{name}.npy", mmap_mode="r")
    rows = []
    for i in range(lo, hi):
        im = Image.fromarray(np.asarray(x[i]))
        rows.append(np.concatenate([imagehash.phash(im, 16).hash.flatten(), imagehash.dhash(im, 16).hash.flatten()]))
    return np.stack(rows).astype(np.uint8)


def hashes(name: str) -> np.ndarray:
    path = store.CACHE / f"hash_{name}.npy"
    if path.exists():
        return np.load(path)
    n = len(np.load(store.CACHE / f"{name}.npy", mmap_mode="r"))
    spans = [(name, lo, min(lo + 256, n)) for lo in range(0, n, 256)]
    with Pool(WORKERS) as pool:
        h = np.concatenate(pool.map(_hash_chunk, spans))
    save_npy(path, h)
    return h


def hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ (1 - b).T + (1 - a) @ b.T


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b.T


def close_pairs(a: torch.Tensor, b: torch.Tensor, score, keep, same: bool) -> np.ndarray:
    """index pairs (i in a, j in b) passing keep(score); with same=True self pairs are excluded and only i < j is returned."""
    out = []
    for i in range(0, len(a), CHUNK):
        s = score(a[i : i + CHUNK], b)
        if same:
            r = torch.arange(i, min(i + CHUNK, len(a)), device=s.device)
            s[torch.arange(len(r)), r] = torch.nan
        ii, jj = torch.nonzero(keep(s), as_tuple=True)
        out.append(torch.stack([ii + i, jj], 1).cpu().numpy())
    p = np.concatenate(out)
    return p[p[:, 0] < p[:, 1]] if same else p


def load_unit(encoder: str, name: str, device: str) -> torch.Tensor:
    f = torch.from_numpy(np.load(store.CACHE / "features" / f"{encoder}__{name}.npy").astype(np.float32)).to(device)
    return torch.nn.functional.normalize(f, dim=1)


def grouped_labels(meta: pd.DataFrame, hash_pairs: np.ndarray, embed_pairs: np.ndarray) -> np.ndarray:
    uf = UnionFind(len(meta))
    union_lesions(uf, meta.lesion_id.values)
    for i, j in np.concatenate([hash_pairs, embed_pairs]):
        uf.union(int(i), int(j))
    return roots(uf, len(meta))


def lesion_labels(meta: pd.DataFrame) -> np.ndarray:
    uf = UnionFind(len(meta))
    union_lesions(uf, meta.lesion_id.values)
    return roots(uf, len(meta))


def group_folds(dx: pd.Series, group: np.ndarray, folds: int, inner_buckets: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """fold per image from StratifiedGroupKFold on image dx, inner flag from a random group bucket."""
    fold = np.zeros(len(dx), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(dx, dx, group)):
        fold[te] = k
    g = pd.Series(group).groupby(group).size().index
    bucket = dict(zip(g, np.random.default_rng(seed).integers(0, inner_buckets, len(g)), strict=True))
    inner = pd.Series(group).map(bucket).values == 0
    return fold, inner


def image_folds(dx: pd.Series, folds: int, inner_buckets: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    fold = np.zeros(len(dx), int)
    for k, (_, te) in enumerate(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(dx, dx)):
        fold[te] = k
    return fold, np.random.default_rng(seed).random(len(dx)) < 1 / inner_buckets


def majority_dx(dx: pd.Series, group: np.ndarray) -> pd.Series:
    return dx.groupby(group).agg(lambda s: s.value_counts().index[0])


def assign_splits(meta: pd.DataFrame, hash_pairs: np.ndarray, embed_pairs: np.ndarray, cfg_groups) -> pd.DataFrame:
    """meta plus group, group_lesion and fold_/inner_ columns for every split in cfg_groups.splits."""
    out = meta.copy()
    out["group"] = grouped_labels(meta, hash_pairs, embed_pairs)
    out["group_lesion"] = lesion_labels(meta)
    args = (cfg_groups.folds, cfg_groups.inner_buckets, cfg_groups.seed)
    for split in cfg_groups.splits:
        if split == "image":
            fold, inner = image_folds(meta.dx, *args)
        else:
            group = out["group" if split == "grouped" else "group_lesion"].values
            fold, inner = group_folds(meta.dx, group, *args)
            assert pd.Series(fold).groupby(group).nunique().max() == 1, f"a group spans folds in split {split}"
        out[f"fold_{split}"] = fold
        out[f"inner_{split}"] = inner
    return out


PUBLISHED = config.ROOT / "reference" / "folds.csv"


def use_published(new: pd.DataFrame) -> pd.DataFrame:
    """return the published split from reference/folds.csv when it exists, reporting images whose fold changed."""
    if not PUBLISHED.exists():
        return new
    old = pd.read_csv(PUBLISHED)
    assert old.image.tolist() == new.image.tolist(), "reference/folds.csv lists different images"
    moved = int((old.fold_grouped.values != new.fold_grouped.values).sum())
    print(f"groups: using reference/folds.csv; the recomputed grouped split moves {moved} images to another fold")
    return old[new.columns]


def class_counts(df: pd.DataFrame, split: str) -> dict:
    return pd.crosstab(df[f"fold_{split}"].astype(str), df.dx).astype(int).to_dict()


def run(cfg, folds: list[int]) -> None:
    started = time.time()
    g = cfg.groups
    meta = pd.read_parquet(store.CACHE / "isic2019.parquet")
    folder = store.CACHE / "manifests" / "groups"
    key = config.key("groups", cfg.raw["groups"], cfg.data.external, len(meta), meta.image.tolist()[:50])
    if store.is_done(folder, key, cfg.force):
        print("groups: done")
        return
    queue.guard(cfg)
    h = torch.from_numpy(hashes("isic2019")).cuda().half()
    e = load_unit(g.embed_encoder, "isic2019", "cuda")
    hp = close_pairs(h, h, hamming, lambda s: s <= g.hash_max, True)
    ep = close_pairs(e, e, cosine, lambda s: s > g.embed_min, True)
    out = assign_splits(meta[["image", "dx", "y", "lesion_id"]], hp, ep, g)
    out = use_published(out)

    lid = meta.lesion_id.values
    conflict = out.groupby("group").dx.nunique()
    cross = [(i, j) for i, j in hp if not (isinstance(lid[i], str) and lid[i] == lid[j])]
    report = {
        "images": len(meta),
        "lesion_id_groups": int(out.group_lesion.nunique()),
        "hash_pairs": len(hp),
        "embed_pairs": len(ep),
        "hash_pairs_across_lesion_ids_or_unlabelled": len(cross),
        "final_groups": int(out.group.nunique()),
        "largest_group": int(out.group.value_counts().iloc[0]),
        "groups_with_label_conflict": int((conflict > 1).sum()),
        "images_in_label_conflict_groups": int(out.group.isin(conflict[conflict > 1].index).sum()),
        "fold_class_counts": {s: class_counts(out, s) for s in g.splits},
    }
    ext = {}
    for name in cfg.data.external:
        he = torch.from_numpy(hashes(name)).cuda().half()
        ee = load_unit(g.embed_encoder, name, "cuda")
        a = close_pairs(he, h, hamming, lambda s: s <= g.hash_max, False)
        b = close_pairs(ee, e, cosine, lambda s: s > g.embed_min, False)
        hit = np.unique(np.concatenate([a[:, 0], b[:, 0]])) if len(a) + len(b) else np.array([], int)
        ext[name] = {"images_near_isic2019": int(len(hit)), "by_hash": int(len(np.unique(a[:, 0]))) if len(a) else 0}
        save_npy(store.CACHE / f"overlap_{name}.npy", hit)
    report["external_overlap"] = ext
    store.save_table(store.CACHE / "folds.parquet", out)
    store.save_json(store.CACHE / "folds_report.json", report)
    summary = {k: v for k, v in report.items() if k != "fold_class_counts"}
    print(f"groups: {summary} in {time.time() - started:.0f}s")
    store.mark_done(folder, key, started, **summary)
