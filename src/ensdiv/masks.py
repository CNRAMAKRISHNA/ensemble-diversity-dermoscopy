import re
import time
import zipfile

import cv2
import numpy as np
import pandas as pd

from ensdiv import config, store
from ensdiv.cache import SIZE, save_npy, square

ATTRIBUTES = ["pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"]
HAS_LESION = 12608
ATTR_ROWS = 2593
FILES = ["mask_lesion", "mask_has_lesion", "mask_attr_idx", "mask_attr"]


def decode(raw: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    return (square(img, cv2.INTER_NEAREST) > 127).astype(np.uint8)


def validate(n: int) -> str | None:
    """reason the existing mask files are unusable, or None when shapes, dtypes and counts match."""
    paths = [store.CACHE / f"{f}.npy" for f in FILES]
    if not all(p.exists() for p in paths):
        return "missing files"
    lesion, has, idx, attr = (np.load(p, mmap_mode="r") for p in paths)
    expected = [
        (lesion, (n, SIZE, SIZE), np.uint8),
        (has, (n,), np.bool_),
        (idx, (ATTR_ROWS,), None),
        (attr, (ATTR_ROWS, 5, SIZE, SIZE), np.uint8),
    ]
    for arr, shape, dtype in expected:
        if arr.shape != shape or (dtype is not None and arr.dtype != dtype):
            return f"shape {arr.shape} dtype {arr.dtype}, expected {shape}"
    if int(has.sum()) != HAS_LESION:
        return f"has_lesion {int(has.sum())}, expected {HAS_LESION}"
    if idx.min() < 0 or idx.max() >= n or not (np.diff(idx) > 0).all():
        return "attr rows not sorted or out of range"
    return None


def build(images: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    row = {img: i for i, img in enumerate(images)}
    lesion = np.zeros((len(images), SIZE, SIZE), np.uint8)
    has_lesion = np.zeros(len(images), bool)
    for p in sorted((store.DATA / "ham10000" / "masks").rglob("*_segmentation.png")):
        i = row.get(p.name.replace("_segmentation.png", ""))
        if i is not None:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            lesion[i] = (square(img, cv2.INTER_NEAREST) > 127).astype(np.uint8)
            has_lesion[i] = True
    with zipfile.ZipFile(store.DATA / "isic2018" / "ISIC2018_Task1_Training_GroundTruth.zip") as z:
        for n in z.namelist():
            m = re.search(r"(ISIC_\d{7})_segmentation", n)
            if m:
                for key in (m.group(1), m.group(1) + "_downsampled"):
                    if key in row and not has_lesion[row[key]]:
                        lesion[row[key]] = decode(z.read(n))
                        has_lesion[row[key]] = True
    attr = {}
    with zipfile.ZipFile(store.DATA / "isic2018" / "ISIC2018_Task2_Training_GroundTruth_v3.zip") as z:
        for n in z.namelist():
            m = re.search(r"(ISIC_\d{7})_attribute_(\w+)\.png", n)
            if m:
                for key in (m.group(1), m.group(1) + "_downsampled"):
                    if key in row:
                        attr.setdefault(row[key], {})[m.group(2)] = decode(z.read(n))
    idx = np.array(sorted(attr))
    blank = np.zeros((SIZE, SIZE), np.uint8)
    amasks = np.stack([np.stack([attr[i].get(a, blank) for a in ATTRIBUTES]) for i in idx])
    return lesion, has_lesion, idx, amasks


def run(cfg, folds: list[int]) -> None:
    started = time.time()
    images = pd.read_parquet(store.CACHE / "isic2019.parquet", columns=["image", "dx"])
    folder = store.CACHE / "manifests" / "masks"
    key = config.key("masks", images.image.tolist(), HAS_LESION, ATTR_ROWS)
    if store.is_done(folder, key, cfg.force):
        print("masks: done")
        return
    reason = validate(len(images))
    if reason:
        print(f"masks: building ({reason})")
        for f, arr in zip(FILES, build(images.image.tolist()), strict=True):
            save_npy(store.CACHE / f"{f}.npy", arr)
        assert validate(len(images)) is None
        how = "built"
    else:
        how = "adopted"
    has = np.load(store.CACHE / "mask_has_lesion.npy")
    attr = np.load(store.CACHE / "mask_attr.npy", mmap_mode="r")
    presence = attr.reshape(len(attr), 5, -1).max(2).sum(0).tolist()
    print(f"masks: {how} has_lesion={int(has.sum())} attr_rows={len(attr)} presence={dict(zip(ATTRIBUTES, presence, strict=True))}")
    print(pd.crosstab(images.dx, has).to_string())
    store.mark_done(folder, key, started, how=how, has_lesion=int(has.sum()), attr_rows=len(attr))
