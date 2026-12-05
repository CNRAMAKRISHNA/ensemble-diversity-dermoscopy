import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from ensdiv import config, sources, store

SIZE = 288
WORKERS = 12
KEEP = {"image", "dx", "y", "path", "mask_path", "lesion_id", "source", "sex", "anatom_site_general", "age_approx", "clinical"}


def square(img: np.ndarray, interp: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = SIZE / min(h, w)
    img = cv2.resize(img, (max(SIZE, round(w * s)), max(SIZE, round(h * s))), interpolation=interp)
    h, w = img.shape[:2]
    t, left = (h - SIZE) // 2, (w - SIZE) // 2
    return img[t : t + SIZE, left : left + SIZE]


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(path)
    return square(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.INTER_AREA)


def save_npy(path, array: np.ndarray) -> None:
    tmp = f"{path}.tmp.npy"
    np.save(tmp, array)
    os.replace(tmp, path)


def table_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in df.columns if c in KEEP]].reset_index(drop=True)


def adoptable(name: str, df: pd.DataFrame) -> str | None:
    """reason the cached images for a table cannot be adopted, or None when they match."""
    npy, parquet = store.CACHE / f"{name}.npy", store.CACHE / f"{name}.parquet"
    if not npy.exists() or not parquet.exists():
        return "missing files"
    arr = np.load(npy, mmap_mode="r")
    if arr.shape != (len(df), SIZE, SIZE, 3) or arr.dtype != np.uint8:
        return f"shape {arr.shape} dtype {arr.dtype}"
    if pd.read_parquet(parquet, columns=["image"]).image.tolist() != df.image.tolist():
        return "image order differs"
    return None


def build(name: str, df: pd.DataFrame) -> None:
    path = store.CACHE / f"{name}.npy"
    tmp = f"{path}.tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(df), SIZE, SIZE, 3))
    with Pool(WORKERS) as pool:
        for i, arr in enumerate(pool.imap(load_rgb, df.path.tolist(), chunksize=32)):
            out[i] = arr
    out.flush()
    del out
    os.replace(tmp, path)
    store.save_table(store.CACHE / f"{name}.parquet", table_columns(df))


def run(cfg, folds: list[int]) -> None:
    for name, loader in sources.TABLES.items():
        started = time.time()
        df = loader().reset_index(drop=True)
        folder = store.CACHE / "manifests" / f"cache_{name}"
        key = config.key("cache", name, SIZE, df.image.tolist())
        if store.is_done(folder, key, cfg.force):
            print(f"cache {name}: done")
            continue
        reason = adoptable(name, df)
        if reason:
            print(f"cache {name}: building ({reason})")
            build(name, df)
            how = "built"
        else:
            how = "adopted"
        arr = np.load(store.CACHE / f"{name}.npy", mmap_mode="r")
        print(f"cache {name}: {how} shape={arr.shape} dtype={arr.dtype} first_row_mean={float(arr[0].mean()):.1f}")
        store.mark_done(folder, key, started, rows=len(df), how=how)
