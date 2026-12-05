from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ensdiv import store


@dataclass(frozen=True)
class Member:
    """one ensemble member: a fine-tuned network (ft) or a frozen-encoder head (head)."""

    kind: str
    model: str
    seed: int
    split: str = "grouped"
    head: str = ""
    tau: float = 1.0
    tag: str = ""

    @property
    def id(self) -> str:
        tail = "" if self.split == "grouped" else f":{self.split}"
        if self.kind == "ft":
            return f"ft:{self.model}:s{self.seed}{tail}" + (f"@{self.tag}" if self.tag else "")
        return f"head:{self.model}:{self.head}:{self.tau:g}:s{self.seed}{tail}"

    @property
    def folder(self) -> str:
        if self.kind == "ft":
            return f"train/{self.model}-s{self.seed}-{self.split}" + (f"-{self.tag}" if self.tag else "")
        return f"heads/{self.model}-{self.head}-tau{self.tau:g}-s{self.seed}-{self.split}"


def parse(member_id: str) -> Member:
    """ft:<arch>:s<seed>[:<split>][@<tag>] or head:<encoder>:<linear|mlp>:<tau>:s<seed>[:<split>]; a tag names a variant
    of a fine-tuned member (tta: test-time augmentation)."""
    member_id, _, tag = member_id.partition("@")
    p = member_id.split(":")
    if p[0] == "ft":
        return Member("ft", p[1], int(p[2][1:]), p[3] if len(p) > 3 else "grouped", tag=tag)
    if p[0] == "head":
        return Member("head", p[1], int(p[4][1:]), p[5] if len(p) > 5 else "grouped", head=p[2], tau=float(p[3]))
    raise ValueError(member_id)


def logits_path(out: Path, member: Member, fold: int) -> Path:
    return Path(out) / member.folder / f"fold{fold}" / "logits.npz"


def folds_table() -> pd.DataFrame:
    """cache/folds.parquet: one row per isic 2019 image, columns y, group, fold_<split>, inner_<split>."""
    return pd.read_parquet(store.CACHE / "folds.parquet")


def indices(meta: pd.DataFrame, split: str, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """train, inner and test row indices for one split and fold; inner is held out from training for every fit."""
    f = meta[f"fold_{split}"].to_numpy()
    inner = meta[f"inner_{split}"].to_numpy()
    train = np.flatnonzero((f != fold) & ~inner)
    held = np.flatnonzero((f != fold) & inner)
    test = np.flatnonzero(f == fold)
    return train, held, test


def external_table(name: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """labels, keep mask (not near-duplicate of isic 2019) and the label subset an external set covers."""
    y = pd.read_parquet(store.CACHE / f"{name}.parquet").y.to_numpy().astype(int)
    keep = np.ones(len(y), bool)
    overlap = store.CACHE / f"overlap_{name}.npy"
    if overlap.exists():
        keep[np.load(overlap)] = False
    return y, keep, sorted(set(y.tolist()))


@dataclass
class Pool:
    names: list[str]
    split: str
    fold: int
    test_idx: np.ndarray
    inner_idx: np.ndarray
    test: np.ndarray
    inner: np.ndarray
    y_test: np.ndarray
    y_inner: np.ndarray
    external: dict[str, np.ndarray] = field(default_factory=dict)


def load(out: Path, member_ids: list[str], fold: int, external: list[str] = ()) -> Pool:
    """aligned raw logits (n, m, k) of several members for one fold; raises if members disagree on indices or split."""
    members = [parse(m) for m in member_ids]
    splits = {m.split for m in members}
    if len(splits) != 1:
        raise ValueError(f"members mix splits {splits}")
    files = [store.load_npz(logits_path(out, m, fold)) for m in members]
    for f in files[1:]:
        if not (np.array_equal(f["test_idx"], files[0]["test_idx"]) and np.array_equal(f["inner_idx"], files[0]["inner_idx"])):
            raise ValueError("members disagree on test or inner indices")
    y = folds_table().y.to_numpy().astype(int)
    pool = Pool(
        names=list(member_ids),
        split=splits.pop(),
        fold=fold,
        test_idx=files[0]["test_idx"],
        inner_idx=files[0]["inner_idx"],
        test=np.stack([f["test"] for f in files], 1).astype(np.float64),
        inner=np.stack([f["inner"] for f in files], 1).astype(np.float64),
        y_test=y[files[0]["test_idx"]],
        y_inner=y[files[0]["inner_idx"]],
    )
    for name in external:
        pool.external[name] = np.stack([f[name] for f in files], 1).astype(np.float64)
    return pool


def folds_for(cfg, member_ids: list[str], folds: list[int]) -> list[int]:
    """the requested folds restricted to those trained for every fine-tuned member's split ([train] split_folds)."""
    limits = cfg.raw["train"].get("split_folds", {})
    out = list(folds)
    for m in map(parse, member_ids):
        if m.kind == "ft" and m.split in limits:
            out = [k for k in out if k in limits[m.split]]
    return out


def available(out: Path, member_ids: list[str], folds: list[int]) -> bool:
    return all(logits_path(out, parse(m), k).exists() for m in member_ids for k in folds)
