import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ensdiv.config import ROOT

DATA = ROOT / "data"
CACHE = ROOT / "cache"


def _atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_npz(path: Path, **arrays) -> None:
    def write(tmp):
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)

    _atomic(Path(path), write)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_json(path: Path, obj) -> None:
    _atomic(Path(path), lambda tmp: Path(tmp).write_text(json.dumps(obj, indent=1, default=_jsonable)))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def save_table(path: Path, df: pd.DataFrame) -> None:
    path = Path(path)
    if path.suffix == ".parquet":
        _atomic(path, lambda tmp: df.to_parquet(tmp))
    else:
        _atomic(path, lambda tmp: df.to_csv(tmp, index=False))


def save_torch(path: Path, obj) -> None:
    import torch

    _atomic(Path(path), lambda tmp: torch.save(obj, tmp))


def is_done(folder: Path, key: str, force: bool = False) -> bool:
    m = Path(folder) / "manifest.json"
    return not force and m.exists() and load_json(m).get("key") == key


def _git() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src", "config.toml"))}


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for p in ("torch", "timm", "numpy", "scikit-learn", "open-clip-torch", "transformers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def mark_done(folder: Path, key: str, started: float, **extra) -> None:
    """write manifest.json last, so a folder counts as done only after all its outputs exist."""
    info = {
        "key": key,
        "seconds": round(time.time() - started, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": _git(),
        "versions": _versions(),
        "host": platform.node(),
    }
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception:
        pass
    info.update(extra)
    save_json(Path(folder) / "manifest.json", info)


class Log:
    """append-only jsonl log that also prints one compact line per record."""

    def __init__(self, path: Path, prefix: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix

    def __call__(self, **fields) -> None:
        fields = {"time": time.strftime("%H:%M:%S"), **fields}
        line = json.dumps(fields, default=_jsonable)
        with open(self.path, "a") as f:
            f.write(line + "\n")
        short = " ".join(f"{k}={_fmt(v)}" for k, v in fields.items())
        print(f"{self.prefix} {short}".strip(), flush=True)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)) and v and isinstance(v[0], float):
        return "[" + ",".join(f"{x:.3g}" for x in v) + "]"
    return str(v)
