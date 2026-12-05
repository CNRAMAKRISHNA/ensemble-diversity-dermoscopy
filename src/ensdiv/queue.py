import importlib
import os
import subprocess
import time
from pathlib import Path

import psutil

STAGES = [
    "verify",
    "cache",
    "groups",
    "masks",
    "features",
    "heads",
    "train",
    "evaluate",
    "diversity",
    "ensemble",
    "explain",
    "stats",
    "analysis",
    "recalibration",
    "clinical",
    "weak_classes",
    "controls",
    "sanity",
    "tta",
    "figures",
    "tables",
]
GPU_STAGES = {"groups", "features", "heads", "train", "explain", "controls", "sanity", "tta"}


def _smi(field: str) -> float:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30
    )
    return float(out.stdout.strip().splitlines()[0])


def resources() -> dict:
    return {
        "ram_free_gb": round(psutil.virtual_memory().available / 2**30, 1),
        "gpu_free_mb": _smi("memory.free"),
    }


def guard(cfg) -> None:
    """block until free ram and free gpu memory meet config.toml [guard]."""
    g = cfg.guard
    while True:
        r = resources()
        ok = r["ram_free_gb"] >= g.min_ram_gb and r["gpu_free_mb"] >= g.min_gpu_free_mb
        if ok:
            return
        print(
            f"{time.strftime('%H:%M:%S')} guard waiting {r} need ram>={g.min_ram_gb} gpu>={g.min_gpu_free_mb}",
            flush=True,
        )
        time.sleep(g.wait_seconds)


def _lock(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".lock"
    if lock.exists():
        pid = int(lock.read_text() or 0)
        if pid and psutil.pid_exists(pid):
            raise SystemExit(f"another ensdiv run holds {lock} (pid {pid})")
    lock.write_text(str(os.getpid()))
    return lock


def run(cfg, stages: list[str], folds: list[int]) -> None:
    lock = _lock(cfg.out)
    try:
        for name in stages:
            start = time.time()
            print(f"{time.strftime('%H:%M:%S')} stage {name} start folds={folds}", flush=True)
            if name in GPU_STAGES:
                guard(cfg)
            importlib.import_module(f"ensdiv.{name}").run(cfg, folds)
            print(f"{time.strftime('%H:%M:%S')} stage {name} done in {time.time() - start:.0f}s", flush=True)
    finally:
        lock.unlink(missing_ok=True)
