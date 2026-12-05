import json
import time
from pathlib import Path

import psutil

from ensdiv import queue


def report(out: Path) -> str:
    lines = [time.strftime("%Y-%m-%d %H:%M:%S")]
    lock = out / ".lock"
    pid = int(lock.read_text() or 0) if lock.exists() else 0
    lines.append(f"run: {'running pid ' + str(pid) if pid and psutil.pid_exists(pid) else 'not running'}")
    try:
        lines.append(f"resources: {queue.resources()}")
    except Exception as e:
        lines.append(f"resources: unavailable ({e})")
    for stage in ("heads", "train", "evaluate", "diversity", "ensemble", "explain", "stats"):
        manifests = list((out / stage).rglob("manifest.json"))
        if manifests:
            last = time.strftime("%H:%M", time.localtime(max(m.stat().st_mtime for m in manifests)))
            lines.append(f"{stage}: {len(manifests)} units done, last at {last}")
    logs = sorted(out.rglob("log.jsonl"), key=lambda p: p.stat().st_mtime)
    if logs:
        last = logs[-1]
        tail = last.read_text().strip().splitlines()[-1]
        lines.append(f"latest log {last.relative_to(out)} ({time.time() - last.stat().st_mtime:.0f}s ago): {json.loads(tail)}")
    return "\n".join(lines)
