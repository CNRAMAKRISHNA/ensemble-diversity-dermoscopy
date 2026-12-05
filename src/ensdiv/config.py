import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    return value


def load(smoke: bool = False, force: bool = False, path: Path = ROOT / "config.toml") -> SimpleNamespace:
    """config sections as attributes, plus raw (dict), is_smoke, force and out (outputs root)."""
    raw = tomllib.loads(path.read_text())
    cfg = _namespace(raw)
    cfg.raw = raw
    cfg.is_smoke = smoke
    cfg.force = force
    cfg.out = ROOT / ("outputs_smoke" if smoke else "outputs")
    return cfg


def key(*parts) -> str:
    """stable 12-char hash of json-serialisable parts; a stage's key covers every input that changes its result."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:8], 16)
