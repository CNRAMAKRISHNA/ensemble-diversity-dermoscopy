import numpy as np
import pandas as pd
import pytest
import torch

from ensdiv import config, heads, pool, store

D, N, EXT = 16, 600, 40


@pytest.fixture()
def env(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, N)
    centres = rng.normal(size=(8, D)) * 3

    def feats(labels):
        return (centres[labels] + rng.normal(size=(len(labels), D)) * 0.5).astype(np.float16)

    cache = tmp_path / "cache"
    (cache / "features").mkdir(parents=True)
    fold = np.arange(N) % 5
    meta = pd.DataFrame({"y": y, "fold_grouped": fold, "inner_grouped": (np.arange(N) // 5) % 10 == 0})
    meta.to_parquet(cache / "folds.parquet")
    np.save(cache / "features" / "dinov2_l__isic2019.npy", feats(y))
    for name in config.load().data.external:
        np.save(cache / "features" / f"dinov2_l__{name}.npy", feats(rng.integers(0, 8, EXT)))
    monkeypatch.setattr(store, "CACHE", cache)
    monkeypatch.setattr(heads, "DEVICE", "cpu")
    cfg = config.load(smoke=True)
    cfg.out = tmp_path / "out"
    cfg.heads.encoders, cfg.heads.kinds, cfg.heads.taus, cfg.heads.seeds = ["dinov2_l"], ["mlp"], [1.0], [0]
    cfg.heads.splits, cfg.heads.batch, cfg.heads.noise = ["grouped"], 128, 0.0
    cfg.smoke.head_epochs = 60
    cfg.raw["heads"].update(batch=128, noise=0.0)
    monkeypatch.setattr(heads.queue, "guard", lambda c: None)
    return cfg, meta


def test_head_learns_separable_features_and_writes_schema(env):
    cfg, meta = env
    heads.run(cfg, [0])
    member = pool.Member("head", "dinov2_l", 0, "grouped", head="mlp", tau=1.0)
    folder = cfg.out / member.folder / "fold0"
    z = store.load_npz(folder / "logits.npz")
    train, inner, test = pool.indices(meta, "grouped", 0)
    assert np.array_equal(z["test_idx"], test) and np.array_equal(z["inner_idx"], inner)
    assert z["test"].dtype == np.float32 and z["test"].shape == (len(test), 8)
    assert z["inner"].shape == (len(inner), 8)
    for name in cfg.data.external:
        assert z[name].shape == (EXT, 8) and z[name].dtype == np.float32
    assert (z["test"].argmax(1) == meta.y.to_numpy()[test]).mean() > 0.9
    manifest = store.load_json(folder / "manifest.json")
    assert manifest["encoder"] == "dinov2_l" and manifest["fold"] == 0 and manifest["smoke"] is True


def test_resumes_and_force_reruns(env):
    cfg, _ = env
    heads.run(cfg, [0])
    folder = cfg.out / "heads" / "dinov2_l-mlp-tau1-s0-grouped" / "fold0"
    before = (folder / "manifest.json").stat().st_mtime_ns
    heads.run(cfg, [0])
    assert (folder / "manifest.json").stat().st_mtime_ns == before
    cfg.force = True
    heads.run(cfg, [0])
    assert (folder / "manifest.json").stat().st_mtime_ns > before


def test_head_training_is_seed_deterministic(env):
    cfg, meta = env
    y = torch.as_tensor(meta.y.to_numpy())
    x = torch.randn(N, D)
    a = heads.train_head(x, y, torch.zeros(8), "linear", 0, cfg.heads, 5)
    b = heads.train_head(x, y, torch.zeros(8), "linear", 0, cfg.heads, 5)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_grid_sizes(env):
    cfg = config.load()
    n_grouped = len(cfg.heads.encoders) * len(cfg.heads.kinds) * len(cfg.heads.taus) * len(cfg.heads.seeds)
    members = heads.grid(cfg)
    assert len(members) == n_grouped + 2 * len(cfg.heads.split_encoders)
    assert len({m.id for m in members}) == len(members)
    smoke = heads.grid(config.load(smoke=True))
    assert {m.seed for m in smoke} == {0} and {m.model for m in smoke} == set(cfg.heads.encoders)
