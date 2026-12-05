import time

import numpy as np
import pandas as pd
import pytest

from ensdiv import config, pool, store


def test_key_is_stable_and_order_free():
    assert config.key({"a": 1, "b": [1, 2]}) == config.key({"b": [1, 2], "a": 1})
    assert config.key({"a": 1}) != config.key({"a": 2})
    assert config.seed_for("ft", "convnext_t", 0) == config.seed_for("ft", "convnext_t", 0)


def test_config_loads_every_section():
    cfg = config.load(smoke=True)
    assert cfg.is_smoke and cfg.out.name == "outputs_smoke"
    for section in ("guard", "data", "groups", "heads", "train", "pools", "ensemble", "diversity", "explain", "stats", "smoke"):
        assert hasattr(cfg, section)
    ids = {m for members in cfg.raw["pools"].values() for m in members}
    for m in ids:
        assert pool.parse(m).id == m
    for name in cfg.ensemble.pools + cfg.diversity.pools:
        assert name in cfg.raw["pools"]


def test_atomic_saves_round_trip(tmp_path):
    store.save_npz(tmp_path / "a" / "x.npz", v=np.arange(5, dtype=np.float32))
    assert np.array_equal(store.load_npz(tmp_path / "a" / "x.npz")["v"], np.arange(5))
    store.save_json(tmp_path / "j.json", {"v": np.float32(1.5), "a": np.arange(2)})
    assert store.load_json(tmp_path / "j.json") == {"v": 1.5, "a": [0, 1]}
    store.save_table(tmp_path / "t.csv", pd.DataFrame({"a": [1, 2]}))
    assert pd.read_csv(tmp_path / "t.csv").a.tolist() == [1, 2]
    assert not [p for p in tmp_path.rglob("*.tmp")]


def test_done_marker_respects_key_and_force(tmp_path):
    assert not store.is_done(tmp_path, "k1")
    store.mark_done(tmp_path, "k1", time.time())
    assert store.is_done(tmp_path, "k1")
    assert not store.is_done(tmp_path, "k2")
    assert not store.is_done(tmp_path, "k1", force=True)


def test_member_parse_round_trip():
    for s in [
        "ft:convnext_t:s0",
        "ft:dinov2_s:s1:image",
        "head:dinov2_l:mlp:1:s0",
        "head:monet:linear:0:s1:lesion",
        "head:clip_b:mlp:2:s0",
    ]:
        assert pool.parse(s).id == s
    with pytest.raises(ValueError):
        pool.parse("other:x")


def test_indices_are_disjoint_and_cover_rows():
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({"fold_grouped": rng.integers(0, 5, 1000), "inner_grouped": rng.random(1000) < 0.1})
    for k in range(5):
        tr, inn, te = pool.indices(meta, "grouped", k)
        assert not set(tr) & set(inn) and not set(tr) & set(te) and not set(inn) & set(te)
        assert len(tr) + len(inn) + len(te) == 1000
        assert (meta.fold_grouped.to_numpy()[te] == k).all()


def test_pool_load_aligns_and_rejects_mismatch(tmp_path, monkeypatch):
    meta = pd.DataFrame({"y": np.arange(20) % 8})
    monkeypatch.setattr(pool, "folds_table", lambda: meta)
    a, b = pool.parse("ft:convnext_t:s0"), pool.parse("ft:swin_t:s0")
    for m in (a, b):
        store.save_npz(
            pool.logits_path(tmp_path, m, 0),
            test_idx=np.arange(10),
            test=np.zeros((10, 8), np.float32),
            inner_idx=np.arange(10, 15),
            inner=np.ones((5, 8), np.float32),
            ph2=np.zeros((3, 8), np.float32),
        )
    p = pool.load(tmp_path, [a.id, b.id], 0, ["ph2"])
    assert p.test.shape == (10, 2, 8) and p.inner.shape == (5, 2, 8) and p.external["ph2"].shape == (3, 2, 8)
    assert np.array_equal(p.y_test, np.arange(10) % 8)
    store.save_npz(
        pool.logits_path(tmp_path, b, 0),
        test_idx=np.arange(1, 11),
        test=np.zeros((10, 8), np.float32),
        inner_idx=np.arange(10, 15),
        inner=np.ones((5, 8), np.float32),
    )
    with pytest.raises(ValueError):
        pool.load(tmp_path, [a.id, b.id], 0)
    with pytest.raises(ValueError):
        pool.load(tmp_path, [a.id, "ft:swin_t:s0:image"], 0)
