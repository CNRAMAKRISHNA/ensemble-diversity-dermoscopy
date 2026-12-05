from types import SimpleNamespace

import numpy as np
import pandas as pd

from ensdiv import groups

CFG = SimpleNamespace(folds=3, inner_buckets=4, seed=0, splits=["grouped", "lesion", "image"])


def synthetic(n_lesions=60, per=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_lesions):
        dx = ["NV", "NV", "MEL", "BCC"][k % 4]
        for j in range(per):
            rows.append({"image": f"img{k}_{j}", "dx": dx, "y": 0, "lesion_id": f"L{k}" if j < per - 1 else None})
    meta = pd.DataFrame(rows)
    return meta.iloc[rng.permutation(len(meta))].reset_index(drop=True)


def near_duplicate_pairs(meta):
    a = meta.index[meta.image == "img0_0"][0]
    b = meta.index[meta.image == "img1_0"][0]
    return np.array([[min(a, b), max(a, b)]]), a, b


def test_union_find_merges_transitively():
    uf = groups.UnionFind(6)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(4, 5)
    r = groups.roots(uf, 6)
    assert r[0] == r[1] == r[2] and r[4] == r[5]
    assert len({r[0], r[3], r[4]}) == 3


def test_lesion_labels_leave_missing_ids_alone():
    meta = synthetic()
    g = groups.lesion_labels(meta)
    unlabeled = meta.lesion_id.isna().values
    assert len(set(g[unlabeled])) == unlabeled.sum()
    for _, idx in meta[~unlabeled].groupby("lesion_id").groups.items():
        assert len(set(g[list(idx)])) == 1


def test_near_duplicates_merge_lesions_in_grouped_only():
    meta = synthetic()
    pairs, a, b = near_duplicate_pairs(meta)
    none = np.zeros((0, 2), int)
    out = groups.assign_splits(meta, pairs, none, CFG)
    assert out.group[a] == out.group[b]
    assert out.group[meta.lesion_id == "L0"].iloc[0] == out.group[a]
    assert out.group[meta.lesion_id == "L1"].iloc[0] == out.group[b]
    assert out.group_lesion[a] != out.group_lesion[b]


def test_every_split_column_present_and_groups_never_span_folds():
    meta = synthetic()
    pairs, _, _ = near_duplicate_pairs(meta)
    out = groups.assign_splits(meta, pairs, np.zeros((0, 2), int), CFG)
    for split in CFG.splits:
        assert f"fold_{split}" in out and f"inner_{split}" in out
        assert set(out[f"fold_{split}"]) == {0, 1, 2}
    assert out.groupby("group").fold_grouped.nunique().max() == 1
    assert out.groupby("group_lesion").fold_lesion.nunique().max() == 1
    assert out.groupby("group").inner_grouped.nunique().max() == 1
    assert out.groupby("group_lesion").inner_lesion.nunique().max() == 1


def test_inner_never_overlaps_train_side_group_of_test():
    meta = synthetic()
    out = groups.assign_splits(meta, np.zeros((0, 2), int), np.zeros((0, 2), int), CFG)
    for split, col in [("grouped", "group"), ("lesion", "group_lesion")]:
        for k in range(CFG.folds):
            test_groups = set(out[col][out[f"fold_{split}"] == k])
            inner = out[(out[f"fold_{split}"] != k) & out[f"inner_{split}"]]
            assert not set(inner[col]) & test_groups


def test_assignment_is_deterministic_and_image_split_stratified():
    meta = synthetic()
    pairs = np.zeros((0, 2), int)
    a = groups.assign_splits(meta, pairs, pairs, CFG)
    b = groups.assign_splits(meta, pairs, pairs, CFG)
    pd.testing.assert_frame_equal(a, b)
    counts = pd.crosstab(a.fold_image, a.dx)
    assert (counts.max() - counts.min()).max() <= 1


def test_close_pairs_finds_hamming_and_cosine_neighbours_on_cpu():
    h = torch_bits([[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
    p = groups.close_pairs(h, h, groups.hamming, lambda s: s <= 1, True)
    assert p.tolist() == [[0, 1]]
    e = torch_bits([[1, 0], [0.99, 0.1], [0, 1]], norm=True)
    p = groups.close_pairs(e, e, groups.cosine, lambda s: s > 0.9, True)
    assert p.tolist() == [[0, 1]]
    q = groups.close_pairs(e[2:], e, groups.cosine, lambda s: s > 0.9, False)
    assert q.tolist() == [[0, 2]]


def torch_bits(values, norm=False):
    import torch

    t = torch.tensor(values, dtype=torch.float32)
    return torch.nn.functional.normalize(t, dim=1) if norm else t
