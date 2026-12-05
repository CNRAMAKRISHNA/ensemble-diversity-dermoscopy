import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ensdiv import config, members, train


@pytest.fixture(scope="module")
def t():
    return config.load().train


def test_no_decay_set_and_full_coverage(t):
    model, _, _ = members.make("dinov2_s", pretrained=False)
    groups = train.param_groups(model, "dinov2_s", t)
    seen = [p for g in groups for p in g["params"]]
    assert len(seen) == len(list(model.parameters()))
    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in model.named_parameters():
        if p.ndim <= 1 or name.endswith(".bias") or name in ("pos_embed", "cls_token"):
            assert id(p) not in decayed, name
    assert any(n.endswith("attn.qkv.weight") and id(p) in decayed for n, p in model.named_parameters())


def test_vit_layer_decay_is_monotone_towards_the_top(t):
    model, _, _ = members.make("dinov2_s", pretrained=False)
    lr = {}
    for g in train.param_groups(model, "dinov2_s", t):
        for p in g["params"]:
            lr[id(p)] = g["lr"]
    by_name = dict(model.named_parameters())
    block_lr = [lr[id(by_name[f"blocks.{i}.attn.qkv.weight"])] for i in range(len(model.blocks))]
    assert all(a < b for a, b in zip(block_lr, block_lr[1:], strict=False))
    assert lr[id(by_name["patch_embed.proj.weight"])] < block_lr[0]
    assert lr[id(by_name["head.weight"])] == pytest.approx(t.lr * t.vit_lr_scale)


def test_convnet_groups_use_base_lr(t):
    model, _, _ = members.make("convnext_t", pretrained=False)
    groups = train.param_groups(model, "convnext_t", t)
    assert {g["lr"] for g in groups} == {t.lr}
    assert {g["weight_decay"] for g in groups} == {0.0, t.weight_decay}


def test_schedule_warms_up_then_cosines_to_zero():
    total, warm = 1000, 0.05
    f = np.array([train.lr_factor(s, total, warm) for s in range(total)])
    assert np.all(np.diff(f[:50]) > 0)
    assert f[49] == pytest.approx(1.0)
    assert np.all(np.diff(f[50:]) <= 1e-12)
    assert f[-1] < 1e-4
    assert f[50 + 475] == pytest.approx(0.5, abs=0.02)


def test_la_loss_is_ce_on_shifted_logits():
    g = torch.Generator().manual_seed(0)
    logits, y = torch.randn(32, 8, generator=g), torch.randint(0, 8, (32,), generator=g)
    prior = torch.randn(8, generator=g)
    assert torch.allclose(train.loss_fn(logits, y, prior), F.cross_entropy(logits + prior, y))
    assert torch.allclose(train.loss_fn(logits, y, torch.zeros(8)), F.cross_entropy(logits, y))
    assert train.loss_fn(logits.bfloat16(), y, prior).dtype == torch.float32


def test_balanced_accuracy_ignores_class_size():
    y = np.array([0] * 90 + [1] * 10)
    assert train.balanced_accuracy(y, np.zeros(100, int)) == pytest.approx(0.5)
