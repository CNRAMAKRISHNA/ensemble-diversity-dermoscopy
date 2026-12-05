import numpy as np
import pytest
import torch

from ensdiv import attribution as attr


class Tiny(torch.nn.Module):
    def __init__(self, bias=None, temperature=1.0):
        super().__init__()
        torch.manual_seed(0)
        self.stages = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, 3, padding=1), torch.nn.GELU(), torch.nn.Conv2d(6, 6, 3, padding=1), torch.nn.GELU()
        )
        self.fc = torch.nn.Linear(6, 4)
        self.temperature = temperature
        self.bias = torch.zeros(4) if bias is None else bias

    def forward(self, x):
        return self.fc(self.stages(x).mean((2, 3))) * self.temperature + self.bias

    def get_classifier(self):
        return self.fc


def pixel(**kw):
    return attr.Pixel(Tiny(**kw), torch.full((1, 3, 1, 1), 0.5), torch.full((1, 3, 1, 1), 0.25)).eval()


@pytest.fixture
def x():
    return torch.rand(3, 3, 16, 16, generator=torch.Generator().manual_seed(1))


def test_ig_completeness(x):
    m = pixel()
    cls = torch.tensor([0, 1, 2])
    _, err = attr.integrated_gradients(lambda u: m(u).gather(1, cls[:, None])[:, 0], x, attr.blur(x), 64)
    assert err.max() < 0.02


def test_ig_blur_baseline_completeness_on_black(x):
    m = pixel()
    _, err = attr.integrated_gradients(lambda u: m(u)[:, 1], x, attr.black(x), 64)
    assert err.max() < 0.02


def norm(a):
    return a / a.flatten(1).abs().amax(1).view(-1, 1, 1)


def test_t3_invariance_to_bias_and_temperature(x):
    cls = torch.tensor([2, 0, 3])
    base = pixel()
    biased = pixel(bias=torch.tensor([3.0, -2.0, 5.0, 1.0]))
    hot = pixel(temperature=2.5)

    def ig(m):
        return attr.integrated_gradients(lambda u: m(u).gather(1, cls[:, None])[:, 0], x, attr.blur(x), 32)[0]

    ref_ig, ref_cam = ig(base), attr.gradcam(base, "convnext_t", x, cls)
    assert torch.allclose(ig(biased), ref_ig, atol=1e-5)
    assert torch.allclose(attr.gradcam(biased, "convnext_t", x, cls), ref_cam, atol=1e-5)
    assert torch.allclose(norm(ig(hot)), norm(ref_ig), atol=1e-4)
    assert torch.allclose(attr.gradcam(hot, "convnext_t", x, cls), ref_cam, atol=1e-4)
    assert ref_cam.max() > 0


def test_gradcam_zero_map_stays_zero(x):
    m = pixel()
    for p in m.parameters():
        p.data.zero_()
    cam = attr.gradcam(m, "convnext_t", x, torch.zeros(3, dtype=torch.long))
    assert cam.shape == (3, 16, 16) and cam.abs().max() == 0


def quadrant_score(u):
    return torch.sigmoid(8 * (u[:, :, :8, :8].mean((1, 2, 3)) - 0.5))


def test_deletion_auc_of_true_saliency_beats_random():
    x = torch.ones(4, 3, 16, 16)
    sal = torch.zeros(4, 16, 16)
    sal[:, :8, :8] = 1
    out = attr.deletion_insertion(quadrant_score, x, torch.zeros_like(x), sal, grid=4, steps=8)
    assert (out["deletion"] < out["deletion_random"] - 0.05).all()
    assert (out["insertion"] > out["insertion_random"] + 0.05).all()
    assert out["deletion"].max() < 0.2


def test_mask_energy_and_pointing_on_hand_made_maps():
    sal = torch.zeros(2, 8, 8)
    sal[0, :4, :4] = 1
    sal[1, 6, 6] = -3
    sal[1, 0, 0] = 1
    mask = torch.zeros(2, 8, 8, dtype=torch.bool)
    mask[:, :4, :4] = True
    assert np.allclose(attr.mask_energy(sal, mask), [1.0, 0.25])
    assert np.allclose(attr.pointing(sal, mask), [1.0, 0.0])


def test_localisation_shares():
    sal = torch.zeros(1, 20, 20)
    sal[0, 0, 0] = 1
    sal[0, 10, 10] = 1
    lesion = torch.zeros(1, 20, 20, dtype=torch.bool)
    lesion[0, 8:12, 8:12] = True
    image = torch.ones(1, 3, 20, 20)
    image[0, :, 0, 0] = 0
    loc = attr.localisation(sal, lesion, image)
    assert np.allclose(loc["energy"], 0.5) and np.allclose(loc["off_lesion"], 0.5)
    assert np.allclose(loc["border"], 0.5) and np.allclose(loc["dark_corner"], 0.5)


def test_spearman_and_iou():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(3, 28, 28, generator=g)
    assert np.allclose(attr.spearman(a, a, 7), 1, atol=1e-5)
    assert np.allclose(attr.spearman(a, -a, 7), -1, atol=1e-5)
    assert np.allclose(attr.topk_iou(a, a, 0.2, 7), 1)
    b = torch.rand(3, 28, 28, generator=g)
    assert (attr.spearman(a, b, 7) < 0.9).all()


def test_spearman_of_sparse_maps_has_no_tie_artifact():
    a = torch.zeros(1, 14, 14)
    b = torch.zeros(1, 14, 14)
    a[0, :3, :3] = 1
    b[0, -3:, -3:] = 1
    assert attr.spearman(a, b, 14)[0] < 0.1


def test_cascading_randomisation_decorrelates(x):
    m = pixel()
    big = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    rho = attr.cascading_randomisation(m, "convnext_t", big, torch.tensor([0, 1]))
    assert rho.shape == (2, 3)
    assert rho[:, 2].mean() < 0.8
    assert torch.equal(m.net.fc.weight, Tiny().fc.weight)
