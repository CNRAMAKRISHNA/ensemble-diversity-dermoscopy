import copy
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F


class Pixel(torch.nn.Module):
    """wraps a network so it takes images in [0, 1] pixel space and normalises inside."""

    def __init__(self, net: torch.nn.Module, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.net = net
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    if arch.startswith("convnext"):
        return model.stages[-1]
    if arch.startswith("swin"):
        return model.layers[-1]
    return model.blocks[-1].norm1


def to_map(act: torch.Tensor, arch: str) -> torch.Tensor:
    """(b, c, h, w) feature map from a target-layer activation; vit keeps the last 256 patch tokens as 16 x 16."""
    if arch.startswith("swin"):
        return act.permute(0, 3, 1, 2)
    if arch.startswith("dinov2"):
        tok = act[:, -256:]
        return tok.transpose(1, 2).reshape(act.shape[0], -1, 16, 16)
    return act


def gradcam(model: Pixel, arch: str, x: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    """(b, h, w) relu grad-cam of the target logit, max-normalised per image; a zero map stays zero. fp32."""
    store = {}
    handle = target_layer(model.net, arch).register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    x = x.detach().float().requires_grad_(True)
    try:
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            logits = model(x)
            g = torch.autograd.grad(logits.gather(1, cls[:, None]).sum(), store["a"])[0]
    finally:
        handle.remove()
    a = to_map(store["a"].detach(), arch).float()
    g = to_map(g, arch).float()
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
    cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return cam / cam.flatten(1).amax(1).clamp(min=1e-12).view(-1, 1, 1)


def integrated_gradients(
    fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, baseline: torch.Tensor, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """signed (b, h, w) attribution summed over channels with the midpoint rule, and the completeness error
    |sum attr - (fn(x) - fn(baseline))| / (|fn(x) - fn(baseline)| + 1e-6). fn maps a batch to one scalar per image."""
    x, baseline = x.detach(), baseline.detach()
    total = torch.zeros_like(x)
    for alpha in (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps:
        xi = (baseline + alpha * (x - baseline)).requires_grad_(True)
        with torch.enable_grad():
            total += torch.autograd.grad(fn(xi).sum(), xi)[0]
    attr = ((x - baseline) * total / steps).sum(1)
    with torch.no_grad():
        delta = fn(x) - fn(baseline)
    err = (attr.flatten(1).sum(1) - delta).abs() / (delta.abs() + 1e-6)
    return attr.detach(), err.detach()


def blur(x: torch.Tensor) -> torch.Tensor:
    """separable 21-tap gaussian over [-3, 3] sigmas with reflect padding."""
    k = torch.exp(-(torch.linspace(-3, 3, 21, device=x.device, dtype=x.dtype) ** 2) / 2)
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(x.shape[1], 1, 1, 1)
    y = F.conv2d(F.pad(x, (10, 10, 0, 0), mode="reflect"), k, groups=x.shape[1])
    return F.conv2d(F.pad(y, (0, 0, 10, 10), mode="reflect"), k.transpose(2, 3), groups=x.shape[1])


def black(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)


BASELINES = {"blur": blur, "black": black}


def _auc(curve: list[torch.Tensor], steps: int) -> np.ndarray:
    return np.trapezoid(torch.stack(curve, 1).cpu().numpy(), dx=1 / steps, axis=1)


@torch.no_grad()
def deletion_insertion(
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    baseline: torch.Tensor,
    saliency: torch.Tensor,
    grid: int,
    steps: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """auc of the target score as the top grid cells (by saliency) are moved to the baseline (deletion) or
    from the baseline into x (insertion), for the given saliency and for a random one."""
    b, cells = x.shape[0], grid * grid
    gen = torch.Generator(device=x.device).manual_seed(seed)
    random = torch.rand(b, cells, device=x.device, generator=gen)
    pooled = F.interpolate(saliency[:, None].float(), size=(grid, grid), mode="area").flatten(1)
    out = {}
    for name, s in (("", pooled), ("_random", random)):
        order = s.argsort(1, descending=True)
        dele, ins = [], []
        for t in range(steps + 1):
            k = round(cells * t / steps)
            m = torch.zeros(b, cells, device=x.device)
            if k:
                m.scatter_(1, order[:, :k], 1.0)
            m = F.interpolate(m.view(b, 1, grid, grid), size=x.shape[-2:], mode="nearest")
            dele.append(score_fn(x * (1 - m) + baseline * m).float())
            ins.append(score_fn(baseline * (1 - m) + x * m).float())
        out["deletion" + name] = _auc(dele, steps)
        out["insertion" + name] = _auc(ins, steps)
    return out


def _share(sal: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    a = sal.abs().flatten(1)
    return (a * region.flatten(1).float()).sum(1) / (a.sum(1) + 1e-8)


def mask_energy(sal: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """share of |saliency| inside the mask; both (b, h, w) at the same size."""
    return _share(sal, mask).cpu().numpy()


def pointing(sal: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """1 when the |saliency| maximum falls inside the mask."""
    top = sal.abs().flatten(1).argmax(1, keepdim=True)
    return mask.flatten(1).float().gather(1, top)[:, 0].cpu().numpy()


def localisation(sal: torch.Tensor, lesion: torch.Tensor, image: torch.Tensor) -> dict[str, np.ndarray]:
    """lesion energy, pointing, and the |saliency| share off the lesion, in the outer 10% frame, and on dark
    pixels (luminance < 0.1) outside the lesion. image is (b, 3, h, w) in [0, 1]."""
    h, w = sal.shape[-2:]
    band = round(0.1 * min(h, w))
    frame = torch.ones(h, w, dtype=torch.bool, device=sal.device)
    frame[band : h - band, band : w - band] = False
    lum = (image * torch.tensor([0.299, 0.587, 0.114], device=image.device).view(1, 3, 1, 1)).sum(1)
    dark = (lum < 0.1) & ~lesion.bool()
    return {
        "energy": mask_energy(sal, lesion),
        "pointing": pointing(sal, lesion),
        "off_lesion": _share(sal, ~lesion.bool()).cpu().numpy(),
        "border": _share(sal, frame.expand_as(sal)).cpu().numpy(),
        "dark_corner": _share(sal, dark).cpu().numpy(),
    }


def _ranks(v: torch.Tensor) -> torch.Tensor:
    lt = (v[:, :, None] > v[:, None, :]).sum(-1).float()
    eq = (v[:, :, None] == v[:, None, :]).sum(-1).float()
    return lt + 0.5 * (eq - 1)


def _pool(a: torch.Tensor, grid: int) -> torch.Tensor:
    return F.interpolate(a[:, None].float(), size=(grid, grid), mode="area").flatten(1)


def spearman(a: torch.Tensor, b: torch.Tensor, grid: int = 14) -> np.ndarray:
    """spearman correlation of two (b, h, w) maps after grid x grid area pooling, ties ranked by their mean."""
    ra, rb = _ranks(_pool(a, grid)), _ranks(_pool(b, grid))
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return ((ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-12)).cpu().numpy()


def topk_iou(a: torch.Tensor, b: torch.Tensor, frac: float = 0.2, grid: int = 14) -> np.ndarray:
    """iou of the top frac cells of two non-negative maps; cells with zero value never count."""
    fa, fb = _pool(a, grid), _pool(b, grid)
    k = int(grid * grid * frac)
    ma = torch.zeros_like(fa).scatter_(1, fa.topk(k, 1).indices, 1) * (fa > 0)
    mb = torch.zeros_like(fb).scatter_(1, fb.topk(k, 1).indices, 1) * (fb > 0)
    union = ((ma + mb) > 0).sum(1).clamp(min=1)
    return ((ma * mb).sum(1) / union).cpu().numpy()


def _reinit(module: torch.nn.Module, generator: torch.Generator) -> None:
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
        else:
            for p in m.parameters(recurse=False):
                p.data = torch.randn(p.shape, generator=generator).mul_(0.02).to(p)


def randomisation_groups(net: torch.nn.Module, arch: str) -> list[torch.nn.Module]:
    """modules re-initialised cumulatively: classifier head, last stage or block, whole network."""
    last = target_layer(net, arch)
    if arch.startswith("dinov2"):
        last = net.blocks[-1]
    return [net.get_classifier(), last, net]


def cascading_randomisation(model: Pixel, arch: str, x: torch.Tensor, cls: torch.Tensor, seed: int = 0) -> np.ndarray:
    """(b, 3) spearman of the grad-cam map with the original after re-initialising the head, then also the last
    stage or blocks, then the whole network."""
    ref = gradcam(model, arch, x, cls)
    clone = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    out = []
    for group in randomisation_groups(clone.net, arch):
        _reinit(group, gen)
        out.append(spearman(ref, gradcam(clone, arch, x, cls)))
    return np.stack(out, 1)
