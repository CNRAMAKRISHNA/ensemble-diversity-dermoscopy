import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_float(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 3, 1, 2).float().div_(255)


def normalize(x: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    return (x - mean.to(x.device)) / std.to(x.device)


def eval_view(x_uint8: torch.Tensor, size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    x = to_float(x_uint8)
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return normalize(x, mean, std)


def train_view(x_uint8: torch.Tensor, size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, scale=(0.35, 1.0)) -> torch.Tensor:
    x = to_float(x_uint8)
    b, dev = x.shape[0], x.device
    area = torch.empty(b, device=dev).uniform_(*scale)
    logr = torch.empty(b, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3))
    sx = torch.sqrt(area * torch.exp(logr)).clamp(max=1.0)
    sy = torch.sqrt(area / torch.exp(logr)).clamp(max=1.0)
    theta = torch.empty(b, device=dev).uniform_(-math.pi, math.pi)
    fx = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    tx = (1 - sx) * torch.empty(b, device=dev).uniform_(-1, 1)
    ty = (1 - sy) * torch.empty(b, device=dev).uniform_(-1, 1)
    c, s = torch.cos(theta), torch.sin(theta)
    a = torch.stack([torch.stack([c * sx * fx, -s * sy, tx], 1), torch.stack([s * sx * fx, c * sy, ty], 1)], 1)
    grid = F.affine_grid(a, (b, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    bright = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    contrast = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    sat = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = x * bright
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * contrast + m
    g = x.mean(dim=1, keepdim=True)
    x = (x - g) * sat + g
    shift = torch.empty(b, 3, 1, 1, device=dev).uniform_(-0.03, 0.03)
    x = (x + shift).clamp_(0, 1)
    return normalize(x, mean, std)
