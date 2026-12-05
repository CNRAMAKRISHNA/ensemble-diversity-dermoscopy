import timm
import torch

ARCHS = {
    "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "convnext_b": "convnext_base.fb_in22k_ft_in1k",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
}


def is_vit(arch: str) -> bool:
    return arch.startswith("dinov2")


def make(arch: str, classes: int = 8, pretrained: bool = True) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    """timm model with a fresh classes-way head, plus its normalisation mean and std shaped (1, 3, 1, 1)."""
    kw = {"img_size": 224} if is_vit(arch) else {}
    m = timm.create_model(ARCHS[arch], pretrained=pretrained, num_classes=classes, **kw)
    cfg = m.pretrained_cfg
    return m, torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)
