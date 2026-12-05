import time

import numpy as np
import open_clip
import timm
import torch
from transformers import CLIPModel

from ensdiv import augment, config, queue, sources, store
from ensdiv.cache import save_npy

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
INPUT_SIZE = 224


def timm_encoder(name: str, **kw):
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw)
    return m, m.pretrained_cfg["mean"], m.pretrained_cfg["std"], m


def openclip_encoder(hub: str):
    m, _, pre = open_clip.create_model_and_transforms(f"hf-hub:{hub}")
    norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
    return m, norm.mean, norm.std, m.encode_image


def monet_encoder():
    m = CLIPModel.from_pretrained("suinleelab/monet")

    def fn(x):
        out = m.get_image_features(pixel_values=x)
        return out if torch.is_tensor(out) else out.pooler_output

    return m, CLIP_MEAN, CLIP_STD, fn


ENCODERS = {
    "dinov2_b": lambda: timm_encoder("vit_base_patch14_dinov2.lvd142m", img_size=INPUT_SIZE),
    "dinov2_l": lambda: timm_encoder("vit_large_patch14_dinov2.lvd142m", img_size=INPUT_SIZE),
    "clip_b": lambda: timm_encoder("vit_base_patch16_clip_224.openai"),
    "convnext_b": lambda: timm_encoder("convnext_base.fb_in22k_ft_in1k"),
    "siglip2_b": lambda: openclip_encoder("timm/ViT-B-16-SigLIP2"),
    "biomedclip": lambda: openclip_encoder("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
    "monet": monet_encoder,
}


@torch.no_grad()
def extract_all(cfg, enc: str, tables: list[str]) -> dict[str, np.ndarray]:
    queue.guard(cfg)
    model, mean, std, fn = ENCODERS[enc]()
    model.cuda().eval()
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    out = {}
    for table in tables:
        queue.guard(cfg)
        x = np.load(store.CACHE / f"{table}.npy", mmap_mode="r")
        parts = []
        for i in range(0, len(x), cfg.features.batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i : i + cfg.features.batch])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                parts.append(fn(augment.eval_view(xb, INPUT_SIZE, mean, std)).float().cpu())
        out[table] = torch.cat(parts).numpy().astype(np.float16)
        save_npy(store.CACHE / "features" / f"{enc}__{table}.npy", out[table])
        print(f"features {enc} {table}: built shape={out[table].shape}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def invalid(path, rows: int) -> str | None:
    """reason an existing feature file is unusable, or None when rows, dtype and values are fine."""
    if not path.exists():
        return "missing"
    f = np.load(path)
    if f.ndim != 2 or f.shape[0] != rows:
        return f"shape {f.shape}, expected {rows} rows"
    if f.dtype != np.float16 or not np.isfinite(f).all():
        return f"dtype {f.dtype} or non-finite values"
    return None


def run(cfg, folds: list[int]) -> None:
    rows = {t: len(np.load(store.CACHE / f"{t}.npy", mmap_mode="r")) for t in sources.TABLES}
    for enc in cfg.features.encoders:
        started = time.time()
        folder = store.CACHE / "manifests" / f"features_{enc}"
        key = config.key("features", enc, rows, INPUT_SIZE)
        if store.is_done(folder, key, cfg.force):
            print(f"features {enc}: done")
            continue
        todo = [t for t in rows if invalid(store.CACHE / "features" / f"{enc}__{t}.npy", rows[t])]
        if todo:
            extract_all(cfg, enc, todo)
        for t in rows:
            f = np.load(store.CACHE / "features" / f"{enc}__{t}.npy")
            print(f"features {enc} {t}: shape={f.shape} dtype={f.dtype} range=[{float(f.min()):.2f}, {float(f.max()):.2f}]")
        store.mark_done(folder, key, started, built=todo, rows=rows)
