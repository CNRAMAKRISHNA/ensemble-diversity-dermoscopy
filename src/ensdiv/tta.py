import time

import numpy as np
import torch
from torch.nn.functional import log_softmax

from ensdiv import augment, config, members, queue, store
from ensdiv import pool as poolmod

VIEWS = 8


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """the k-th of the 8 flips and quarter turns of a (b, c, h, w) batch."""
    x = torch.rot90(x, k % 4, (2, 3))
    return torch.flip(x, (3,)) if k >= 4 else x


@torch.no_grad()
def predict(model, x, idx: np.ndarray, size: int, mean, std, batch: int) -> np.ndarray:
    """mean log-probabilities over the 8 dihedral views."""
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        xb = augment.eval_view(torch.from_numpy(x[idx[i : i + batch]]).cuda(), size, mean, std)
        acc = 0
        for k in range(VIEWS):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + log_softmax(model(dihedral(xb, k).contiguous(memory_format=torch.channels_last)).float(), 1)
        out.append((acc / VIEWS).cpu())
    return torch.cat(out).numpy()


def run_unit(cfg, base: poolmod.Member, fold: int) -> None:
    src = cfg.out / base.folder / f"fold{fold}"
    variant = poolmod.Member("ft", base.model, base.seed, base.split, tag="tta")
    folder = cfg.out / variant.folder / f"fold{fold}"
    key = config.key("tta", store.load_json(src / "manifest.json")["key"], VIEWS)
    if store.is_done(folder, key, cfg.force):
        return
    queue.guard(cfg)
    started = time.time()
    model, mean, std = members.make(base.model, pretrained=False)
    model.load_state_dict(torch.load(src / "model.pt", map_location="cpu"))
    model = model.cuda().to(memory_format=torch.channels_last)
    mean, std = mean.cuda(), std.cuda()
    t = cfg.train
    old = store.load_npz(src / "logits.npz")
    x = np.load(store.CACHE / "isic2019.npy", mmap_mode="r")
    out = {"test_idx": old["test_idx"], "inner_idx": old["inner_idx"]}
    out["test"] = predict(model, x, old["test_idx"], t.input_size, mean, std, t.eval_batch)
    out["inner"] = predict(model, x, old["inner_idx"], t.input_size, mean, std, t.eval_batch)
    for name in cfg.data.external:
        xe = np.load(store.CACHE / f"{name}.npy", mmap_mode="r")
        out[name] = predict(model, xe, np.arange(len(xe)), t.input_size, mean, std, t.eval_batch)
    store.save_npz(folder / "logits.npz", **out)
    store.mark_done(folder, key, started, views=VIEWS)
    print(f"tta {variant.id} fold{fold} in {time.time() - started:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()


def run(cfg, folds: list[int]) -> None:
    for spec in cfg.tta.members:
        base = poolmod.parse(spec)
        for fold in folds:
            if (cfg.out / base.folder / f"fold{fold}" / "model.pt").exists():
                run_unit(cfg, base, fold)
