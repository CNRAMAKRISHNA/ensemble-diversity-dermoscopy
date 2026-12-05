import gc
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from ensdiv import augment, config, members, pool, queue, store

NO_DECAY_NAMES = ("pos_embed", "cls_token", "reg_token", "mask_token", "relative_position_bias_table")


def no_decay(name: str, p: torch.Tensor) -> bool:
    return p.ndim <= 1 or name.endswith(".bias") or any(s in name for s in NO_DECAY_NAMES)


def vit_depth(name: str, blocks: int) -> int:
    """0 for embeddings and tokens, 1..blocks for each block, blocks + 1 for the final norm and head."""
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    if name.startswith(("head", "norm", "fc_norm")):
        return blocks + 1
    return 0


def param_groups(model: torch.nn.Module, arch: str, t) -> list[dict]:
    """adamw groups with decoupled decay; vit blocks get lr * vit_lr_scale * layer_decay ** (depth from the top)."""
    top = len(model.blocks) + 1 if members.is_vit(arch) else 0
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        lr = t.lr * t.vit_lr_scale * t.layer_decay ** (top - vit_depth(name, top - 1)) if top else t.lr
        wd = 0.0 if no_decay(name, p) else t.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def lr_factor(step: int, total: int, warmup_frac: float) -> float:
    """linear warmup over warmup_frac of the steps, then cosine to zero at the last step."""
    warm = max(1, round(warmup_frac * total))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def loss_fn(logits: torch.Tensor, y: torch.Tensor, log_prior: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float() + log_prior, y)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    present = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in present]))


@torch.no_grad()
def predict(model, x, idx: np.ndarray, size: int, mean, std, batch: int) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        xb = torch.from_numpy(x[idx[i : i + batch]]).pin_memory().cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(augment.eval_view(xb, size, mean, std).contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def cost(model, size: int) -> dict:
    model.eval()
    with FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, size, size, device="cuda"))
    x = torch.randn(64, 3, size, size, device="cuda").contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "gflops": fc.get_total_flops() / 1e9,
        "infer_ms_per_image": (time.time() - t0) / 10 / 64 * 1000,
    }


def load_batch(x, rows: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x[rows]).pin_memory()


def train_unit(cfg, arch, seed, split, fold, folder, key, meta, y_all):
    t = cfg.train
    started = time.time()
    unit_seed = config.seed_for("ft", arch, seed, split, fold)
    torch.manual_seed(unit_seed)
    np.random.seed(unit_seed)
    random.seed(unit_seed)
    rng = np.random.default_rng(unit_seed)
    torch.backends.cudnn.benchmark = True

    x = np.load(store.CACHE / "isic2019.npy", mmap_mode="r")
    train_idx, inner_idx, test_idx = pool.indices(meta, split, fold)
    if cfg.is_smoke:
        train_idx = np.sort(rng.permutation(train_idx)[: cfg.smoke.train_images])
    counts = np.bincount(y_all[train_idx], minlength=8)
    prior = torch.tensor(np.log(counts / counts.sum() + 1e-12), dtype=torch.float32, device="cuda")
    log_prior = prior if t.loss == "la" else torch.zeros_like(prior)
    y_gpu = torch.as_tensor(y_all, device="cuda")

    model, mean, std = members.make(arch)
    model = model.cuda().to(memory_format=torch.channels_last)
    mean, std = mean.cuda(), std.cuda()
    opt = torch.optim.AdamW(param_groups(model, arch, t), fused=True)
    epochs = 1 if cfg.is_smoke else t.epochs
    steps_per_epoch = len(train_idx) // t.batch
    total = min(cfg.smoke.max_steps, steps_per_epoch) if cfg.is_smoke else steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, t.warmup_frac))
    (folder / "log.jsonl").unlink(missing_ok=True)
    log = store.Log(folder / "log.jsonl", prefix=f"ft:{arch}:s{seed}:{split}:fold{fold}")
    torch.cuda.reset_peak_memory_stats()

    step = 0
    loader = ThreadPoolExecutor(1)
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(train_idx)
        losses, norms = [], []
        t0 = time.time()
        batches = [np.sort(perm[i * t.batch : (i + 1) * t.batch]) for i in range(steps_per_epoch)]
        pending = loader.submit(load_batch, x, batches[0])
        for i in range(steps_per_epoch):
            if step >= total:
                break
            bi = batches[i]
            xb = pending.result().cuda(non_blocking=True)
            if i + 1 < steps_per_epoch:
                pending = loader.submit(load_batch, x, batches[i + 1])
            yb = y_gpu[torch.as_tensor(bi, device="cuda")]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(augment.train_view(xb, t.input_size, mean, std).contiguous(memory_format=torch.channels_last))
            loss = loss_fn(logits, yb, log_prior)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            sched.step()
            losses.append(loss.detach())
            step += 1
        seen = len(losses) * t.batch
        torch.cuda.synchronize()
        elapsed = time.time() - t0
        inner = predict(model, x, inner_idx, t.input_size, mean, std, t.eval_batch)
        log(
            epoch=epoch + 1,
            step=step,
            loss=torch.stack(losses).mean().item(),
            lr=sched.get_last_lr()[-1],
            grad_norm=torch.stack(norms).mean().item(),
            imgs_per_s=seen / elapsed,
            peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20),
            inner_bal_acc=balanced_accuracy(y_all[inner_idx], inner.argmax(1)),
        )
    loader.shutdown()
    train_seconds = time.time() - started

    out = {
        "test_idx": test_idx,
        "test": predict(model, x, test_idx, t.input_size, mean, std, t.eval_batch),
        "inner_idx": inner_idx,
        "inner": inner,
    }
    for name in cfg.data.external:
        xe = np.load(store.CACHE / f"{name}.npy", mmap_mode="r")
        out[name] = predict(model, xe, np.arange(len(xe)), t.input_size, mean, std, t.eval_batch)
    assert all(np.isfinite(v).all() for v in out.values()), "non-finite logits"
    store.save_npz(folder / "logits.npz", **out)
    store.save_torch(folder / "model.pt", {k: v.cpu() for k, v in model.state_dict().items()})
    extra = cost(model, 224)
    store.mark_done(
        folder,
        key,
        started,
        arch=arch,
        seed=seed,
        split=split,
        fold=fold,
        smoke=cfg.is_smoke,
        train_seconds=train_seconds,
        steps=step,
        train_images=len(train_idx),
        **extra,
    )
    print(
        f"ft:{arch}:s{seed}:{split} fold{fold} test={out['test'].shape} range=[{out['test'].min():.2f},{out['test'].max():.2f}] {extra}",
        flush=True,
    )


def run(cfg, folds: list[int]) -> None:
    meta = pool.folds_table()
    y_all = meta.y.to_numpy().astype(np.int64)
    base = {k: v for k, v in cfg.raw["train"].items() if k not in ("runs", "split_folds")}
    smoke = [cfg.is_smoke, cfg.smoke.train_images, cfg.smoke.max_steps] if cfg.is_smoke else [False]
    for spec in cfg.train.runs:
        arch, seed, split = spec.split(":")
        member = pool.Member("ft", arch, int(seed), split)
        for fold in pool.folds_for(cfg, [member.id], folds):
            folder = cfg.out / member.folder / f"fold{fold}"
            key = config.key(base, arch, int(seed), split, fold, smoke)
            if store.is_done(folder, key, cfg.force):
                continue
            queue.guard(cfg)
            train_unit(cfg, arch, int(seed), split, fold, folder, key, meta, y_all)
            gc.collect()
            torch.cuda.empty_cache()
