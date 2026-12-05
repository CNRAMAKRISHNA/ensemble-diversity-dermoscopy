import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F

from ensdiv import config, pool, queue, store

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID_KEYS = ("encoders", "kinds", "taus", "seeds", "splits", "split_encoders")


def grid(cfg) -> list[pool.Member]:
    """grouped split gets the full encoder x kind x tau x seed grid; other splits only the mlp tau 1 seed 0 head of split_encoders."""
    h = cfg.heads
    encoders = h.encoders
    seeds = [0] if cfg.is_smoke else h.seeds
    members = [pool.Member("head", e, s, "grouped", head=k, tau=t) for e, k, t, s in itertools.product(encoders, h.kinds, h.taus, seeds)]
    for split in h.splits:
        if split != "grouped":
            members += [pool.Member("head", e, 0, split, head="mlp", tau=1.0) for e in h.split_encoders if e in encoders]
    return sorted(members, key=lambda m: h.encoders.index(m.model))


def train_head(x, y, log_prior, kind, seed, h, epochs):
    """frozen-feature head trained on logits + log_prior; x is (n, d) standardised, on the device the head trains on."""
    torch.manual_seed(seed)
    d, device = x.shape[1], x.device
    if kind == "linear":
        net = torch.nn.Linear(d, 8)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(d, h.hidden), torch.nn.GELU(), torch.nn.Dropout(h.dropout), torch.nn.Linear(h.hidden, 8))
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=h.lr, weight_decay=h.weight_decay)
    n = len(x)
    steps = epochs * max(1, n // h.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, h.lr, total_steps=steps)
    gen = torch.Generator(device=device).manual_seed(seed)
    net.train()
    for _ in range(steps):
        i = torch.randint(0, n, (h.batch,), device=device, generator=gen)
        xb = x[i]
        xb = xb + h.noise * torch.randn(xb.shape, device=device, generator=gen)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = net(xb)
        loss = F.cross_entropy(out.float() + log_prior, y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def load_features(encoder: str, tables: list[str]) -> dict[str, torch.Tensor]:
    return {t: torch.from_numpy(np.load(store.CACHE / "features" / f"{encoder}__{t}.npy").astype(np.float32)).to(DEVICE) for t in tables}


def fit_fold(cfg, member, feats, y_all, meta, fold):
    h = cfg.heads
    train, inner, test = pool.indices(meta, member.split, fold)
    x = feats["isic2019"]
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
    counts = torch.bincount(y_all[train], minlength=8).float()
    log_prior = (counts / counts.sum()).log()
    epochs = cfg.smoke.head_epochs if cfg.is_smoke else h.epochs
    net = train_head(
        (x[train] - mu) / sd, y_all[train], member.tau * log_prior, member.head, config.seed_for("head", member.id, fold), h, epochs
    )

    @torch.no_grad()
    def predict(z):
        return net((z - mu) / sd).float().cpu().numpy()

    out = {"test_idx": test, "test": predict(x[test]), "inner_idx": inner, "inner": predict(x[inner])}
    for name in cfg.data.external:
        out[name] = predict(feats[name])
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def run(cfg, folds: list[int]) -> None:
    meta = pool.folds_table()
    y_all = torch.as_tensor(meta.y.to_numpy().astype(np.int64), device=DEVICE)
    tables = ["isic2019", *cfg.data.external]
    base = {k: v for k, v in cfg.raw["heads"].items() if k not in GRID_KEYS}
    members = grid(cfg)
    feats, loaded = None, None
    for member in members:
        pending = []
        for fold in folds:
            folder = cfg.out / member.folder / f"fold{fold}"
            k = config.key(
                base,
                member.model,
                member.head,
                member.tau,
                member.seed,
                member.split,
                fold,
                cfg.is_smoke,
                cfg.smoke.head_epochs if cfg.is_smoke else None,
            )
            if not store.is_done(folder, k, cfg.force):
                pending.append((fold, folder, k))
        if not pending:
            continue
        if loaded != member.model:
            feats, loaded = None, None
            queue.guard(cfg)
            feats, loaded = load_features(member.model, tables), member.model
        for fold, folder, k in pending:
            queue.guard(cfg)
            started = time.time()
            out = fit_fold(cfg, member, feats, y_all, meta, fold)
            store.save_npz(folder / "logits.npz", **out)
            store.mark_done(
                folder,
                k,
                started,
                encoder=member.model,
                kind=member.head,
                tau=member.tau,
                seed=member.seed,
                split=member.split,
                fold=fold,
                smoke=cfg.is_smoke,
            )
            lo, hi = out["test"].min(), out["test"].max()
            print(f"{member.id} fold{fold} test={out['test'].shape} range=[{lo:.2f},{hi:.2f}] {time.time() - started:.1f}s", flush=True)
        torch.cuda.empty_cache()
