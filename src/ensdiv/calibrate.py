import numpy as np
import torch
import torch.nn.functional as F

MODES = ("T", "b", "Tb")


def lbfgs(params: list[torch.Tensor], loss_fn, steps: int = 300) -> None:
    opt = torch.optim.LBFGS(params, lr=1, max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    opt.step(closure)


def class_weights(y: torch.Tensor, k: int) -> torch.Tensor:
    """1 / class count, zero for absent classes; weighted cross entropy then averages over present classes."""
    counts = torch.bincount(y, minlength=k).to(torch.float64)
    return torch.where(counts > 0, 1 / counts.clamp(min=1), torch.zeros_like(counts))


def balanced_cross_entropy(score: torch.Tensor, y: torch.Tensor, balanced: bool = True) -> torch.Tensor:
    weight = class_weights(y, score.shape[-1]) if balanced else None
    return F.cross_entropy(score, y, weight=weight)


def fit(z_inner: np.ndarray, y: np.ndarray, mode: str = "Tb", balanced: bool = True, l2: float = 1e-3) -> dict:
    """fit z -> T*z + b on (balanced) cross entropy; mode T fits the temperature only, b the bias only; l2 penalises b."""
    if mode not in MODES:
        raise ValueError(mode)
    z = torch.as_tensor(np.asarray(z_inner), dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad="T" in mode)
    b = torch.zeros(z.shape[-1], dtype=torch.float64, requires_grad="b" in mode)
    params = [p for p in (log_t, b) if p.requires_grad]

    def loss():
        return balanced_cross_entropy(z * log_t.exp() + b, yt, balanced) + l2 * b.pow(2).sum()

    lbfgs(params, loss)
    return {"T": float(log_t.detach().exp()), "b": b.detach().numpy().copy()}


def apply(z: np.ndarray, params: dict) -> np.ndarray:
    return params["T"] * z + params["b"]


def fit_members(z_inner: np.ndarray, y: np.ndarray, mode: str = "Tb", balanced: bool = True, l2: float = 1e-3) -> list[dict]:
    return [fit(z_inner[:, m], y, mode, balanced, l2) for m in range(z_inner.shape[1])]


def apply_members(z: np.ndarray, params: list[dict]) -> np.ndarray:
    return np.stack([apply(z[:, m], p) for m, p in enumerate(params)], 1)
