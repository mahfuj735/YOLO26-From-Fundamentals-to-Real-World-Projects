"""MuSGD Hybrid Optimizer (Muon + Momentum SGD), Cosine LR Scheduler & Model EMA.

Implements YOLO26's MuSGD recipe:
- 2D linear weight matrices and reshaped 4D convolution kernels receive
  Muon-style Newton-Schulz orthogonalized momentum updates with decoupled
  weight decay.
- 1D parameters (BatchNorm weights/biases and convolution biases) receive
  standard Nesterov Momentum SGD updates without weight decay.
"""

from __future__ import annotations

import copy
import math
from typing import Iterable

import torch
import torch.nn as nn
from torch.optim import Optimizer


def newton_schulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonalization of a 2D gradient matrix via Newton-Schulz iterations."""
    assert g.ndim == 2, f"newton_schulz5 expects a 2D tensor, got {g.ndim}D"
    a, b, c = 3.4445, -4.7750, 2.0315

    orig_dtype = g.dtype
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    # Normalize spectral norm upper bound
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(orig_dtype)


class MuSGD(Optimizer):
    """Hybrid Muon + Momentum SGD optimizer designed for YOLO26 training."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.01,
        momentum: float = 0.937,
        weight_decay: float = 5e-4,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_lr_scale: float = 0.1,
        use_muon: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            muon_lr_scale=muon_lr_scale,
            use_muon=use_muon,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            muon_lr_scale = group["muon_lr_scale"]
            use_muon = group["use_muon"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(grad)

                update = grad.add(buf, alpha=beta) if nesterov else buf

                # Apply Muon-style orthogonalized update to 2D linear / 4D conv kernels
                if use_muon and p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) > 1:
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    mat = update.reshape(p.shape[0], -1)
                    ortho = newton_schulz5(mat, steps=ns_steps)
                    # RMS aspect-ratio scaling keeps update magnitude invariant across layer sizes
                    rms_scale = math.sqrt(max(1.0, mat.shape[0] / float(mat.shape[1])))
                    p.add_(ortho.reshape_as(p), alpha=-lr * muon_lr_scale * rms_scale)
                else:
                    # Standard Momentum SGD for 1D biases / BatchNorm parameters (no decay)
                    p.add_(update, alpha=-lr)

        return loss


def build_cosine_scheduler(
    optimizer: Optimizer,
    total_epochs: int,
    warmup_epochs: float = 3.0,
    lrf: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to `lr0 * lrf`."""

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return max(0.1, float(epoch + 1) / float(warmup_epochs))
        denom = max(1.0, float(total_epochs - warmup_epochs))
        progress = min(max((epoch - warmup_epochs) / denom, 0.0), 1.0)
        return lrf + 0.5 * (1.0 - lrf) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother evaluation accuracy."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0
        self.decay = lambda x: decay * (1.0 - math.exp(-x / tau))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])
