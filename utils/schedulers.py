"""Learning-rate schedules, stepped once per iteration."""

import math
from typing import Sequence

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    kind: str,
    total_iters: int,
    warmup_iters: int = 0,
    warmup_factor: float = 1e-3,
    step_fractions: Sequence[float] = (0.7, 0.9),
    milestone_iters: Sequence[int] = (),
    gamma: float = 0.1,
    power: float = 0.9,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warm-up followed by one of

    none       constant
    cosine     cosine annealing to zero
    step       x gamma at the given fractions of the iterations (Exchanger)
    multistep  x gamma at the given iterations (epoch milestones of train.py)
    poly       (1 - t / T) ** power
    cosine_warmup  TSViT schedule (timm CosineLRScheduler, warmup_prefix=False): linear warmup from
                   1e-8 / lr to 1 over warmup_iters steps, then cosine decay to min_ratio = 5e-6 / 1e-3.
    """
    total_iters = max(int(total_iters), 1)
    if kind == "cosine_warmup":
        start, min_ratio = 1e-8 / 1e-3, 5e-6 / 1e-3

        def cosine_warmup(it: int) -> float:
            if warmup_iters > 0 and it < warmup_iters:
                return start + (1.0 - start) * it / warmup_iters
            progress = min(it, total_iters) / total_iters
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_warmup)

    def factor(it: int) -> float:
        warm = 1.0
        if warmup_iters > 0 and it < warmup_iters:
            alpha = it / warmup_iters
            warm = warmup_factor * (1 - alpha) + alpha
        progress = min(it, total_iters) / total_iters
        if kind == "none":
            base = 1.0
        elif kind == "cosine":
            base = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif kind == "step":
            base = gamma ** sum(it >= f * total_iters for f in step_fractions)
        elif kind == "multistep":
            base = gamma ** sum(it >= m for m in milestone_iters)
        elif kind == "poly":
            base = (1.0 - progress) ** power
        else:
            raise ValueError(f"unknown scheduler {kind}")
        return warm * base

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
