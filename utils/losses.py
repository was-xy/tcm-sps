"""Losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss as in lightweight-temporal-attention-pytorch.

    The modulating factor (1 - p_t)^gamma is computed from detached
    probabilities, as in the original implementation (Variable(logpt.data)).
    """

    def __init__(self, gamma: float = 1.0, ignore_index: int = -100):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.dim() > 2:  # (B, C, H, W) -> (B*H*W, C)
            logits = logits.permute(0, *range(2, logits.dim()), 1).reshape(-1, logits.shape[1])
        target = target.reshape(-1)
        keep = target != self.ignore_index
        logits, target = logits[keep], target[keep]
        if target.numel() == 0:
            return logits.sum() * 0.0
        logpt = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        pt = logpt.detach().exp()
        return (-((1 - pt) ** self.gamma) * logpt).mean()


def build_criterion(name: str, gamma: float = 1.0, ignore_index: int = -100) -> nn.Module:
    if name == "focal":
        return FocalLoss(gamma=gamma, ignore_index=ignore_index)
    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    raise ValueError(f"unknown loss {name}")
