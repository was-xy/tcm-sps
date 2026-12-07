"""Collate that right-pads the temporal axis (from the PASTIS-R pipeline).

Boolean masks are padded with False, so `valid` marks the padded steps.
"""

import collections.abc

import torch
from torch.nn import functional as F


def pad_tensor(x: torch.Tensor, length: int, pad_value: float = 0.0) -> torch.Tensor:
    padding = [0 for _ in range(2 * (x.dim() - 1))] + [0, length - x.shape[0]]
    if x.dtype == torch.bool:
        return F.pad(x.to(torch.uint8), pad=padding, value=0).bool()
    return F.pad(x, pad=padding, value=pad_value)


def pad_collate(batch, pad_value: float = 0.0):
    element = batch[0]
    if isinstance(element, torch.Tensor):
        lengths = [item.shape[0] if item.dim() > 0 else 0 for item in batch]
        if element.dim() > 0 and len(set(lengths)) > 1:
            batch = [pad_tensor(item, max(lengths), pad_value) for item in batch]
        return torch.stack(batch, dim=0)
    if isinstance(element, collections.abc.Mapping):
        return {key: pad_collate([sample[key] for sample in batch], pad_value) for key in element}
    if isinstance(element, collections.abc.Sequence):
        return [pad_collate(samples, pad_value) for samples in zip(*batch)]
    if isinstance(element, (int, float)):
        return torch.tensor(batch)
    raise TypeError(f"unsupported batch element: {type(element)}")
