"""In-network fixed-window temporal compression (mean + std, no attention).

Supports `mode="calendar"` (K equal-width windows over the 426-day observation span;
106.5 days each for K = 4) and `mode="monthly"` (14 equal-width windows of ~30.43 days
over the 426-day span). Out-of-range dates are clamped to the first or last window;
empty windows output zero mean and floor std 1e-4.
"""

import math
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import models.tcm as tcm_module
from models.time_encoding import temporal_coordinates

#: PASTIS-R 426-day span (season-year days, Jan 1 = 0): 2018-09-01 to 2019-10-31 (14 equal-width windows)
PASTIS_SPAN = (-122.0, 304.0)


class FixedWindows(nn.Module):
    def __init__(self, in_channels: int, dim: int = 64, mode: str = "calendar", n_windows: int = 4,
                 span: Sequence[float] = PASTIS_SPAN, eps: float = 1e-6):
        super().__init__()
        assert mode in ("monthly", "calendar"), mode
        self.mode, self.dim, self.span, self.eps = mode, dim, (float(span[0]), float(span[1])), eps
        self.date_year = "season"
        self.n_windows = int(round((self.span[1] - self.span[0]) / 30.44)) if mode == "monthly" else int(n_windows)
        self.stem = nn.Sequential(nn.Linear(in_channels, dim), nn.GroupNorm(4, dim), nn.ReLU(),
                                  nn.Linear(dim, dim), nn.GroupNorm(4, dim), nn.ReLU())
        self.to_out = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(),
                                    nn.Linear(dim, dim, bias=False))
        step = (self.span[1] - self.span[0]) / self.n_windows
        centres = [self.span[0] + (i + 0.5) * step for i in range(self.n_windows)]
        self.register_buffer("centres", torch.tensor(centres), persistent=False)

    @property
    def n_maps(self) -> int:
        return self.n_windows

    def window_index(self, days: torch.Tensor) -> torch.Tensor:
        rel = (days - self.span[0]) / (self.span[1] - self.span[0])
        return (rel * self.n_windows).floor().long().clamp(0, self.n_windows - 1)

    def _stem(self, rows: torch.Tensor) -> torch.Tensor:
        if not tcm_module._use_fused(rows):
            return self.stem(rows)
        h = rows
        layers = list(self.stem)
        for i in range(0, len(layers), 3):
            linear, norm = layers[i], layers[i + 1]
            h = tcm_module._StemNorm.apply(torch.mm(h, linear.weight.t()), linear.bias, norm.weight, norm.bias,
                                           None, None, norm.num_groups, norm.eps, 0.0)
        return h

    @staticmethod
    def _moments(values, weights):
        """values (B, T, N, d), weights (B, T, K) -> sum_t w x, sum_t w x^2 (B, K, N, d)."""
        mean = torch.einsum("btk,btnd->bknd", weights, values)
        square = torch.einsum("btk,btnd->bknd", weights, values * values)
        return mean, square

    def forward(self, x, times, season, gdd, valid):
        b, t, c = x.shape[:3]
        spatial = tuple(x.shape[3:])
        n = int(math.prod(spatial))
        valid = valid.bool()
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        days = temporal_coordinates(times, season, None, self.date_year)["days"].to(x.device).float()
        onehot = torch.nn.functional.one_hot(self.window_index(days), self.n_windows).to(dtype)
        onehot = onehot * valid[..., None].to(dtype)                      # (B, T, K)
        weights = onehot / onehot.sum(dim=1, keepdim=True).clamp(min=1.0)

        rows = x.reshape(b, t, c, n).permute(0, 1, 3, 2).reshape(b * t * n, c)
        values = self._stem(rows.to(dtype)).view(b, t, n, self.dim) * valid[:, :, None, None].to(dtype)
        if torch.is_grad_enabled() and values.requires_grad:
            mean, square = checkpoint(self._moments, values, weights, use_reentrant=False)
        else:
            mean, square = self._moments(values, weights)
        deviation = torch.sqrt((square - mean * mean).clamp(min=0.0) + 1e-8)
        slots = self.to_out(torch.cat([mean, deviation], dim=-1))       # (B, K, N, dim)
        slots = slots.permute(0, 1, 3, 2).reshape(b, self.n_windows, self.dim, *spatial)
        positions = self.centres.to(x.device)[None].expand(b, -1)
        return slots, positions
