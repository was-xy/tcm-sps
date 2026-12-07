"""Pre-network monthly composites at the input (mean and population std per calendar month).

Every sensor's series is summarised per calendar month BEFORE any network: for every pixel, channel and month, the mean
and the (population) standard deviation of that month's valid acquisitions, the two statistics of standard compositing.
Several sensors are concatenated month by month, with one 0/1 channel per sensor that says whether the sensor has an
acquisition in that month (otherwise a month without one would read as zeros = the mean of the normalised data).  A
month with no acquisition of any sensor is a padded date of U-TAE: its composite is all zeros (so the shared conv blocks
of U-TAE skip it) and it is masked in the temporal attention.  Then the network of the raw U-TAE with the per-pixel stem
of TCM: PixelStem as in_conv, U-TAE on the monthly composites, with mid-month dates.

Months: the calendar months of the season span, September of the year before the season year to November of the season
year (PASTIS-R: September 2018 - November 2019, 15 months); acquisitions outside are clamped into the first / last month.
Days of a non-leap year (2018 and 2019 are not leap years).  The coordinates are those of models/time_encoding
(times = [year - reference year, day of year], season = season year - reference year).

Speed: the composites are one batched matrix product (cuBLAS) of the (B, M, T) month weights with [x, x^2] per stream,
without parameters and without gradient (torch.no_grad), far below the cost of U-TAE (tools/measure_cost.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

#: day of year - 1 of the first day of every month (non-leap year)
MONTH_START = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)
FIRST_MONTH = 9          # September of the year before the season year
N_MONTHS = 15            # September .. November of the season year


def month_index(times: torch.Tensor, season: torch.Tensor, n_months: int = N_MONTHS) -> torch.Tensor:
    """(B, T, 2) times, (B,) season -> (B, T) month 0 .. n_months - 1 (0 = September of the year before)."""
    dy = torch.round(times[..., 0].float() - season.float().reshape(-1, 1)).long()   # year - season year
    doy0 = (times[..., 1].float() - 1.0).clamp(min=0.0).contiguous()
    starts = torch.tensor(MONTH_START[:12], dtype=doy0.dtype, device=doy0.device)
    month = torch.searchsorted(starts, doy0, right=True) - 1                        # 0 .. 11
    return ((dy + 1) * 12 + month - (FIRST_MONTH - 1)).clamp(0, n_months - 1)


def month_positions(n_months: int = N_MONTHS, device=None) -> torch.Tensor:
    """(M,) mid-month days in the 'days' coordinate of models/time_encoding (days since 1 January of the season year,
    round(365.25 dy) + day of year - 1): the dates of the composites for U-TAE."""
    out = []
    for m in range(n_months):
        k = FIRST_MONTH - 1 + m
        month, dy = k % 12, k // 12 - 1
        out.append(round(dy * 365.25) + 0.5 * (MONTH_START[month] + MONTH_START[month + 1]))
    return torch.tensor(out, dtype=torch.float32, device=device)


def monthly_composite(x: torch.Tensor, times: torch.Tensor, season: torch.Tensor, valid: torch.Tensor,
                      n_months: int = N_MONTHS):
    """x (B, T, C, *S) normalised series, valid (B, T) -> mean (B, M, C, *S), std (B, M, C, *S), has (B, M) bool.
    One cuBLAS call: (B, M, T) weights @ (B, T, 2 C N) [x, x^2]."""
    b, t, c = x.shape[:3]
    spatial = tuple(x.shape[3:])
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with torch.no_grad():
        onehot = F.one_hot(month_index(times, season, n_months), n_months).to(dtype)        # (B, T, M)
        onehot = onehot * valid.to(dtype)[..., None]
        count = onehot.sum(dim=1)                                                          # (B, M)
        weights = (onehot / count.clamp(min=1.0)[:, None, :]).transpose(1, 2).contiguous()  # (B, M, T)
        flat = x.to(dtype).reshape(b, t, -1)
        moments = torch.bmm(weights, torch.cat([flat, flat * flat], dim=-1))               # (B, M, 2 C N)
        mean, square = moments.split(flat.shape[-1], dim=-1)
        std = torch.sqrt((square - mean * mean).clamp(min=0.0))
        has = count > 0
        mean = mean.reshape(b, n_months, c, *spatial)
        std = std.reshape(b, n_months, c, *spatial)
    return mean, std, has


class MonthlyComposite(nn.Module):
    """The composites of every stream, concatenated month by month: (B, M, sum 2 C_s (+ one 0/1 channel per stream
    with several streams), *S) and the months with an acquisition of some stream (B, M).  No parameters."""

    def __init__(self, streams, n_months: int = N_MONTHS):
        super().__init__()
        self.streams, self.n_months = tuple(streams), int(n_months)
        self.indicator = len(self.streams) > 1

    def channels(self, stream_channels) -> int:
        return sum(2 * stream_channels[s] for s in self.streams) + (len(self.streams) if self.indicator else 0)

    def forward(self, per_stream):
        parts, has_any = [], None
        for name in self.streams:
            s = per_stream[name]
            mean, std, has = monthly_composite(s["x"], s["times"], s["season"], s["valid"].bool(), self.n_months)
            block = [mean, std]
            if self.indicator:
                block.append(has.to(mean.dtype)[:, :, None, None, None].expand(-1, -1, 1, *mean.shape[3:]))
            parts.append(torch.cat(block, dim=2) * has.to(mean.dtype)[:, :, None, None, None])
            has_any = has if has_any is None else (has_any | has)
        return torch.cat(parts, dim=2), has_any


class CompositeUTAE(nn.Module):
    """Input-side monthly composites (MonthlyComposite) -> the per-pixel stem of the TCM -> U-TAE (models/segmentor.raw_utae
    with raw_stem "pixel"), one network for one or several streams (single-stream inputs {x, ...}, multi-stream
    {stream: {x, ...}})."""

    def __init__(self, cfg, info, criterion):
        super().__init__()
        from models.segmentor import raw_utae
        self.cfg = cfg
        self.composite = MonthlyComposite(cfg.streams)
        self.utae = raw_utae(cfg, self.composite.channels(info["streams"]), (32, info["num_classes"]))
        self.register_buffer("positions", month_positions(self.composite.n_months), persistent=False)
        self.criterion = criterion

    def forward(self, inputs):
        per_stream = {self.cfg.streams[0]: inputs} if "x" in inputs else inputs
        x, has = self.composite(per_stream)
        positions = self.positions[None].expand(x.shape[0], -1)
        return {"logits": self.utae(x, positions, pad_mask=~has)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)
