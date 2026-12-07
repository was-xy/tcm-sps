"""Sinusoidal observation date coordinates and positional encodings.

Coordinates (data/calendar.py) derived from times = [year - ref_year, doy] and season offset:

    phase        2 pi (doy - 1) / 365.25           annual cycle phase
    years        dy + (doy - 1) / 365.25           season-year coordinate
    days         365.25 * years (integer days)     L-TAE / U-TAE date axis (period 1000)
    season_days  days from Jan 1 of season year    used by TCM seasonal calendar windows

TimeEncoder("sin", axis): axis="date" uses annual harmonics plus 4-yr and 8-yr slow periods;
axis="days" uses standard sinusoidal encoding with period 1000.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

YEAR_DAYS = 365.25
TWO_PI = 2.0 * math.pi
SLOW_PERIODS = (4.0, 8.0)          # years


def temporal_coordinates(times: torch.Tensor, season: torch.Tensor,
                         gdd: Optional[torch.Tensor] = None,
                         date_year: str = "season") -> Dict[str, torch.Tensor]:
    """(B, T, 2) times and (B,) season offsets -> dict of (B, T) coordinates."""
    year_ref = times[..., 0].float()
    doy0 = times[..., 1].float() - 1.0
    frac = doy0 / YEAR_DAYS
    dy = year_ref - season.float().reshape(-1, 1)
    years = (dy if date_year == "season" else year_ref) + frac
    # Day counts are whole days, as in the original encodings: 1 January of a
    # year k years away is round(365.25 k) days away (exact up to one leap
    # day).  Fractional quarter days would turn the period-1-day channels of a
    # sinusoid (Exchanger) into a flag of the year.
    year_days = torch.round((dy if date_year == "season" else year_ref) * YEAR_DAYS)
    return {
        "phase": TWO_PI * frac,
        "years": years,
        "days": year_days + doy0,
        "season_days": torch.round(dy * YEAR_DAYS) + doy0,
        "dy": dy,
        "gdd": gdd.float() if gdd is not None else torch.zeros_like(frac),
    }


def sinusoid(positions: torch.Tensor, dim: int, period: float = 10000.0,
             scale: float = 1.0) -> torch.Tensor:
    """Vaswani encoding of scalar positions (B, T) -> (B, T, dim); sin on even,
    cos on odd channels, denominators period ** (2 * (i // 2) / dim)."""
    index = torch.arange(dim, device=positions.device)
    denominator = torch.pow(period, 2 * (index // 2).float() / dim)
    angles = scale * positions[..., None].float() / denominator
    return torch.where(index % 2 == 0, torch.sin(angles), torch.cos(angles))


def calendar_sinusoid(phase: torch.Tensor, years: torch.Tensor, dim: int,
                      slow_periods=SLOW_PERIODS) -> torch.Tensor:
    """Annual harmonics of the phase plus slow sinusoids of the years."""
    n_slow = len(slow_periods)
    n_harmonics = dim // 2 - n_slow
    assert dim % 2 == 0 and n_harmonics >= 1, "calendar encoding needs dim >= 2 * (slow + 1)"
    harmonics = torch.arange(1, n_harmonics + 1, device=phase.device, dtype=torch.float32)
    periods = torch.tensor(slow_periods, device=phase.device, dtype=torch.float32)
    angles = torch.cat(
        [phase[..., None] * harmonics, TWO_PI * years[..., None] / periods], dim=-1
    )
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class TimeEncoder(nn.Module):
    """Parameter-free sinusoidal encoding: coordinates -> (B, T, dim)."""

    def __init__(self, kind: str, axis: str, dim: int, days_period: float = 1000.0, days_scale: float = 1.0):
        super().__init__()
        assert kind == "sin", kind
        assert axis in ("date", "days"), axis
        self.kind, self.axis, self.dim = kind, axis, dim
        self.days_period, self.days_scale = days_period, days_scale

    def base(self, coords: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.axis == "date":
            return calendar_sinusoid(coords["phase"], coords["years"], self.dim)
        return sinusoid(coords["days"], self.dim, period=self.days_period, scale=self.days_scale)

    def forward(self, coords: Dict[str, torch.Tensor], valid: torch.Tensor) -> torch.Tensor:
        return self.base(coords)
