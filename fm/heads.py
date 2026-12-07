"""Temporal readout heads over cached frozen OlmoEarth-v1.2 patch tokens.

Each head maps a token sequence `feats` (B, T, N, D) with `valid` (B, T) and
`times` (B, T, 2) = (year - 2019, day_of_year) to dense logits (B, 19, H, W):
    F0_mean        Official mean pooling over valid monthly steps
    F1_ltae        L-TAE attentive mean (16 heads, d_k=4, d_model=256)
    F2_nocal       Content-query mean + std without calendar priors (K=4)
    F3_tcm_ms      TCM calendar-windowed mean + std (K=4)
    F4_tcm_ms_sps  TCM mean + std + Soft-Parcel Statistics (K=4)
    F5_tf          Two-layer pre-norm temporal Transformer + mean pooling
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fm.kernels import softmax_moments

YEAR_DAYS = 365.25
TWO_PI = 2.0 * math.pi
SLOW_PERIODS = (4.0, 8.0)
PE_DIM = 32
TCM_EPS = 1e-6
STD_EPS = 1e-8

HEADS = ("F0_mean", "F1_ltae", "F2_nocal", "F3_tcm_ms", "F4_tcm_ms_sps", "F5_tf")
HEAD_LABELS = {
    "F0_mean": "Official temporal mean",
    "F1_ltae": "L-TAE attentive mean (16 heads)",
    "F2_nocal": "Content-query mean + std (no calendar prior)",
    "F3_tcm_ms": "TCM (w/o SPS)",
    "F4_tcm_ms_sps": "TCM + SPS",
    "F5_tf": "2-layer temporal Transformer",
}


# ---------------------------------------------------------------------------
# dates aligned with models/time_encoding (season = 0, reference year 2019)
# ---------------------------------------------------------------------------

def date_coordinates(times: torch.Tensor):
    year = times[..., 0].float()
    frac = (times[..., 1].float() - 1.0) / YEAR_DAYS
    return TWO_PI * frac, year + frac


def calendar_sinusoid(phase: torch.Tensor, years: torch.Tensor, dim: int = PE_DIM) -> torch.Tensor:
    n_harmonics = dim // 2 - len(SLOW_PERIODS)
    harmonics = torch.arange(1, n_harmonics + 1, device=phase.device, dtype=torch.float32)
    periods = torch.tensor(SLOW_PERIODS, device=phase.device, dtype=torch.float32)
    angles = torch.cat([phase[..., None] * harmonics, TWO_PI * years[..., None] / periods], dim=-1)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def trunc_normal(tensor, std=0.02):
    return nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)


# ---------------------------------------------------------------------------
# temporal aggregators: (u (B, T, N, d), valid, times) -> summaries (B, N, S, w)
# ---------------------------------------------------------------------------

class MeanPool(nn.Module):
    slots, width_factor = 1, 1

    def __init__(self, dim):
        super().__init__()

    def forward(self, u, valid, times):
        m = valid.to(u.dtype)[:, :, None, None]
        mean = (u * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return mean[:, :, None, :]


class AttentionStats(nn.Module):
    """Softmax-weighted mean and optional std over K queries/heads.
    calendar=True uses circular calendar window priors and date-aware logits;
    calendar=False retains date-encoded values with content-only queries."""

    def __init__(self, dim, n_heads=4, n_slots=4, spread=True, calendar=True):
        super().__init__()
        assert dim % n_heads == 0
        self.dim, self.n_heads, self.n_slots = dim, n_heads, n_slots
        self.head_dim = dim // n_heads
        self.spread, self.calendar = spread, calendar
        self.slots, self.width_factor = n_slots, (2 if spread else 1)
        self.norm = nn.LayerNorm(dim)
        self.query_embed = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        spacing = YEAR_DAYS / n_slots
        self.spacing = spacing
        self.pos_query = nn.Parameter(trunc_normal(torch.empty(n_slots, dim)))
        self.pos_q_norm = nn.LayerNorm(dim)
        self.pos_k = nn.Sequential(nn.LayerNorm(PE_DIM), nn.Linear(PE_DIM, dim))
        self.value_pos = nn.Sequential(nn.LayerNorm(PE_DIM), nn.Linear(PE_DIM, dim))
        if calendar:
            self.register_buffer("base_days", (torch.arange(n_slots).float() + 0.5) * spacing)
            self.anchor_shift = nn.Parameter(torch.zeros(n_slots))
            self.log_sigma = nn.Parameter(torch.full((n_slots,), math.log(0.5 * spacing)))
            self.log_prior_scale = nn.Parameter(torch.zeros(n_slots))
        else:                       # nocal: the date term of the logits is unused, keep the RNG order of the TCM
            del self.pos_query, self.pos_q_norm, self.pos_k

    @property
    def scale(self):
        return (2 * self.head_dim) ** -0.5 if self.calendar else self.head_dim ** -0.5

    def anchor_days(self):
        return self.base_days + 0.5 * self.spacing * torch.tanh(self.anchor_shift)

    def window_prior(self, phase):
        anchor_phase = TWO_PI * self.anchor_days() / YEAR_DAYS
        diff = phase[:, :, None] - anchor_phase[None, None, :]
        diff = torch.atan2(torch.sin(diff), torch.cos(diff)) * (YEAR_DAYS / TWO_PI)
        log_bump = (-0.5 * (diff / self.log_sigma.exp()) ** 2).clamp(min=math.log(TCM_EPS))
        return log_bump * self.log_prior_scale.exp()

    def scores(self, u, valid, times):
        b, t, n, d = u.shape
        h, k, dh = self.n_heads, self.n_slots, self.head_dim
        queries = self.to_q(self.query_embed).view(k, h, dh)
        key_weight = self.to_k.weight.view(h, dh, d)
        fold = torch.einsum("khe,hec->hkc", queries, key_weight).reshape(h * k, d) * self.scale
        logit = F.linear(self.norm(u), fold)
        phase, years = date_coordinates(times)
        enc = calendar_sinusoid(phase, years).to(u.dtype)                      # (B, T, PE_DIM)
        bias = None
        if self.calendar:
            pos_k = self.pos_k(enc).view(b, t, h, dh)
            pos_q = self.pos_q_norm(self.pos_query).view(k, h, dh)
            bias = torch.einsum("bthd,khd->bthk", pos_k, pos_q) * self.scale
            bias = bias + self.window_prior(phase).to(u.dtype)[:, :, None, :]
            bias = bias.reshape(b, t, h * k)
        vpos = self.value_pos(enc) * valid.to(u.dtype)[..., None]
        return logit, bias, vpos

    def forward(self, u, valid, times, fused=None):
        logit, bias, vpos = self.scores(u, valid, times)
        mean, square, _, _ = softmax_moments(u, logit, bias, vpos, valid, self.n_heads, self.n_slots,
                                             need_square=self.spread, need_lag=False, fused=fused)
        if not self.spread:
            return mean
        deviation = torch.sqrt((square - mean * mean).clamp(min=0.0) + STD_EPS)
        return torch.cat([mean, deviation], dim=-1)


class LTAEReadout(nn.Module):
    """L-TAE attentive pooling (16 heads, d_k=4, d_model=256, period=1000) on the token grid:
    (B, T, N, d) -> (B, N, 1, d), using days from Jan 1 of the season year."""
    slots, width_factor = 1, 1

    def __init__(self, dim, grid):
        super().__init__()
        from models.ltae import LTAE2d
        self.grid = tuple(grid)
        self.ltae = LTAE2d(in_channels=dim, n_head=16, d_k=4, mlp=[256, dim], d_model=256, T=1000)

    def forward(self, u, valid, times):
        from models.time_encoding import temporal_coordinates
        b, t, n, d = u.shape
        hp, wp = self.grid
        x = u.permute(0, 1, 3, 2).reshape(b, t, d, hp, wp)
        days = temporal_coordinates(times, torch.zeros(b, device=u.device))["days"]
        out = self.ltae(x, batch_positions=days, pad_mask=~valid.bool())       # (B, d, Hp, Wp)
        return out.reshape(b, d, n).transpose(1, 2)[:, :, None, :]


class TemporalTransformer(nn.Module):
    """Date-encoded two-layer pre-norm temporal Transformer with masked mean pooling."""
    slots, width_factor = 1, 1

    def __init__(self, dim, layers=2, heads=4):
        super().__init__()
        self.date = nn.Sequential(nn.LayerNorm(PE_DIM), nn.Linear(PE_DIM, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, u, valid, times):
        b, t, n, d = u.shape
        phase, years = date_coordinates(times)
        x = u + self.date(calendar_sinusoid(phase, years).to(u.dtype))[:, :, None, :]
        seq = x.permute(0, 2, 1, 3).reshape(b * n, t, d)
        pad = (~valid.bool())[:, None, :].expand(b, n, t).reshape(b * n, t)
        y = self.norm(self.encoder(seq, src_key_padding_mask=pad))
        m = (~pad).to(y.dtype)[..., None]
        mean = (y * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return mean.view(b, n, 1, d)


def build_temporal(name: str, dim: int, grid):
    if name == "F0_mean":
        return MeanPool(dim)
    if name == "F1_ltae":
        return LTAEReadout(dim, grid)
    if name == "F2_nocal":
        return AttentionStats(dim, n_heads=4, n_slots=4, spread=True, calendar=False)
    if name in ("F3_tcm_ms", "F4_tcm_ms_sps"):
        return AttentionStats(dim, n_heads=4, n_slots=4, spread=True, calendar=True)
    if name == "F5_tf":
        return TemporalTransformer(dim)
    raise ValueError(f"unknown read-out {name!r}")


class Readout(nn.Module):
    def __init__(self, name: str, in_dim: int, n_classes: int, patch: int, grid, dim: int = 128):
        super().__init__()
        self.name, self.patch, self.n_classes, self.grid = name, patch, n_classes, tuple(grid)
        self.stem = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.temporal = build_temporal(name, dim, grid)
        slots, width = self.temporal.slots, dim * self.temporal.width_factor
        self.to_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim), nn.GELU(),
                                    nn.Linear(dim, dim, bias=False))
        self.fuse = nn.Sequential(nn.LayerNorm(slots * dim), nn.Linear(slots * dim, dim))
        self.decoder = nn.Linear(dim, n_classes * patch * patch)
        self.sps = None
        if name == "F4_tcm_ms_sps":              # built last to preserve identical parameter initialization order for preceding modules
            from models.sps import SoftParcelStatistics
            self.sps = SoftParcelStatistics(dim, heads=4, qk_dim=8, radius=3, dilation=2)

    def forward(self, feats, valid, times, grid=None, fused=None):
        u = self.stem(feats)
        if isinstance(self.temporal, AttentionStats):
            s = self.temporal(u, valid, times, fused=fused)
        else:
            s = self.temporal(u, valid, times)
        b, n, k, _ = s.shape
        z = self.to_out(s)                                                     # (B, N, K, d)
        hp, wp = self.grid
        if self.sps is not None:
            from models.sps import map_statistics
            maps = z.permute(0, 2, 3, 1).reshape(b, k, -1, hp, wp)             # (B, K, d, Hp, Wp)
            z = map_statistics(self.sps, maps).reshape(b, k, -1, n).permute(0, 3, 1, 2)
        z = self.fuse(z.reshape(b, n, -1))
        p = self.patch
        y = self.decoder(z).view(b, hp, wp, self.n_classes, p, p)
        return y.permute(0, 3, 1, 4, 2, 5).reshape(b, self.n_classes, hp * p, wp * p)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
