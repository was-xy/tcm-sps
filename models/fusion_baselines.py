"""Full-sequence multi-modal fusion baselines (late fusion is in models/segmentor.LateFusionRaw).

All baselines share the same two-layer per-pixel stem and U-TAE backbone:
EarlyFusionUTAE      Linearly interpolates auxiliary streams onto kept S2 dates (with linear
                     extrapolation outside endpoints, matching scipy interp1d extrapolate),
                     concatenates channels, and feeds one U-TAE. SAR streams are not dropped.
DecisionFusionUTAE   One full U-TAE per modality; averages per-stream logits equally.
CrossAttentionUTAE   Per-stream PixelStems followed by S2-centered per-pixel temporal cross-attention
                     (4 heads x 16 dims, sinusoidal PE period 1000 on q/k), 1x1 conv fusion, and U-TAE.
                     Uses PyTorch scaled_dot_product_attention on CUDA unless SITS_XATTN_SDPA=0.
"""

import math
import os
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import PositionalEncoder
from models.segmentor import PixelStem, branch_checkpoint_enabled, raw_utae, run_branch
from models.time_encoding import temporal_coordinates
from models.utae import UTAE


def _days(s):
    return temporal_coordinates(s["times"], s["season"])["days"]


def interpolation_weights(src_days, src_valid, dst_days):
    """Compute (B, T_dst, T_src) linear interpolation/extrapolation weights in float64."""
    b, t_src = src_days.shape
    t_dst = dst_days.shape[1]
    counts = src_valid.sum(dim=1)                                         # (B,)
    s = src_days.double()
    big = torch.finfo(torch.float64).max
    s_sorted = torch.where(src_valid, s, torch.full_like(s, big))         # padded steps at the end
    d = dst_days.double()
    idx = torch.searchsorted(s_sorted.contiguous(), d.contiguous(), right=False)   # first src >= dst
    hi = idx.clamp(min=1)
    hi = torch.minimum(hi, (counts - 1).clamp(min=1)[:, None])
    lo = hi - 1
    s_lo, s_hi = s.gather(1, lo), s.gather(1, hi)
    gap = s_hi - s_lo
    w_hi = torch.where(gap > 0, (d - s_lo) / gap.clamp(min=1e-9), torch.zeros_like(d))   # duplicate dates: the first
    w_lo = 1.0 - w_hi
    single = (counts <= 1)[:, None].expand(-1, t_dst)
    w_lo = torch.where(single, torch.ones_like(w_lo), w_lo)
    w_hi = torch.where(single, torch.zeros_like(w_hi), w_hi)
    lo = torch.where(single, torch.zeros_like(lo), lo)
    hi = torch.where(single, torch.zeros_like(hi), hi)
    weights = torch.zeros(b, t_dst, t_src, dtype=torch.float64, device=src_days.device)
    weights.scatter_add_(2, lo[..., None], w_lo[..., None])
    weights.scatter_add_(2, hi[..., None], w_hi[..., None])
    return weights


def align_to(src, dst):
    """Interpolate src stream onto dst dates -> (B, T_dst, C, H, W); padded dst steps are zero."""
    with torch.no_grad():
        w = interpolation_weights(_days(src), src["valid"].bool(), _days(dst))
        w = w * dst["valid"].bool()[..., None].to(w.dtype)
    x = src["x"]
    b, t, c, h, wd = x.shape
    out = torch.bmm(w.to(x.dtype), x.reshape(b, t, -1))
    return out.view(b, -1, c, h, wd)


class EarlyFusionUTAE(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        channels = sum(info["streams"][s] for s in cfg.streams)
        self.utae = raw_utae(cfg, channels, (32, info["num_classes"]))
        self.criterion = criterion

    def forward(self, inputs):
        ref = inputs[self.cfg.streams[0]]
        valid = ref["valid"].bool()
        parts = [ref["x"] * valid[:, :, None, None, None].to(ref["x"].dtype)]
        parts += [align_to(inputs[name], ref) for name in self.cfg.streams[1:]]
        x = torch.cat(parts, dim=2)
        return {"logits": self.utae(x, _days(ref), pad_mask=~valid)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)


class DecisionFusionUTAE(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        self.branches = nn.ModuleList([raw_utae(cfg, info["streams"][name], (32, info["num_classes"]))
                                       for name in cfg.streams])
        self.criterion = criterion

    def forward(self, inputs):
        logits = []
        for name, branch in zip(self.cfg.streams, self.branches):
            s = inputs[name]
            logits.append(run_branch(branch, s["x"], _days(s), pad_mask=~s["valid"].bool()))
        return {"logits": sum(logits) / len(logits)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)


#: rows (pixel x sample) per scaled_dot_product_attention call (below the CUDA grid limit of 65,535)
SDPA_MAX_BATCH = 32768


def use_sdpa(tensor) -> bool:
    """Use scaled_dot_product_attention on CUDA unless SITS_XATTN_SDPA=0."""
    env = os.environ.get("SITS_XATTN_SDPA")
    if env is not None:
        return env != "0"
    return tensor.is_cuda


PIXEL_CHUNK = 2048            # pixel chunk size when --branch_checkpoint is enabled
FRAME_CHUNK = 32              # frame chunk size when --branch_checkpoint is enabled


class TemporalCrossAttention(nn.Module):
    """Per-pixel temporal cross-attention between two streams (sinusoidal PE on q and k only)."""

    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.scale = math.sqrt(self.head_dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, query, key_value, query_pos, key_pos, key_mask, sdpa: bool):
        """query (B, P, T_q, D), key_value (B, P, T_k, D), *_pos (B, 1, T, D), key_mask (B, T_k) True = valid."""
        b, n_pixels, n_query, dim = query.shape
        n_key = key_value.shape[2]
        heads, hd = self.n_heads, self.head_dim
        q_tokens = self.norm_q(query) + query_pos
        kv_tokens = self.norm_kv(key_value)
        q = self.to_q(q_tokens).view(b, n_pixels, n_query, heads, hd).transpose(2, 3)
        k = self.to_k(kv_tokens + key_pos).view(b, n_pixels, n_key, heads, hd).transpose(2, 3)
        v = self.to_v(kv_tokens).view(b, n_pixels, n_key, heads, hd).transpose(2, 3)
        # a sample without any valid key attends uniformly to all its steps
        mask = key_mask | ~key_mask.any(dim=1, keepdim=True)
        if sdpa:
            m = mask[:, None, None, None, :].expand(b, n_pixels, 1, 1, n_key).reshape(b * n_pixels, 1, 1, n_key)
            q, k, v = (t.reshape(b * n_pixels, heads, -1, hd) for t in (q, k, v))
            # one SDPA call per at most SDPA_MAX_BATCH (pixel, sample) rows: the CUDA grid's y / z dimensions are
            # limited to 65,535 and b x 128 x 128 = 65,536 rows fail with "invalid configuration argument" on
            # chunked to stay under CUDA grid-size limits; rows are independent so output is identical
            step = SDPA_MAX_BATCH
            parts = [F.scaled_dot_product_attention(q[i:i + step], k[i:i + step], v[i:i + step],
                                                    attn_mask=m[i:i + step]) for i in range(0, b * n_pixels, step)]
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            out = out.view(b, n_pixels, heads, n_query, hd)
        else:
            scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale
            scores = scores.masked_fill(~mask[:, None, None, None, :], torch.finfo(scores.dtype).min)
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out = out.transpose(2, 3).reshape(b, n_pixels, n_query, dim)
        return query + self.to_out(out)


class CrossAttentionFusion(nn.Module):
    """S2-centered cross-attention fusion: dict of (B, T_i, C, H, W) -> (B, T_S2, C_out, H, W)."""

    def __init__(self, dim: int, out_channels: int, n_modalities: int, n_heads: int = 4, period: int = 1000):
        super().__init__()
        self.n_modalities = n_modalities
        self.blocks = nn.ModuleList([TemporalCrossAttention(dim, n_heads) for _ in range(n_modalities - 1)])
        self.pos_encoder = PositionalEncoder(dim // n_heads, period=period, repeat=n_heads)
        self.to_out = nn.Sequential(
            nn.GroupNorm(num_groups=1, num_channels=dim * n_modalities),
            nn.Conv2d(dim * n_modalities, out_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
        )

    def forward(self, modalities: List[torch.Tensor], positions: List[torch.Tensor], masks: List[torch.Tensor]):
        b, _, _, h, w = modalities[0].shape
        n_pixels = h * w
        sdpa = use_sdpa(modalities[0])
        tokens = [x.permute(0, 3, 4, 1, 2).reshape(b, n_pixels, x.shape[1], x.shape[2]) for x in modalities]
        enc = [self.pos_encoder(pos.float()).unsqueeze(1).to(tokens[0].dtype) for pos in positions]
        fused = [tokens[0]]
        chunk = PIXEL_CHUNK if (branch_checkpoint_enabled() and self.training and torch.is_grad_enabled()) else 0
        for i, block in enumerate(self.blocks, start=1):
            if not chunk:
                fused.append(block(tokens[0], tokens[i], enc[0], enc[i], masks[i], sdpa))
                continue
            # Recompute per-pixel cross-attention in chunks when --branch_checkpoint is enabled
            # Numerically equivalent chunked attention to bound peak memory on long time series.
            from torch.utils.checkpoint import checkpoint
            parts = [checkpoint(block, tokens[0][:, j:j + chunk], tokens[i][:, j:j + chunk], enc[0], enc[i], masks[i],
                                sdpa, use_reentrant=False) for j in range(0, n_pixels, chunk)]
            fused.append(torch.cat(parts, dim=1))
        out = torch.cat(fused, dim=-1)
        n_steps, cat_dim = out.shape[2], out.shape[3]
        out = out.view(b, h, w, n_steps, cat_dim).permute(0, 3, 4, 1, 2)
        out = out.reshape(b * n_steps, cat_dim, h, w)
        if chunk:      # Recompute frame-wise fusion head in chunks
            from torch.utils.checkpoint import checkpoint
            out = torch.cat([checkpoint(self.to_out, out[j:j + FRAME_CHUNK], use_reentrant=False)
                             for j in range(0, out.shape[0], FRAME_CHUNK)], dim=0)
        else:
            out = self.to_out(out)
        return out.view(b, n_steps, -1, h, w)


class CrossAttentionUTAE(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        self.stems = nn.ModuleList([PixelStem(info["streams"][name], cfg.dim, 2) for name in cfg.streams])
        self.fusion = CrossAttentionFusion(cfg.dim, cfg.dim, len(cfg.streams), n_heads=cfg.heads)
        # pad_value = 0: the fused padded S2 steps are set to 0 below, so U-TAE's shared conv blocks skip them
        self.utae = UTAE(cfg.dim, out_conv=(32, info["num_classes"]), stem="none", pad_value=0)
        self.criterion = criterion

    def forward(self, inputs):
        feats, positions, masks = [], [], []
        for name, stem in zip(self.cfg.streams, self.stems):
            s = inputs[name]
            b, t = s["x"].shape[:2]
            feats.append(stem(s["x"].reshape(b * t, *s["x"].shape[2:])).view(b, t, -1, *s["x"].shape[3:]))
            positions.append(_days(s))
            masks.append(s["valid"].bool())
        fused = self.fusion(feats, positions, masks)
        valid = masks[0]
        fused = fused * valid[:, :, None, None, None].to(fused.dtype)
        return {"logits": self.utae(fused, positions[0], pad_mask=~valid)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)
