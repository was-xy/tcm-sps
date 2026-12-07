"""Segmentation wrappers for single-stream and multi-stream SITS models."""

import os

import torch
import torch.nn as nn

from models.frontends import build_frontend, share_frontends
from models.sps import SoftParcelStatistics, map_statistics
from models.time_encoding import temporal_coordinates
from models.utae import UTAE


def branch_checkpoint_enabled() -> bool:
    """Optional per-branch gradient checkpointing enabled via --branch_checkpoint."""
    return os.environ.get("SITS_BRANCH_CHECKPOINT", "0") == "1"


class _FrozenBatchNorm:
    """Keep BatchNorm running statistics unchanged during activation checkpoint recomputation."""

    def __init__(self, module):
        self.norms = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        self.saved = [(m.momentum, None if m.num_batches_tracked is None else m.num_batches_tracked.clone())
                      for m in self.norms]
        for m in self.norms:
            m.momentum = 0.0

    def __exit__(self, *exc):
        for m, (momentum, tracked) in zip(self.norms, self.saved):
            m.momentum = momentum
            if tracked is not None:
                m.num_batches_tracked.copy_(tracked)


def run_branch(branch, *args, **kwargs):
    """Run one branch, optionally using activation checkpointing during training without altering BN stats."""
    if not (branch_checkpoint_enabled() and branch.training and torch.is_grad_enabled()):
        return branch(*args, **kwargs)
    from torch.utils.checkpoint import checkpoint
    calls = {"n": 0}

    def forward(*a):
        calls["n"] += 1
        if calls["n"] == 1:
            return branch(*a, **kwargs)
        with _FrozenBatchNorm(branch):
            return branch(*a, **kwargs)
    return checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=True)


def build_sps(cfg) -> SoftParcelStatistics:
    return SoftParcelStatistics(cfg.dim, heads=cfg.sps_heads, qk_dim=cfg.sps_qk_dim, radius=cfg.sps_radius,
                                dilation=cfg.sps_dilation)


def pixel_stem_fused(x):
    from models import tcm
    return os.environ.get("SITS_PIXEL_STEM_TRITON", "1") != "0" and tcm._use_fused(x)


class PixelStem(nn.Module):
    """Per-pixel two-layer stem (Linear-GroupNorm-ReLU x2) operating independently at every pixel."""

    def __init__(self, in_channels: int, dim: int = 64, layers: int = 2):
        super().__init__()
        mods = [nn.Linear(in_channels, dim), nn.GroupNorm(4, dim), nn.ReLU()]
        if layers == 2:
            mods += [nn.Linear(dim, dim), nn.GroupNorm(4, dim), nn.ReLU()]
        self.stem = nn.Sequential(*mods)

    def forward(self, x):
        n, c, h, w = x.shape
        from models import tcm
        rows = x.permute(0, 2, 3, 1).reshape(-1, c)
        if pixel_stem_fused(x):
            dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            with torch.autocast(device_type=x.device.type, enabled=False):
                rows = rows.to(dtype)
                for i in range(0, len(self.stem), 3):
                    linear, norm = self.stem[i], self.stem[i + 1]
                    rows = tcm._StemNorm.apply(torch.mm(rows, linear.weight.to(dtype).t()),
                                               linear.bias.to(dtype), norm.weight.to(dtype), norm.bias.to(dtype),
                                               None, None, norm.num_groups, norm.eps, 0.0)
        else:
            rows = self.stem(rows)
        return rows.view(n, h, w, -1).permute(0, 3, 1, 2).contiguous()


def raw_utae(cfg, in_channels, out_conv):
    """Full-sequence U-TAE with a two-layer per-pixel stem (swaps in_conv after construction to preserve init order)."""
    utae = UTAE(in_channels, out_conv=out_conv, stem="light", pad_value=0)
    utae.in_conv.conv = PixelStem(in_channels, 64, 2)
    return utae


class UTAESegmentor(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.utae = raw_utae(cfg, info["in_channels"], (32, info["num_classes"]))
        self.criterion = criterion

    def forward(self, inputs):
        coords = temporal_coordinates(inputs["times"], inputs["season"])
        valid = inputs["valid"].bool()
        return {"logits": self.utae(inputs["x"], coords["days"], pad_mask=~valid)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)


class FrontendUTAE(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.frontend = build_frontend(cfg, info["in_channels"])
        self.set_stats = build_sps(cfg) if cfg.sps else None
        self.utae = UTAE(cfg.dim, out_conv=(32, info["num_classes"]), stem="none", pad_value=None)
        self.criterion = criterion

    def encode(self, inputs):
        maps, positions = self.frontend(inputs["x"], inputs["times"], inputs["season"], inputs["gdd"],
                                        inputs["valid"])
        if self.set_stats is not None:
            maps = map_statistics(self.set_stats, maps)
        return maps, positions

    def forward(self, inputs):
        maps, positions = self.encode(inputs)
        return {"logits": self.utae(maps, positions)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)


class ConcatFusion(nn.Module):
    """Window-wise linear fusion across streams (per-pixel projection n*d -> d)."""

    def __init__(self, n_streams: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(n_streams * dim, dim)

    def forward(self, streams):
        x = torch.cat(streams, dim=2).movedim(2, -1)                    # (B, K, H, W, N d)
        return self.proj(x).movedim(-1, 2)


class MultiStreamUTAE(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        modules = [build_frontend(cfg, info["streams"][name]) for name in cfg.streams]
        share_frontends(cfg, modules)
        self.tcms = nn.ModuleList(modules)
        self.fusion = ConcatFusion(len(cfg.streams), cfg.dim)
        self.set_stats = build_sps(cfg) if cfg.sps else None
        self.utae = UTAE(cfg.dim, out_conv=(32, info["num_classes"]), stem="none", pad_value=None)
        self.criterion = criterion

    def encode(self, inputs):
        maps, positions = [], None
        for name, module in zip(self.cfg.streams, self.tcms):
            s = inputs[name]
            z, pos = module(s["x"], s["times"], s["season"], s["gdd"], s["valid"])
            maps.append(z)
            positions = pos if positions is None else positions
        fused = self.fusion(maps)
        if self.set_stats is not None:
            fused = map_statistics(self.set_stats, fused)
        return fused, positions

    def forward(self, inputs):
        fused, positions = self.encode(inputs)
        return {"logits": self.utae(fused, positions)}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)


class LateFusionRaw(nn.Module):
    AUX_WEIGHT = 0.5

    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        self.branches = nn.ModuleList([raw_utae(cfg, info["streams"][name], (32,)) for name in cfg.streams])
        n_classes = info["num_classes"]
        self.head = nn.Conv2d(32 * len(cfg.streams), n_classes, kernel_size=1)
        self.aux_heads = nn.ModuleList([nn.Conv2d(32, n_classes, kernel_size=1) for _ in cfg.streams])
        self.criterion = criterion

    def forward(self, inputs):
        feats = []
        for name, branch in zip(self.cfg.streams, self.branches):
            s = inputs[name]
            days = temporal_coordinates(s["times"], s["season"])["days"]
            feats.append(run_branch(branch, s["x"], days, pad_mask=~s["valid"].bool()))
        out = {"logits": self.head(torch.cat(feats, dim=1))}
        if self.training:
            out["aux"] = [head(f) for head, f in zip(self.aux_heads, feats)]
        return out

    def loss(self, outputs, target):
        loss = self.criterion(outputs["logits"], target)
        for aux in outputs.get("aux", []):
            loss = loss + self.AUX_WEIGHT * self.criterion(aux, target)
        return loss
