"""Builders for per-pixel temporal front-ends (shared across single- and multi-stream models).

All front-ends start with the same two-layer per-pixel stem (Linear-GroupNorm-ReLU x2, C -> 64 -> 64):
    tcm     Calendar-window attentive weighted mean + std (or mean only when dispersion="mean")
    nocal   Single-factor TCM ablation with calendar=False (content-only scoring, retained value date PE)
    fixed   Unweighted fixed equal-width windows over the observation span (mean + std)
    ltae    L-TAE-style attentive mean front-end (16 heads, single summary map)
"""

import torch.nn as nn


def build_frontend(cfg, in_channels: int) -> nn.Module:
    if cfg.frontend == "tcm":
        from models.tcm import TCM
        return TCM(in_channels, dim=cfg.dim, n_slots=cfg.slots, n_heads=cfg.heads, pe_dim=cfg.pe_dim,
                   window="circular", sigma=cfg.tcm_sigma, dispersion=cfg.dispersion, flat=cfg.flat,
                   window_mask=cfg.window_mask, calendar=True)
    if cfg.frontend == "nocal":
        from models.tcm import TCM
        return TCM(in_channels, dim=cfg.dim, n_slots=cfg.slots, n_heads=cfg.heads, pe_dim=cfg.pe_dim,
                   window="none", sigma=cfg.tcm_sigma, dispersion=cfg.dispersion, flat=cfg.flat,
                   window_mask=False, calendar=False)
    if cfg.frontend == "fixed":
        from models.fixed import FixedWindows
        return FixedWindows(in_channels, dim=cfg.dim, mode=cfg.fixed_mode, n_windows=cfg.slots)
    if cfg.frontend == "ltae":
        from models.pooling import LTAEFront
        return LTAEFront(in_channels, dim=cfg.dim)
    raise ValueError(cfg.frontend)


def share_frontends(cfg, modules) -> None:
    """Share front-end parameters across streams while keeping per-stream PixelStems:
    tcm    query/key projections, LayerNorm, date PE terms, output head, and calendar windows
    nocal  query/key projections, LayerNorm, value date PE, and output head (TCM calendar=False)
    fixed  output head
    ltae   independent per-stream L-TAE front-end"""
    if len(modules) < 2:
        return
    reference = modules[0]
    if cfg.frontend in ("tcm", "nocal"):
        from models.tcm import share_streams
        share_streams(modules, share_windows=(cfg.frontend == "tcm"))
    elif cfg.frontend == "fixed":
        for module in modules[1:]:
            module.to_out = reference.to_out
