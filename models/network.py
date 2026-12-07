"""Model factory, optimizer parameter groups, and safe checkpoint loading."""

import torch.nn as nn

from utils.losses import build_criterion

#: Parameters excluded from weight decay (in addition to all parameters with ndim <= 1)
NO_DECAY_NAMES = ("query_embed", "pos_query", "Q", "rel_bias")


def model_classes():
    from models.composite import CompositeUTAE
    from models.fusion_baselines import CrossAttentionUTAE, DecisionFusionUTAE, EarlyFusionUTAE
    from models.segmentor import FrontendUTAE, LateFusionRaw, MultiStreamUTAE, UTAESegmentor
    return {"utae": UTAESegmentor, "frontend": FrontendUTAE, "fusion": MultiStreamUTAE, "late_raw": LateFusionRaw,
            "composite": CompositeUTAE, "early": EarlyFusionUTAE, "decision": DecisionFusionUTAE,
            "xattn": CrossAttentionUTAE, "backbone": _backbone()}


def _backbone():
    from models.backbones import BackboneSegmentor
    return BackboneSegmentor


def build_model(cfg, info) -> nn.Module:
    criterion = build_criterion(cfg.loss, 1.0, ignore_index=info.get("ignore_index", -100))
    return model_classes()[cfg.model](cfg, info, criterion)


def count_parameters(module: nn.Module, trainable: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable)


def _no_decay(name: str, param) -> bool:
    return param.ndim <= 1 or name.split(".")[-1] in NO_DECAY_NAMES


def parameter_groups(model: nn.Module, lr: float, weight_decay: float = 0.0):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay = weight_decay if not _no_decay(name, param) else 0.0
        if decay not in groups:
            groups[decay] = {"params": [], "lr": lr, "weight_decay": decay}
        groups[decay]["params"].append(param)
    return list(groups.values())


def load_checkpoint(model: nn.Module, path: str, map_location="cpu") -> dict:
    """Load a checkpoint saved by train.py using weights_only=True and strict=True."""
    import torch
    ck = torch.load(path, map_location=map_location, weights_only=True)
    state = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    model.load_state_dict(state, strict=True)
    if isinstance(ck, dict) and "state_dict" in ck:
        return {k: v for k, v in ck.items() if k != "state_dict"}
    return {}
