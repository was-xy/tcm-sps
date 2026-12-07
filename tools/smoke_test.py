"""Self-contained synthetic smoke test (no external dataset required).

Verifies forward/backward passes for representative multi-modal fusions,
temporal front-end ablations, all four cross-backbone architectures, and all
six frozen foundation-model readout heads. Optionally tests loading a released
PASTIS-R checkpoint with weights_only=True and strict=True.

Usage:
    python -m tools.smoke_test --device cpu
    python -m tools.smoke_test --device cpu --ckpt checkpoints/pastis_mm_tcm_sps/seed1/Fold_1/model.pth.tar
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.experiments import ALL, get_config  # noqa: E402
from fm.heads import HEADS, Readout  # noqa: E402
from models.network import build_model, count_parameters, load_checkpoint  # noqa: E402

REPRESENTATIVE_EXPS = (
    "pastis_mm_tcm_sps",
    "pastis_mm_early",
    "pastis_mm_late",
    "pastis_mm_decision",
    "pastis_mm_xattn",
    "pastis_mm_tcm",
    "pastis_mm_nocal_sps",
    "pastis_mm_tcm_mean_sps",
    "pastis_mm_tcm_flat_sps",
    "pastis_mm_tcm_k1_sps",
    "pastis_mm_composite_monthly",
    "pastis_mm_fixed_calendar",
    "pastis_mm_ltae_front",
    "pastis_mm_nocal",
    "pastis_s2_utae",
    "pastis_s2_tcm",
    "pastis_s2_tcm_sps",
    "pastis_s2_uconvlstm",
    "pastis_s2_uconvlstm_tcm_sps",
    "pastis_s2_unet3d_nodrop",
    "pastis_s2_unet3d_tcm_sps",
    "pastis_s2_tsvit",
    "pastis_s2_tsvit_tcm_sps",
    "sodas_mm_tcm_sps",
    "planteur_mm_tcm_sps",
)


def make_dummy_stream(b, t, c, hw, device, seed):
    gen = torch.Generator().manual_seed(seed)
    days = torch.sort(torch.randperm(320, generator=gen)[:t]).values.float() + 20.0
    times = torch.stack([torch.zeros_like(days), days], dim=-1)
    valid = torch.ones(b, t, dtype=torch.bool)
    if t > 3 and b > 1:
        valid[1, -1] = False
    return {
        "x": torch.randn(b, t, c, hw, hw, generator=gen).to(device),
        "times": times[None].repeat(b, 1, 1).to(device),
        "season": torch.zeros(b, device=device),
        "gdd": torch.zeros(b, t, device=device),
        "valid": valid.to(device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--exp", default="pastis_mm_tcm_sps", help="experiment name matching --ckpt")
    parser.add_argument("--ckpt", default=None, help="optional path to model.pth.tar")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        from utils.runtime import disable_tf32
        disable_tf32()

    # Validate entire registry
    if len(ALL) != 45:
        raise SystemExit(f"Expected 45 registered experiments, got {len(ALL)}")
    for cfg in ALL.values():
        cfg.validate()
    print(f"[OK] Registry validated: {len(ALL)} experiments")

    stream_ch = {"S2": 10, "S1A": 3, "S1D": 3, "S1": 3, "S1coh": 2}
    hw = 32
    b, t = 2, 6
    for idx, name in enumerate(REPRESENTATIVE_EXPS):
        cfg = get_config(name)
        ch_map = {s: (5 if cfg.dataset == "sodas" and s == "S2" else stream_ch[s]) for s in cfg.streams}
        info = dict(
            num_classes=cfg.num_classes, in_channels=ch_map[cfg.modality],
            gdd_range=(-1400.0, 4200.0), ignore_index=-100,
            streams=ch_map, image_size=hw,
        )
        torch.manual_seed(idx + 1)
        model = build_model(cfg, info).to(device)
        if cfg.multi_stream:
            inp = {s: make_dummy_stream(b, t, ch_map[s], hw, device, 100 * idx + j) for j, s in enumerate(cfg.streams)}
        else:
            inp = make_dummy_stream(b, t, ch_map[cfg.modality], hw, device, 100 * idx)
        target = torch.randint(0, cfg.num_classes, (b, hw, hw), device=device)
        out = model(inp)
        logits = out["logits"]
        if logits.shape != (b, cfg.num_classes, hw, hw):
            raise SystemExit(f"{name}: unexpected logits shape {tuple(logits.shape)}")
        if not torch.isfinite(logits).all():
            raise SystemExit(f"{name}: non-finite logits")
        loss = model.loss(out, target)
        loss.backward()
        params = count_parameters(model)
        expected_params = {
            "pastis_mm_tcm_sps": 1117897,
            "pastis_mm_nocal_sps": 1115325,
            "pastis_mm_nocal": 1094137,
            "pastis_s2_utae": 1049081,
            "pastis_s2_tcm": 1075013,
            "pastis_s2_tcm_sps": 1096201,
        }
        if name in expected_params and params != expected_params[name]:
            raise SystemExit(f"{name} param count mismatch: {params} != {expected_params[name]}")
        print(f"  [PASS] {name:<30s} params={params:>10,}  loss={loss.item():.4f}")

    # Test all 6 frozen OlmoEarth readout heads
    grid = (4, 4)
    n_tok, in_dim, patch = grid[0] * grid[1], 32, 4
    feats = torch.randn(2, 5, n_tok, in_dim, device=device)
    valid = torch.ones(2, 5, dtype=torch.bool, device=device)
    times = torch.stack([torch.zeros(2, 5), torch.linspace(15, 330, 5)[None].repeat(2, 1)], dim=-1).to(device)
    tgt_fm = torch.randint(0, 19, (2, grid[0] * patch, grid[1] * patch), device=device)
    for head in HEADS:
        ro = Readout(head, in_dim, 19, patch, grid, dim=64).to(device)
        y = ro(feats, valid, times)
        if y.shape != (2, 19, 16, 16) or not torch.isfinite(y).all():
            raise SystemExit(f"FM head {head}: invalid output")
        loss = torch.nn.functional.cross_entropy(y, tgt_fm)
        loss.backward()
        print(f"  [PASS] fm/{head:<27s} loss={loss.item():.4f}")

    # Verify fm.extract compositing & band-reordering helpers in memory
    import numpy as np
    from fm.extract import monthly_composites, to_oe_s1, to_oe_s2
    s2_dummy = np.ones((4, 10, 8, 8), dtype=np.float32)
    s2_oe = to_oe_s2(s2_dummy)
    assert s2_oe.shape == (4, 8, 8, 12) and np.isnan(s2_oe[..., 10:]).all()
    comp, filled = monthly_composites(np.nan_to_num(s2_oe), np.array([10, 12, 100, 300]))
    assert comp.shape == (12, 8, 8, 12) and filled == 3
    assert to_oe_s1(np.ones((4, 2, 8, 8), dtype=np.float32)).shape == (4, 8, 8, 2)
    print("  [PASS] fm/extract helpers verified in memory")

    if args.ckpt:
        cfg = get_config(args.exp)
        ch_map = {s: (5 if cfg.dataset == "sodas" and s == "S2" else stream_ch[s]) for s in cfg.streams}
        info = dict(
            num_classes=cfg.num_classes, in_channels=ch_map[cfg.modality], gdd_range=(-1400.0, 4200.0),
            ignore_index=-100, streams=ch_map, image_size=hw,
        )
        model = build_model(cfg, info).to(device).eval()
        meta = load_checkpoint(model, args.ckpt, map_location=device)
        if cfg.multi_stream:
            inp = {s: make_dummy_stream(1, 6, ch_map[s], hw, device, j) for j, s in enumerate(cfg.streams)}
        else:
            inp = make_dummy_stream(1, 6, ch_map[cfg.modality], hw, device, 0)
        with torch.no_grad():
            y = model(inp)["logits"]
        if y.shape != (1, cfg.num_classes, hw, hw) or not torch.isfinite(y).all():
            raise SystemExit("Checkpoint forward failed finiteness check")
        print(f"  [PASS] checkpoint loaded ({args.exp}, weights_only=True, strict=True): {args.ckpt} meta={meta}")

    print("ALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    main()
