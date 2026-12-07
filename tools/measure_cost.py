"""Profile trainable parameters, module-wise GFLOPs, latency, and peak VRAM (FP32, TF32 off).

Input convention matches the paper: 128 x 128 pixels with 40 S2 dates (10 bands)
and 70 dates per S1 orbit (3 channels each). GFLOPs are counted on the reference
PyTorch path with explicit SDPA (MAC = 2 FLOPs, single sample forward).

Examples:
    python -m tools.measure_cost --exp pastis_mm_tcm_sps --flops_only
    python -m tools.measure_cost --exp pastis_mm_tcm_sps,pastis_mm_early,pastis_mm_late
    python -m tools.measure_cost --t_curve --scales 0.5,1,1.5,2
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.experiments import get_config, parse_exp_names  # noqa: E402
from configs.paths import load_paths  # noqa: E402

LENGTHS = {"S2": (40, 10), "S1A": (70, 3), "S1D": (70, 3)}
DEFAULT_EXPS = (
    "pastis_mm_tcm_sps,pastis_mm_early,pastis_mm_late,pastis_mm_decision,pastis_mm_xattn,"
    "pastis_mm_tcm,pastis_mm_nocal_sps,pastis_mm_tcm_mean_sps,pastis_mm_tcm_flat_sps,"
    "pastis_mm_tcm_k1_sps,pastis_mm_tcm_k2_sps,pastis_mm_tcm_k8_sps,"
    "pastis_mm_composite_monthly,pastis_mm_fixed_calendar,pastis_mm_ltae_front,pastis_mm_nocal,"
    "pastis_s2_utae,pastis_s2_composite_monthly,pastis_s2_fixed_monthly,pastis_s2_ltae_front,"
    "pastis_s2_tcm,pastis_s2_tcm_sps,"
    "pastis_s2_uconvlstm,pastis_s2_uconvlstm_tcm_sps,pastis_s2_unet3d_nodrop,"
    "pastis_s2_unet3d_tcm_sps,pastis_s2_tsvit,pastis_s2_tsvit_tcm_sps"
)
T_EXPS = (
    "pastis_mm_tcm_sps,pastis_mm_tcm,pastis_mm_early,pastis_mm_late,"
    "pastis_mm_decision,pastis_mm_xattn,pastis_mm_composite_monthly,"
    "pastis_s2_utae,pastis_s2_tcm,pastis_s2_tcm_sps"
)
SWITCHES = ("SITS_TCM_TRITON", "SITS_POOL_TRITON", "SITS_SPS_TRITON", "SITS_XATTN_SDPA")


def make_inputs(b, device, streams, hw=128, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name in streams:
        t, c = LENGTHS[name]
        days = torch.sort(torch.randperm(420, generator=gen)[:t]).values.float() + 255.0
        times = torch.stack([torch.where(days > 365, 0.0, -1.0), torch.where(days > 365, days - 365, days)], -1)
        out[name] = dict(
            x=torch.randn(b, t, c, hw, hw, generator=gen).to(device),
            times=times[None].repeat(b, 1, 1).to(device),
            season=torch.zeros(b, device=device),
            gdd=torch.zeros(b, t, device=device),
            valid=torch.ones(b, t, dtype=torch.bool, device=device),
        )
    return out


def info_for(cfg):
    streams = {name: c for name, (_, c) in LENGTHS.items()}
    return dict(
        num_classes=19, ignore_index=-100, gdd_range=(-1400.0, 4200.0),
        streams=streams, in_channels=streams[cfg.modality], image_size=128,
    )


def pick(cfg, inputs):
    return inputs if cfg.multi_stream else inputs[cfg.modality]


def group_of(name):
    if ".stem" in name or "in_conv" in name or name.startswith("stems"):
        return "stem"
    for group, keys in (
        ("temporal", ("tcms", "frontend")),
        ("fusion", ("fusion",)),
        ("sps", ("set_stats",)),
        ("backbone", ("utae", "branches", "head", "aux_heads")),
    ):
        if any(name.startswith(k) for k in keys):
            return group
    return "other"


def explicit_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_):
    """Decomposed scaled dot-product attention so FlopCounterMode counts matmuls consistently."""
    scores = torch.matmul(query, key.transpose(-2, -1)) * (query.shape[-1] ** -0.5 if scale is None else scale)
    if is_causal:
        n_q, n_k = scores.shape[-2:]
        attn_mask = torch.ones(n_q, n_k, dtype=torch.bool, device=scores.device).tril()
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask
    return torch.matmul(scores.softmax(-1), value)


def count_flops(cfg):
    import torch.nn.functional as F
    from torch.utils.flop_counter import FlopCounterMode
    from models.network import build_model, count_parameters

    saved = {v: os.environ.get(v) for v in SWITCHES}
    for v in SWITCHES:
        os.environ[v] = "0"
    fused_sdpa = F.scaled_dot_product_attention
    try:
        model = build_model(cfg, info_for(cfg)).eval()
        params = count_parameters(model)
        inputs = make_inputs(1, "cpu", cfg.streams)
        F.scaled_dot_product_attention = explicit_sdpa
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(pick(cfg, inputs))
    finally:
        F.scaled_dot_product_attention = fused_sdpa
        for v, value in saved.items():
            os.environ.pop(v, None) if value is None else os.environ.__setitem__(v, value)
    per_module = counter.get_flop_counts()
    total = sum(per_module.get("Global", {}).values())
    names = [n for n in per_module if n != "Global"]
    groups = {}
    for name in names:
        if any(other != name and other.startswith(name + ".") for other in names):
            continue
        short = name.split(".", 1)[1] if "." in name else name
        g = group_of(short)
        groups[g] = groups.get(g, 0) + sum(per_module[name].values())
    groups["total"] = total
    return params, {k: round(v / 1e9, 3) for k, v in groups.items()}


def measure(cfg, device, steps=10):
    from models.network import build_model, count_parameters
    from train import frontend_path

    torch.manual_seed(17)
    model = build_model(cfg, info_for(cfg)).to(device)
    path = frontend_path(model, device)
    if "REFERENCE" in path:
        raise RuntimeError(f"Benchmark refused reference path on CUDA: {path}")
    train_in = make_inputs(4, device, cfg.streams)
    target = torch.randint(0, 19, (4, 128, 128), device=device)
    torch.cuda.reset_peak_memory_stats()
    times = []
    model.train()
    for step in range(steps + 3):
        torch.cuda.synchronize()
        start = time.time()
        loss = model.loss(model(pick(cfg, train_in)), target)
        loss.backward()
        torch.cuda.synchronize()
        if step >= 3:
            times.append((time.time() - start) * 1000)
        model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    model.eval()
    infer_in = make_inputs(1, device, cfg.streams, seed=1)
    infer = []
    with torch.no_grad():
        for step in range(steps + 3):
            torch.cuda.synchronize()
            start = time.time()
            model(pick(cfg, infer_in))
            torch.cuda.synchronize()
            if step >= 3:
                infer.append((time.time() - start) * 1000)
    params = count_parameters(model)
    del model, train_in, infer_in
    torch.cuda.empty_cache()
    return dict(
        train_ms=round(sorted(times)[len(times) // 2], 2),
        infer_ms=round(sorted(infer)[len(infer) // 2], 2),
        peak_gb=round(peak, 2), params=params, path=path,
        gpu=torch.cuda.get_device_name(device),
    )


def t_curve(names, scales, device, flops_only: bool = False):
    base = dict(LENGTHS)
    out = {}
    try:
        for exp_name in names:
            cfg = get_config(exp_name)
            rows = {}
            for scale in scales:
                for sname, (t, c) in base.items():
                    LENGTHS[sname] = (max(2, int(round(t * scale))), c)
                entry = {"T": {s: LENGTHS[s][0] for s in cfg.streams}, "oom": False}
                if not flops_only:
                    try:
                        entry.update(measure(cfg, device))
                        entry["status"] = "ok"
                    except RuntimeError as err:
                        if "out of memory" not in str(err).lower():
                            raise
                        entry["oom"] = True
                        entry["status"] = "oom"
                        torch.cuda.empty_cache()
                else:
                    entry["status"] = "flops_only"
                params, gflops = count_flops(cfg)
                entry.setdefault("params", params)
                entry["gflops"] = gflops["total"]
                rows[f"{scale:g}"] = entry
                if entry["status"] == "flops_only":
                    desc = f"{entry['params']:,} params (flops_only)"
                elif entry["oom"]:
                    desc = "OOM"
                else:
                    desc = f"train {entry['train_ms']:.0f} ms, infer {entry['infer_ms']:.1f} ms, {entry['peak_gb']:.1f} GB"
                print(
                    f"  T-curve {exp_name} x{scale:g} T={entry['T']}: {desc}, {entry['gflops']:.1f} GFLOPs",
                    flush=True,
                )
            out[exp_name] = rows
    finally:
        LENGTHS.update(base)
    return out


def _save_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
    os.replace(tmp, path)


def main():
    from utils.runtime import disable_tf32

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default=DEFAULT_EXPS)
    parser.add_argument("--t_curve", action="store_true")
    parser.add_argument("--t_exp", default=T_EXPS)
    parser.add_argument("--scales", default="0.5,1,1.5,2")
    parser.add_argument("--flops_only", action="store_true", help="count params and GFLOPs only (CPU supported)")
    parser.add_argument("--out", default=None, help="optional JSON output path")
    parser.add_argument("--paths", default=None)
    args = parser.parse_args()

    out_path = args.out
    if out_path is None:
        if args.paths:
            out_path = os.path.join(load_paths(args.paths)["analysis"], "cost.json")
        else:
            out_path = os.path.join(ROOT, "analysis", "cost.json")
    out_path = os.path.abspath(os.path.expanduser(out_path))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as handle:
            record = json.load(handle)
    else:
        record = {}
    record.setdefault("runs", {})

    if not args.flops_only and not torch.cuda.is_available():
        raise SystemExit("Latency/memory profiling requires CUDA; pass --flops_only on CPU.")
    device = torch.device("cuda") if (torch.cuda.is_available() and not args.flops_only) else torch.device("cpu")
    if device.type == "cuda":
        disable_tf32()
    if args.t_curve:
        t_names = parse_exp_names(args.t_exp)
        for ename in t_names:
            c = get_config(ename)
            if c.dataset != "pastis":
                raise SystemExit(f"tools.measure_cost expects PASTIS-R experiments, got {c.name} ({c.dataset})")
        record["t_curve"] = t_curve(
            t_names,
            [float(s) for s in args.scales.split(",") if s.strip()],
            device,
            flops_only=args.flops_only,
        )
        _save_json_atomic(out_path, record)
        print(f"written: {out_path}")
        return

    print(f"{'experiment':<32} {'params':>10} {'GFLOPs':>8} {'train ms':>9} {'infer ms':>9} {'GB':>6}")
    for exp_name in parse_exp_names(args.exp):
        cfg = get_config(exp_name)
        if cfg.dataset != "pastis":
            raise SystemExit(f"tools.measure_cost expects PASTIS-R experiments, got {cfg.name} ({cfg.dataset})")
        params, gflops = count_flops(cfg)
        entry = {"params": params, "gflops": gflops, "oom": False, "status": "flops_only"}
        if not args.flops_only:
            try:
                entry.update(measure(cfg, device))
                entry["status"] = "ok"
            except RuntimeError as err:
                if "out of memory" not in str(err).lower():
                    raise
                entry["oom"] = True
                entry["status"] = "oom"
                torch.cuda.empty_cache()
        record["runs"][exp_name] = entry
        _save_json_atomic(out_path, record)
        print(
            f"{exp_name:<32} {entry['params']:>10,} {entry['gflops']['total']:>8.1f} "
            f"{entry.get('train_ms', float('nan')):>9.1f} {entry.get('infer_ms', float('nan')):>9.1f} "
            f"{entry.get('peak_gb', float('nan')):>6.1f}",
            flush=True,
        )
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
