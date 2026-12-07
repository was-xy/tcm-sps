"""Entry point for training frozen OlmoEarth-v1.2 readout heads on PASTIS-R.

Examples:
    python -m fm.train --model OlmoEarth-v1_2-Tiny --regimes s2_monthly --conditions full,frac20,frac10,frac05,frac01
    python -m fm.train --model OlmoEarth-v1_2-Base --regimes s2_monthly --conditions full,frac20,frac10,frac05,frac01
    python -m fm.train --model OlmoEarth-v1_2-Tiny --regimes s2_s1_monthly --conditions full
    python -m fm.train --model OlmoEarth-v1_2-Base --regimes s2_s1_monthly --conditions full
    python -m fm.train --status
"""

import argparse
import itertools
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.paths import load_paths  # noqa: E402
from fm.config import CONDITIONS, FM_FOLDS, FM_SEEDS, MODEL, REGIMES, result_path  # noqa: E402
from fm.heads import HEADS  # noqa: E402


def claim(path, stale_hours):
    lock = path + ".claim"
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > stale_hours * 3600:
        os.remove(lock)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def cells(args):
    split = lambda s, cast=str: [cast(v) for v in s.split(",") if v != ""]  # noqa: E731
    return list(itertools.product(
        split(args.regimes), split(args.conditions), split(args.folds, int), split(args.seeds, int)
    ))


def _weights_path(out_json: str) -> str:
    return (out_json[:-5] if out_json.endswith(".json") else out_json) + "_heads.pt"


def missing_heads(out_json: str, requested: list) -> list:
    """Return subset of requested head names missing from out_json or its matching _heads.pt."""
    if not os.path.isfile(out_json):
        return list(requested)
    try:
        with open(out_json, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return list(requested)
    heads_obj = data.get("heads") if isinstance(data, dict) else None
    present = set(heads_obj.keys()) if isinstance(heads_obj, dict) else set()
    pt_path = _weights_path(out_json)
    if not os.path.isfile(pt_path):
        return list(requested)
    import torch
    try:
        weights = torch.load(pt_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError):
        return list(requested)
    if not isinstance(weights, dict):
        return list(requested)
    present &= set(weights.keys())
    return [h for h in requested if h not in present]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--folds", default=",".join(str(f) for f in FM_FOLDS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in FM_SEEDS))
    parser.add_argument("--heads", default=None, help="comma-separated head names (default: all 6 heads)")
    parser.add_argument("--paths", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--share", action="store_true", help="share grid cells across multiple processes")
    parser.add_argument("--stale_hours", type=float, default=6.0)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--min_steps", type=int, default=None, help="override min_steps (debug only)")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs (debug only)")
    args = parser.parse_args()
    paths = load_paths(args.paths)
    requested = [h.strip() for h in args.heads.split(",") if h.strip()] if args.heads else list(HEADS)
    unknown = [h for h in requested if h not in HEADS]
    if unknown:
        raise SystemExit(f"Unknown head(s): {unknown}. Valid heads: {list(HEADS)}")
    todo = cells(args)
    if args.status:
        done = 0
        for regime, condition, fold, seed in todo:
            out = result_path(paths, args.model, regime, condition, fold, seed)
            miss = missing_heads(out, requested)
            if not miss:
                mark = "#"
                done += 1
            elif os.path.exists(out + ".claim"):
                mark = ">"
            elif os.path.isfile(out):
                mark = "~"
            else:
                mark = "."
            suffix = f" (missing {','.join(miss)})" if mark == "~" else ""
            print(f"  {mark} {regime} {condition} fold {fold} seed {seed}{suffix}")
        print(f"cells: {done} done of {len(todo)}")
        return
    import torch
    from fm.probe import run
    from utils.runtime import disable_tf32
    disable_tf32()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    overrides = dict(workers=args.workers)
    if args.min_steps is not None:
        overrides["min_steps"] = args.min_steps
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    for regime, condition, fold, seed in todo:
        out = result_path(paths, args.model, regime, condition, fold, seed)
        miss = missing_heads(out, requested)
        if not miss:
            continue
        lock = claim(out, args.stale_hours) if args.share else None
        if args.share and lock is None:
            continue
        try:
            run(paths, args.model, regime, condition, fold, seed, heads=miss, device=device, **overrides)
        finally:
            if lock and os.path.exists(lock):
                os.remove(lock)


if __name__ == "__main__":
    main()
