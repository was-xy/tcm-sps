"""Evaluate SODAS 2021 test checkpoints split by training vs. held-out spatial grids (Table S7).

Example:
    python -m tools.sodas_subsets --seeds 1,2,3,4,5 --paths configs/paths.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from functools import partial


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

import numpy as np
import torch
import torch.utils.data as tdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.experiments import get_config, parse_exp_names  # noqa: E402
from configs.paths import load_paths  # noqa: E402
from data.collate import pad_collate  # noqa: E402
from utils.engine import to_device  # noqa: E402
from utils.metrics import analyse_confusion_matrix  # noqa: E402
from utils.runtime import fold_dir  # noqa: E402

DEFAULT_EXPS = "sodas_mm_tcm_sps,sodas_mm_early,sodas_mm_late,sodas_mm_decision,sodas_mm_xattn,sodas_s2_utae"
GROUPS = ("seen", "unseen", "val", "none")
OUT_NAME = "sodas_subsets.json"


def cell_groups(split: dict, test_keys) -> dict:
    train_cells = {p for p, _ in split["train_keys"]}
    val_cells = {p for p, _ in split["val_keys"]}
    out = {g: [] for g in GROUPS}
    for i, (patch, _) in enumerate(test_keys):
        if patch in train_cells:
            out["seen"].append(i)
        else:
            out["unseen"].append(i)
            out["val" if patch in val_cells else "none"].append(i)
    return out


def summarise(cm: np.ndarray, samples: int) -> dict:
    if cm.sum() == 0:
        return dict(mIoU_present=None, mIoU=None, OA=None, samples=samples, cm=cm.tolist())
    m = analyse_confusion_matrix(cm)
    return dict(mIoU_present=m["mIoU_present"], mIoU=m["mIoU"], OA=m["Accuracy"], samples=samples, cm=cm.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default=DEFAULT_EXPS)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--paths", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--no_tf32", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse cached seed entries when checkpoint, metadata, norm, dates, targets, and input image SHA-256 all match")
    parser.add_argument("--force", action="store_true", help="always recompute requested experiments/seeds (default behavior; overrides --resume)")
    parser.add_argument("--allow_slow", action="store_true")
    parser.add_argument("--allow_missing", action="store_true", help="skip missing seed checkpoints instead of exiting")
    args = parser.parse_args()

    from data.build import build_cross_domain
    from data.sodas import load_split, resolve_split_path
    from models.network import build_model, load_checkpoint
    from train import frontend_path
    from utils.runtime import disable_tf32, load_confusion

    paths = load_paths(args.paths)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.no_tf32 and device.type == "cuda":
        disable_tf32()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfgs = [get_config(name) for name in parse_exp_names(args.exp)]
    bad = [c.name for c in cfgs if c.dataset != "sodas"]
    if bad:
        raise SystemExit(f"Non-SODAS experiment(s): {bad}")
    out_path = os.path.join(paths["analysis"], OUT_NAME)
    os.makedirs(paths["analysis"], exist_ok=True)
    if os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as handle:
            records = json.load(handle)
    else:
        records = {}
    split_arg = paths.get("sodas_split") or ""
    split_path = os.path.abspath(resolve_split_path(paths["sodas_root"], split_arg))
    split_sha = _sha256_file(split_path)
    split = load_split(paths["sodas_root"], split_arg)
    printed = False

    sodas_abs = os.path.abspath(paths["sodas_root"])
    use_cache = bool(args.resume and not args.force)
    meta_json_path = os.path.join(sodas_abs, "metadata.json")
    metadata_sha = _sha256_file(meta_json_path) if os.path.isfile(meta_json_path) else None
    norm_tag = split["norm_tag"]
    test_keys_sorted = sorted((int(p), int(y)) for p, y in split["test_keys"])

    def _hash_key_files(rel_fmt: str):
        h = hashlib.sha256()
        for p, y in test_keys_sorted:
            fp = os.path.join(sodas_abs, rel_fmt.format(p=p, y=y))
            if not os.path.isfile(fp):
                return None
            h.update(f"{p}\t{y}\t{_sha256_file(fp)}\n".encode("ascii"))
        return h.hexdigest()

    dates_sha = _hash_key_files(os.path.join("DATES", "dates_{p}_{y}.json"))
    target_sha = _hash_key_files(os.path.join("ANNOTATIONS", "TARGET_{p}_{y}.npy"))
    stream_norm_sha = {}
    stream_input_sha = {}
    for s_name in sorted({s for cfg in cfgs for s in cfg.streams}):
        np_path = os.path.join(sodas_abs, f"NORM_{s_name}_{norm_tag}.json")
        stream_norm_sha[s_name] = _sha256_file(np_path) if os.path.isfile(np_path) else None
        stream_input_sha[s_name] = _hash_key_files(os.path.join(f"DATA_{s_name}", f"{s_name}_{{p}}_{{y}}.npy"))

    def _build_cache_meta(cfg, ckpt_sha: str, saved_cm_sha):
        norms = {s: stream_norm_sha.get(s) for s in cfg.streams}
        inps = {s: stream_input_sha.get(s) for s in cfg.streams}
        return {
            "ckpt_sha256": ckpt_sha,
            "no_tf32": bool(args.no_tf32),
            "device_type": device.type,
            "sodas_root": sodas_abs,
            "sodas_split": split_path,
            "sodas_split_sha256": split_sha,
            "metadata_sha256": metadata_sha,
            "norm_sha256": norms,
            "dates_sha256": dates_sha,
            "target_sha256": target_sha,
            "input_sha256": inps,
            "saved_cm_sha256": saved_cm_sha,
        }

    def _meta_complete(meta: dict) -> bool:
        return (
            meta["metadata_sha256"] is not None
            and meta["dates_sha256"] is not None
            and meta["target_sha256"] is not None
            and all(v is not None for v in meta["norm_sha256"].values())
            and all(v is not None for v in meta["input_sha256"].values())
        )

    for cfg in cfgs:
        todo = []
        cache_metas = {}
        for s in seeds:
            run = fold_dir(os.path.join(paths["results"], cfg.name), s, 1)
            ckpt = os.path.join(run, "model.pth.tar")
            if not os.path.isfile(ckpt):
                if args.allow_missing:
                    print(f"  missing {ckpt}: {cfg.name} seed {s} skipped", flush=True)
                    continue
                raise SystemExit(f"Missing checkpoint: {ckpt} (pass --allow_missing to skip incomplete seeds)")
            sha = _sha256_file(ckpt)
            saved_cm_p = os.path.join(run, "confusion_matrix.npy")
            saved_cm_sha = _sha256_file(saved_cm_p) if os.path.isfile(saved_cm_p) else None
            cache_meta = _build_cache_meta(cfg, sha, saved_cm_sha)
            cache_metas[s] = cache_meta
            prev = records.get(cfg.name, {}).get(str(s))
            if use_cache and _meta_complete(cache_meta) and isinstance(prev, dict) and prev.get("_meta") == cache_meta:
                continue
            todo.append(s)
        if not todo:
            continue
        splits = build_cross_domain(cfg, paths)
        test, info = splits.test, splits.info
        groups = cell_groups(split, test.keys)
        if not printed:
            print(
                f"SODAS 2021 test: {len(test)} patches; training grids {len(groups['seen'])}, "
                f"held-out grids {len(groups['unseen'])} (val {len(groups['val'])}, other {len(groups['none'])})",
                flush=True,
            )
            printed = True
        member = np.full(len(test), -1)
        for g_i, g in enumerate(("seen", "val", "none")):
            member[groups[g]] = g_i
        n = info["num_classes"]
        for seed in todo:
            run = fold_dir(os.path.join(paths["results"], cfg.name), seed, 1)
            ckpt = os.path.join(run, "model.pth.tar")
            if not os.path.isfile(ckpt):
                if args.allow_missing:
                    print(f"  missing {ckpt}: {cfg.name} seed {seed} skipped", flush=True)
                    continue
                raise SystemExit(f"Missing checkpoint: {ckpt} (pass --allow_missing to skip incomplete seeds)")
            start = time.time()
            model = build_model(cfg, info)
            load_checkpoint(model, ckpt, map_location="cpu")
            model = model.to(device).eval()
            p = frontend_path(model, device)
            if device.type == "cuda" and "REFERENCE" in p and not args.allow_slow:
                raise SystemExit(f"{cfg.name}: {p}")
            cms = np.zeros((3, n, n), dtype=np.int64)
            loader = tdata.DataLoader(
                tdata.Subset(test, list(range(len(test)))),
                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                collate_fn=partial(pad_collate, pad_value=0.0),
            )
            offset = 0
            with torch.no_grad():
                for inputs, target in loader:
                    b = target.shape[0]
                    pred = model(to_device(inputs, device))["logits"].argmax(1).cpu().numpy()
                    target_np = target.numpy()
                    for k in range(b):
                        keep = target_np[k] != info["ignore_index"]
                        cms[member[offset + k]] += np.bincount(
                            n * target_np[k][keep] + pred[k][keep], minlength=n * n
                        ).reshape(n, n)
                    offset += b
            total = cms.sum(0)
            saved_path = os.path.join(run, "confusion_matrix.npy")
            check = "no saved confusion matrix"
            if os.path.isfile(saved_path):
                saved = load_confusion(saved_path)
                if saved.shape != (n, n):
                    raise ValueError(f"Unexpected confusion matrix shape {saved.shape} in {saved_path}")
                diff = int(np.abs(saved - total).sum())
                check = "matches training-time test" if diff == 0 else f"differs by {diff} pixels"
            rec = {
                "_meta": cache_metas[seed],
                "seen": summarise(cms[0], len(groups["seen"])),
                "unseen": summarise(cms[1] + cms[2], len(groups["unseen"])),
                "val": summarise(cms[1], len(groups["val"])),
                "none": summarise(cms[2], len(groups["none"])),
                "all": summarise(total, len(test)),
                "check": check,
            }
            records.setdefault(cfg.name, {})[str(seed)] = rec
            tmp_out = f"{out_path}.{os.getpid()}.tmp"
            with open(tmp_out, "w", encoding="utf-8") as handle:
                json.dump(records, handle)
            os.replace(tmp_out, out_path)
            fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
            print(
                f"  {cfg.name} seed {seed}: all {fmt(rec['all']['mIoU_present'])} | "
                f"seen {fmt(rec['seen']['mIoU_present'])} | unseen {fmt(rec['unseen']['mIoU_present'])} "
                f"({check}; {time.time() - start:.1f} s)",
                flush=True,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
