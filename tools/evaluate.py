"""Evaluate PASTIS-R checkpoints under full S2 observations and test-time S2 dropout.

Examples:
    # Reproduce released PASTIS-R UTAE+TCM+SPS (seed 1, 5 folds) full-sequence mIoU:
    python -m tools.evaluate --exp pastis_mm_tcm_sps --folds all --settings full \
        --ckpt_root checkpoints --no_tf32 --paths configs/paths.json

    # Full + test-time optical dropout settings (Table S2b):
    python -m tools.evaluate --exp pastis_mm_tcm_sps --folds all \
        --settings full,random@0.5,random@0.2,block@0.5 --ckpt_root checkpoints --paths configs/paths.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from functools import partial

import numpy as np
import torch
import torch.utils.data as tdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.experiments import get_config, parse_exp_names  # noqa: E402
from configs.paths import load_paths  # noqa: E402
from data.build import MultiStreamPatches, fold_norm  # noqa: E402
from data.collate import pad_collate  # noqa: E402
from data.pastis import PastisPatches  # noqa: E402
from data.pastis_meta import read_patch_table  # noqa: E402
from data.retention import retention_mask  # noqa: E402
from utils.metrics import analyse_confusion_matrix  # noqa: E402
from utils.runtime import FOLD_SEQUENCE, disable_tf32, fold_dir  # noqa: E402


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)

DEFAULT_SETTINGS = "full,random@0.5,random@0.2,block@0.5"
DEFAULT_EXPS = "pastis_mm_tcm_sps"


def parse_settings(spec):
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if token == "full":
            out.append(("full", "random", 1.0))
        else:
            removal, _, keep = token.partition("@")
            if removal not in ("random", "block"):
                raise ValueError(f"Unsupported dropout setting: {token!r}")
            out.append((token, removal, float(keep)))
    return out


class WithPatch(tdata.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.patch_ids = dataset.patch_ids

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        inputs, target = self.dataset[index]
        return inputs, target, int(self.patch_ids[index])


def retain(stream, patches, removal, keep):
    """Deterministically retain a fraction of S2 observations per patch, right-padded."""
    if keep >= 1.0:
        return stream
    level = int(round(keep * 1000))
    valid = stream["valid"].bool()
    b, t = valid.shape
    masks = []
    for i, patch in enumerate(patches):
        n = int(valid[i].sum())
        m = torch.zeros(t, dtype=torch.bool)
        m[:n] = torch.from_numpy(retention_mask(n, keep, removal, int(patch), level))
        masks.append(m)
    t_new = max(int(m.sum()) for m in masks)
    out = {}
    for key, value in stream.items():
        if key == "season":
            out[key] = value
            continue
        rows = []
        for i in range(b):
            kept = value[i][masks[i]]
            pad = [0] * (2 * (kept.dim() - 1)) + [0, t_new - kept.shape[0]]
            if kept.dtype == torch.bool:
                rows.append(torch.nn.functional.pad(kept.to(torch.uint8), pad).bool())
            else:
                rows.append(torch.nn.functional.pad(kept, pad))
        out[key] = torch.stack(rows)
    return out


def derive(inputs, patches, removal, keep, multi):
    if not multi:
        return retain(inputs, patches, removal, keep)
    out = dict(inputs)
    out["S2"] = retain(inputs["S2"], patches, removal, keep)
    return out


def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    return {k: to_device(v, device) for k, v in obj.items()}


def test_loader(streams, data_root, fold, norms, table, batch_size, num_workers, pin_memory):
    folds = FOLD_SEQUENCE[fold][2]
    per = {
        s: PastisPatches(
            root=data_root, folds=folds, table=table, norm=fold_norm(s, norms[s], fold),
            modality=s, drop_rate=(0.0, 0.0), deterministic=True,
        )
        for s in streams
    }
    dataset = per[streams[0]] if len(streams) == 1 else MultiStreamPatches(per)
    return tdata.DataLoader(
        WithPatch(dataset), batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory, collate_fn=partial(pad_collate, pad_value=0.0),
    )


def confusion(pred, target, n, ignore):
    keep = (target != ignore) & (target >= 0) & (target < n)
    idx = target[keep] * n + pred[keep]
    return torch.bincount(idx, minlength=n * n).view(n, n).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default=DEFAULT_EXPS, help="comma-separated PASTIS-R experiment name(s)")
    parser.add_argument("--folds", default="all", help="'all', '1', or '1,3'")
    parser.add_argument("--settings", default=DEFAULT_SETTINGS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--paths", default=None)
    parser.add_argument("--ckpt_root", default=None, help="override root directory holding <exp>/seed<s>/Fold_<k>/model.pth.tar")
    parser.add_argument("--out_dir", default=None, help="override directory for evaluation JSON outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--no_tf32", action="store_true", help="disable CUDA matmul and cuDNN TF32")
    parser.add_argument("--resume", action="store_true", help="reuse cached fold results when metadata, weights, targets, and input image SHA-256 all match")
    parser.add_argument("--force", action="store_true", help="always recompute requested folds/settings (default behavior; overrides --resume)")
    parser.add_argument("--allow_slow", action="store_true")
    args = parser.parse_args()

    from models.network import build_model, load_checkpoint
    from train import frontend_path

    paths = load_paths(args.paths)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.no_tf32 and device.type == "cuda":
        disable_tf32()
    ckpt_root = os.path.expanduser(args.ckpt_root or paths["results"])
    if not os.path.isabs(ckpt_root):
        ckpt_root = os.path.join(ROOT, ckpt_root)
    ckpt_root = os.path.abspath(ckpt_root)
    table = read_patch_table(paths["pastis_root"])
    settings = parse_settings(args.settings)
    folds = list(range(1, 6)) if args.folds == "all" else [int(f) for f in args.folds.split(",") if f.strip()]
    cfgs = [get_config(name) for name in parse_exp_names(args.exp)]
    for cfg in cfgs:
        if cfg.dataset != "pastis":
            raise SystemExit(f"tools.evaluate expects PASTIS-R experiments, got {cfg.name} ({cfg.dataset})")
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir or os.path.join(paths["analysis"], "evaluate")))
    os.makedirs(out_dir, exist_ok=True)
    cache_paths = {}
    records = {}
    ckpt_hashes = {}
    pastis_abs = os.path.abspath(paths["pastis_root"])
    meta_sha = _sha256_file(os.path.join(pastis_abs, "metadata.geojson"))
    for cfg in cfgs:
        norm_sha = {s: _sha256_file(paths["norm"][s]) for s in cfg.streams}
        expected_meta = {
            "experiment": cfg.name,
            "seed": args.seed,
            "pastis_root": pastis_abs,
            "metadata_sha256": meta_sha,
            "ckpt_root": ckpt_root,
            "no_tf32": bool(args.no_tf32),
            "device_type": device.type,
            "norm_sha256": norm_sha,
        }
        cpath = os.path.join(out_dir, f"{cfg.name}_seed{args.seed}.json")
        cache_paths[cfg.name] = cpath
        # Preserve previously recorded folds/settings when _meta matches so subset runs
        # (e.g. --folds 1 then --folds 2) merge cleanly without discarding earlier results.
        loaded = None
        if os.path.isfile(cpath):
            with open(cpath, encoding="utf-8") as handle:
                cand = json.load(handle)
            if isinstance(cand, dict) and cand.get("_meta") == expected_meta:
                loaded = cand
        records[cfg.name] = loaded if loaded is not None else {"_meta": expected_meta}
        for fold in folds:
            ck = os.path.join(fold_dir(os.path.join(ckpt_root, cfg.name), args.seed, fold), "model.pth.tar")
            if os.path.isfile(ck):
                ckpt_hashes[(cfg.name, fold)] = _sha256_file(ck)

    use_cache = bool(args.resume and not args.force)
    fold_target_shas = {}
    fold_input_shas = {}
    for fold in folds:
        test_folds = set(FOLD_SEQUENCE[fold][2])
        pids = sorted(p for p, f in table["fold"].items() if f in test_folds)
        h = hashlib.sha256()
        ok = True
        for p in pids:
            tp = os.path.join(pastis_abs, "ANNOTATIONS", f"TARGET_{p}.npy")
            if not os.path.isfile(tp):
                ok = False
                break
            h.update(f"{p}\t{_sha256_file(tp)}\n".encode("ascii"))
        if ok:
            fold_target_shas[fold] = h.hexdigest()
        for mod in sorted({s for cfg in cfgs for s in cfg.streams}):
            hi = hashlib.sha256()
            iok = True
            for p in pids:
                ip = os.path.join(pastis_abs, f"DATA_{mod}", f"{mod}_{p}.npy")
                if not os.path.isfile(ip):
                    iok = False
                    break
                hi.update(f"{p}\t{_sha256_file(ip)}\n".encode("ascii"))
            if iok:
                fold_input_shas[(fold, mod)] = hi.hexdigest()

    cfg_streams = {cfg.name: tuple(cfg.streams) for cfg in cfgs}

    def _fold_input_sha(ename: str, fold: int):
        parts = {}
        for mod in cfg_streams[ename]:
            fp = fold_input_shas.get((fold, mod))
            if fp is None:
                return None
            parts[mod] = fp
        return parts

    def _fold_cached(ename: str, sname: str, fold: int) -> bool:
        if not use_cache:
            return False
        entry = records[ename].get(sname, {}).get(str(fold))
        if not isinstance(entry, dict):
            return False
        cur_sha = ckpt_hashes.get((ename, fold))
        cur_tgt = fold_target_shas.get(fold)
        cur_inp = _fold_input_sha(ename, fold)
        return (
            cur_sha is not None
            and cur_tgt is not None
            and cur_inp is not None
            and entry.get("ckpt_sha256") == cur_sha
            and entry.get("target_sha256") == cur_tgt
            and entry.get("input_sha256") == cur_inp
        )

    groups = {}
    for cfg in cfgs:
        groups.setdefault(tuple(cfg.streams), []).append(cfg)
    info_streams = {"S2": 10, "S1A": 3, "S1D": 3}

    for streams, group in groups.items():
        for fold in folds:
            todo = [(cfg, s) for cfg in group for s in settings if not _fold_cached(cfg.name, s[0], fold)]
            if not todo:
                continue
            models = {}
            for cfg in {c.name: c for c, _ in todo}.values():
                ckpt = os.path.join(fold_dir(os.path.join(ckpt_root, cfg.name), args.seed, fold), "model.pth.tar")
                if not os.path.isfile(ckpt):
                    raise SystemExit(f"Missing checkpoint: {ckpt}")
                ckpt_hashes.setdefault((cfg.name, fold), _sha256_file(ckpt))
                info = dict(
                    num_classes=19, in_channels=info_streams[cfg.modality],
                    gdd_range=(-1400.0, 4200.0), ignore_index=-100,
                    streams=info_streams, image_size=128,
                )
                model = build_model(cfg, info)
                load_checkpoint(model, ckpt, map_location="cpu")
                model = model.to(device).eval()
                p = frontend_path(model, device)
                if device.type == "cuda" and "REFERENCE" in p and not args.allow_slow:
                    raise SystemExit(f"{cfg.name}: {p} (pass --allow_slow or install Triton)")
                models[cfg.name] = model
            cms = {(name, s[0]): np.zeros((19, 19), dtype=np.int64) for name in models for s in settings}
            start = time.time()
            loader = test_loader(
                list(streams), paths["pastis_root"], fold, paths["norm"], table,
                args.batch_size, args.num_workers, pin_memory=(device.type == "cuda"),
            )
            with torch.no_grad():
                for inputs, target, patches in loader:
                    target = target.to(device)
                    for sname, removal, keep in settings:
                        need = [n for n in models if not _fold_cached(n, sname, fold)]
                        if not need:
                            continue
                        x = to_device(derive(inputs, patches.tolist(), removal, keep, len(streams) > 1), device)
                        for n in need:
                            pred = models[n](x)["logits"].argmax(1)
                            cms[(n, sname)] += confusion(pred, target, 19, -100)
            for (ename, sname), cm in cms.items():
                if _fold_cached(ename, sname, fold):
                    continue
                m = analyse_confusion_matrix(cm)
                records[ename].setdefault(sname, {})[str(fold)] = dict(
                    mIoU=m["mIoU"], OA=m["Accuracy"], MACRO_F1=m["MACRO_F1"],
                    ckpt_sha256=ckpt_hashes[(ename, fold)],
                    target_sha256=fold_target_shas.get(fold),
                    input_sha256=_fold_input_sha(ename, fold),
                    cm=cm.tolist(),
                )
                _write_json_atomic(cache_paths[ename], records[ename])
            print(
                f"fold {fold} {'+'.join(streams)}: {len(models)} model(s) x {len(settings)} setting(s) "
                f"in {(time.time() - start):.1f} s",
                flush=True,
            )
            del models
            if device.type == "cuda":
                torch.cuda.empty_cache()

    req_folds = sorted(dict.fromkeys(folds))
    for cfg in cfgs:
        parts = [cfg.name]
        for sname, _, _ in settings:
            vals = records[cfg.name].get(sname, {})
            present = [f for f in req_folds if str(f) in vals]
            if present:
                mious = [vals[str(f)]["mIoU"] for f in present]
                cm_sum = sum(np.asarray(vals[str(f)]["cm"], dtype=np.int64) for f in present)
                cm_miou = analyse_confusion_matrix(cm_sum)["mIoU"]
                sd = float(np.std(mious, ddof=1)) if len(mious) > 1 else 0.0
                parts.append(f"{sname}: {np.mean(mious):.2f} +/- {sd:.2f} (CM-pooled {cm_miou:.2f}, {len(present)} folds)")
            else:
                parts.append(f"{sname}: -")
        print("  " + " | ".join(parts))


if __name__ == "__main__":
    main()
