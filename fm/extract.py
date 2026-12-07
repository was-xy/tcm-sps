"""Extract cached frozen OlmoEarth-v1.2 monthly patch tokens and labels.npz for PASTIS-R.

Requires optional external package (not vendored):
    pip install olmoearth-pretrain-minimal==0.1.5 einops

Download official weights (allenai/OlmoEarth-v1_2-Tiny, allenai/OlmoEarth-v1_2-Base)
from Hugging Face under `<fm_weights>/<model>/{config.json,weights.pth}` and set
`fm_cache` and `fm_weights` in configs/paths.json.

Examples:
    # Build labels.npz only (no encoder or GPU required):
    python -m fm.extract --labels_only --paths configs/paths.json

    # Extract 12 monthly S2 composites (s2_monthly):
    python -m fm.extract --model OlmoEarth-v1_2-Base --regime s2_monthly --paths configs/paths.json

    # Extract joint monthly S2 + ascending S1A composites (writes s2_s1_monthly_s2 and s2_s1_monthly_s1):
    python -m fm.extract --model OlmoEarth-v1_2-Base --regime s2_s1_monthly --paths configs/paths.json
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.paths import load_paths  # noqa: E402
from fm.config import JOINT, MODEL, cache_dir, labels_path  # noqa: E402

WINDOW_START = "2018-11-01"
PERIODS = 12
PERIOD_DAYS = 30
REFERENCE_YEAR = 2019
FILL_VALUE = -10000
FP16_MAX = 65000.0
PASTIS_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
OE_S2_BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09")
OE_S1_BANDS = ("vv", "vh")
INSTANCE_DIRS = ("INSTANCE_ANNOTATIONS", "ANNOTATIONS")


def parse_day(value) -> dt.date:
    text = str(value).replace("-", "")
    return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))


def _stamps(props: dict, key: str):
    dates = props.get(key)
    if dates is None:
        return None
    if isinstance(dates, str):
        dates = json.loads(dates)
    return [int(dates[k]) for k in sorted(dates, key=int)]


def read_metadata(root: str) -> dict:
    with open(os.path.join(root, "metadata.geojson"), encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    table = {}
    for feat in features:
        props = feat["properties"]
        table[int(props["ID_PATCH"])] = {
            "fold": int(props["Fold"]),
            "dates_s2": _stamps(props, "dates-S2"),
            "dates_s1": _stamps(props, "dates-S1A"),
        }
    return table


def build_labels(pastis_root: str):
    """Build packed (patches, target uint8, instances int32) arrays from PASTIS-R annotations."""
    table = read_metadata(pastis_root)
    patches = sorted(table)
    targets, instances = [], []
    for i, patch in enumerate(patches):
        tgt = np.load(os.path.join(pastis_root, "ANNOTATIONS", f"TARGET_{patch}.npy"), allow_pickle=False)
        tgt = tgt[0] if tgt.ndim == 3 else tgt
        targets.append(tgt.astype(np.uint8))
        inst_path = None
        for folder in INSTANCE_DIRS:
            cand = os.path.join(pastis_root, folder, f"INSTANCES_{patch}.npy")
            if os.path.isfile(cand):
                inst_path = cand
                break
        if inst_path is None:
            raise FileNotFoundError(f"INSTANCES_{patch}.npy not found under {pastis_root}")
        inst = np.load(inst_path, allow_pickle=False)
        instances.append(inst.reshape(inst.shape[-2:]).astype(np.int32))
        if (i + 1) % 500 == 0:
            print(f"[fm.extract] labels {i + 1}/{len(patches)}", flush=True)
    return np.asarray(patches, dtype=np.int64), np.stack(targets), np.stack(instances)


def window_days(stamps, start: str = WINDOW_START):
    origin = parse_day(start)
    days = np.array([(parse_day(s) - origin).days for s in stamps], dtype=np.int64)
    return days, (days >= 0) & (days < PERIODS * PERIOD_DAYS)


def period_centres(start: str = WINDOW_START):
    origin = parse_day(start)
    return [origin + dt.timedelta(days=p * PERIOD_DAYS + PERIOD_DAYS // 2) for p in range(PERIODS)]


def times_of(dates):
    return np.array([[d.year - REFERENCE_YEAR, d.timetuple().tm_yday] for d in dates], dtype=np.int64)


def timestamps_of(dates):
    return np.array([[d.day, d.month - 1, d.year] for d in dates], dtype=np.int64)


def to_oe_s2(x: np.ndarray) -> np.ndarray:
    """Reorder (T, 10, H, W) PASTIS-R S2 bands to (T, H, W, 12) OlmoEarth order (NaN for B01/B09)."""
    t, _, h, w = x.shape
    out = np.full((t, h, w, len(OE_S2_BANDS)), np.nan, dtype=np.float32)
    idx = {b: i for i, b in enumerate(PASTIS_BANDS)}
    for j, band in enumerate(OE_S2_BANDS):
        if band in idx:
            out[..., j] = x[:, idx[band]]
    return out


def to_oe_s1(x: np.ndarray) -> np.ndarray:
    """Reorder (T, 2, H, W) ascending S1A [VV, VH] dB to (T, H, W, 2)."""
    return np.ascontiguousarray(np.moveaxis(x, 1, -1), dtype=np.float32)


def monthly_composites(x: np.ndarray, days: np.ndarray):
    """Per-pixel median over 12 30-day windows; empty windows copy nearest non-empty (ties earlier)."""
    period = np.asarray(days) // PERIOD_DAYS
    filled = [p for p in range(PERIODS) if (period == p).any()]
    if not filled:
        raise ValueError("No observations inside the 12x30-day compositing window.")
    out = np.empty((PERIODS,) + x.shape[1:], dtype=np.float32)
    for p in filled:
        out[p] = np.median(x[period == p], axis=0)
    for p in range(PERIODS):
        if p not in filled:
            out[p] = out[min(filled, key=lambda q: (abs(q - p), q))]
    return out, len(filled)


def load_window_s2(root: str, patch: int, stamps, start: str = WINDOW_START):
    images = np.load(os.path.join(root, "DATA_S2", f"S2_{patch}.npy"), allow_pickle=False)
    if images.shape[0] != len(stamps):
        raise ValueError(f"Patch {patch}: {images.shape[0]} S2 frames vs {len(stamps)} dates")
    days, inside = window_days(stamps, start)
    observed = ~(images.reshape(images.shape[0], -1) == FILL_VALUE).all(axis=1)
    keep = inside & observed
    if not keep.any():
        raise ValueError(f"Patch {patch}: no valid S2 frame inside window starting {start}")
    return images[keep].astype(np.float32), days[keep]


def load_window_s1(root: str, patch: int, stamps, start: str = WINDOW_START):
    if stamps is None:
        raise ValueError(f"Patch {patch}: metadata.geojson lacks dates-S1A")
    images = np.load(os.path.join(root, "DATA_S1A", f"S1A_{patch}.npy"), allow_pickle=False)
    if images.shape[0] != len(stamps):
        raise ValueError(f"Patch {patch}: {images.shape[0]} S1A frames vs {len(stamps)} dates")
    x = images[:, :2].astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    days, inside = window_days(stamps, start)
    keep = inside & np.isfinite(x.reshape(x.shape[0], -1)).any(axis=1)
    if not keep.any():
        raise ValueError(f"Patch {patch}: no valid S1A frame inside window starting {start}")
    return x[keep], days[keep]


class CacheWriter:
    """Resumable float16 memmap cache writer producing {tokens.f16, meta.json}."""

    def __init__(self, out_dir: str, layout: dict, patches: list, n_tokens: int, dim: int):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.meta_path = os.path.join(out_dir, "meta.json")
        self.offsets = {p: i * PERIODS for i, p in enumerate(patches)}
        total = len(patches) * PERIODS
        layout = json.loads(json.dumps({**layout, "frames": total}))
        self.meta = {"layout": layout, "done": {}}
        if os.path.isfile(self.meta_path):
            with open(self.meta_path, encoding="utf-8") as handle:
                old = json.load(handle)
            if old.get("layout") != layout:
                raise SystemExit(f"Incompatible existing cache layout in {out_dir}; remove folder to restart.")
            self.meta = old
        self.total = total
        self.gib = total * n_tokens * dim * 2 / 2 ** 30
        self.tokens_file = os.path.join(out_dir, "tokens.f16")
        expected_bytes = total * n_tokens * dim * 2
        tokens_ok = os.path.isfile(self.tokens_file) and os.path.getsize(self.tokens_file) == expected_bytes
        if not tokens_ok:
            # Never resume old 'done' records when tokens.f16 is missing or truncated
            self.meta = {"layout": layout, "done": {}, "complete": False}
        self.new = not tokens_ok
        self.shape = (total, n_tokens, dim)
        self.tokens = None
        self.max_abs = 0.0

    def _write_meta(self):
        tmp = f"{self.meta_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.meta, handle)
        os.replace(tmp, self.meta_path)

    def open(self):
        if self.new:
            self._write_meta()
        self.tokens = np.memmap(self.tokens_file, dtype=np.float16, mode="w+" if self.new else "r+", shape=self.shape)

    def done(self, patch: int) -> bool:
        return str(patch) in self.meta["done"]

    def store(self, patch: int, block: np.ndarray, times: np.ndarray, filled: int):
        peak = float(np.abs(block).max())
        self.max_abs = max(self.max_abs, peak)
        if peak > FP16_MAX:
            raise SystemExit(f"Token magnitude {peak:.0f} exceeds float16 limit (patch {patch})")
        off = self.offsets[patch]
        self.tokens[off:off + block.shape[0]] = block.astype(np.float16)
        self.meta["done"][str(patch)] = {
            "offset": off, "length": int(block.shape[0]),
            "times": times.tolist(), "filled_periods": filled,
        }

    def flush(self):
        self.tokens.flush()
        self._write_meta()

    def finish(self, n_patches: int):
        self.meta["complete"] = len(self.meta["done"]) == n_patches
        self.meta["max_abs_token"] = max(self.max_abs, self.meta.get("max_abs_token", 0.0))
        self.flush()


def _import_olmoearth():
    try:
        import olmoearth_pretrain_minimal as oe
        from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.constants import Modality
        from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.datatypes import MaskedOlmoEarthSample
    except ImportError as exc:
        raise SystemExit(
            f"Missing optional dependency 'olmoearth-pretrain-minimal' ({exc}). "
            "Install with: pip install olmoearth-pretrain-minimal==0.1.5 einops"
        ) from exc
    return oe, Modality, MaskedOlmoEarthSample


def _model_version(name: str) -> str:
    for tok in name.replace("-", " ").replace("_", ".").split():
        if tok.lower().startswith("v1"):
            return tok.lower()
    raise ValueError(f"Cannot infer OlmoEarth version from model name {name!r}")


def _bandsets(encoder, modality_name: str) -> int:
    for mod in encoder.modules():
        if type(mod).__name__ == "MultiModalPatchEmbeddings":
            return int(mod.tokenization_config.get_num_bandsets(modality_name))
    raise RuntimeError("MultiModalPatchEmbeddings not found inside OlmoEarth encoder")


def _embed_dim(encoder) -> int:
    for mod in encoder.modules():
        if type(mod).__name__ == "MultiModalPatchEmbeddings":
            return int(getattr(mod, "embedding_size"))
    raise RuntimeError("MultiModalPatchEmbeddings not found inside OlmoEarth encoder")


@torch.no_grad()
def _encode(encoder, sample_cls, data: dict, timestamps: torch.Tensor, patch_size: int, precision: str) -> dict:
    fields = {}
    for name, x in data.items():
        fields[name] = x
        fields[name + "_mask"] = torch.zeros(
            *x.shape[:4], _bandsets(encoder, name), dtype=torch.long, device=x.device
        )
    sample = sample_cls(timestamps=timestamps, **fields)
    use_bf16 = precision == "bf16" and timestamps.is_cuda
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = encoder(sample, patch_size=patch_size, input_res=10, fast_pass=True)
    tokens = {}
    for name in data:
        tok = getattr(out["tokens_and_masks"], name)
        if tok.ndim != 6 or tok.shape[4] != 1:
            raise RuntimeError(f"Unexpected {name} token shape {tuple(tok.shape)}")
        tokens[name] = tok[..., 0, :].float()
    return tokens


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL, help="folder under fm_weights (e.g. OlmoEarth-v1_2-Base)")
    parser.add_argument("--regime", default="s2_monthly", choices=("s2_monthly", JOINT))
    parser.add_argument("--labels_only", action="store_true", help="only write <fm_cache>/labels.npz and exit")
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--window_start", default=WINDOW_START)
    parser.add_argument("--batch", type=int, default=0, help="patches per forward (0 = automatic)")
    parser.add_argument("--precision", default="fp32", choices=("fp32", "bf16"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_tf32", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="extract first N patches only (debugging)")
    parser.add_argument("--paths", default=None)
    args = parser.parse_args(argv)

    paths = load_paths(args.paths)
    if not paths.get("fm_cache"):
        raise SystemExit("Set 'fm_cache' in configs/paths.json.")
    root = paths["pastis_root"]
    lbl_file = labels_path(paths)
    if not os.path.isfile(lbl_file):
        patches_arr, targets_arr, inst_arr = build_labels(root)
        os.makedirs(os.path.dirname(lbl_file), exist_ok=True)
        tmp = f"{lbl_file}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, patches=patches_arr, target=targets_arr, instances=inst_arr)
        os.replace(tmp, lbl_file)
        print(f"[fm.extract] wrote {lbl_file} ({len(patches_arr)} patches)", flush=True)
    if args.labels_only:
        return 0

    if not paths.get("fm_weights"):
        raise SystemExit("Set 'fm_weights' in configs/paths.json to the directory holding downloaded OlmoEarth weights.")
    wdir = os.path.join(paths["fm_weights"], args.model)
    for req in ("config.json", "weights.pth"):
        if not os.path.isfile(os.path.join(wdir, req)):
            raise SystemExit(f"Missing {os.path.join(wdir, req)} (download official weights from Hugging Face).")

    from utils.runtime import disable_tf32
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.no_tf32 and device.type == "cuda":
        disable_tf32()

    oe, Modality, MaskedOlmoEarthSample = _import_olmoearth()
    version = _model_version(args.model)
    norm_s2 = oe.Normalizer(std_multiplier=2.0, model_type=version)
    assert tuple(Modality.SENTINEL2_L2A.band_order) == OE_S2_BANDS
    norm_s1 = oe.Normalizer(std_multiplier=2.0, model_type=version) if args.regime == JOINT else None
    if norm_s1 is not None:
        assert tuple(Modality.SENTINEL1.band_order) == OE_S1_BANDS

    encoder = oe.load_model_from_path(wdir, load_weights=True).encoder.eval().to(device)
    for param in encoder.parameters():
        param.requires_grad_(False)
    dim = _embed_dim(encoder)

    table = read_metadata(root)
    patches = sorted(table)[:args.limit] if args.limit else sorted(table)
    first = np.load(os.path.join(root, "DATA_S2", f"S2_{patches[0]}.npy"), mmap_mode="r", allow_pickle=False)
    height, width = int(first.shape[-2]), int(first.shape[-1])
    ps = args.patch_size
    if height % ps or width % ps:
        raise SystemExit(f"patch_size={ps} does not divide {height}x{width}")
    grid = (height // ps, width // ps)
    n_tokens = grid[0] * grid[1]

    def _layout(rname: str, extra: dict = None) -> dict:
        lay = {
            "model": args.model, "version": version, "regime": rname, "patch_size": ps,
            "grid": list(grid), "image_size": [height, width], "dim": dim, "n_tokens": n_tokens,
            "window_start": args.window_start, "precision": args.precision,
            "has_location": False, "patches": [int(p) for p in patches],
        }
        if extra:
            lay.update(extra)
        return lay

    if args.regime == JOINT:
        writers = {
            "sentinel2_l2a": CacheWriter(cache_dir(paths, args.model, f"{JOINT}_s2"), _layout(f"{JOINT}_s2", {"modality": "sentinel2_l2a"}), patches, n_tokens, dim),
            "sentinel1": CacheWriter(cache_dir(paths, args.model, f"{JOINT}_s1"), _layout(f"{JOINT}_s1", {"modality": "sentinel1"}), patches, n_tokens, dim),
        }
    else:
        writers = {
            "sentinel2_l2a": CacheWriter(cache_dir(paths, args.model, "s2_monthly"), _layout("s2_monthly"), patches, n_tokens, dim),
        }

    first_dir = next(iter(writers.values())).out_dir
    free_gib = shutil.disk_usage(first_dir).free / 2 ** 30
    need_gib = sum(w.gib for w in writers.values() if w.new)
    if need_gib and need_gib + 1.0 > free_gib:
        raise SystemExit(f"Insufficient free space in {first_dir}: need {need_gib:.1f} GiB, free {free_gib:.1f} GiB")
    for w in writers.values():
        w.open()

    default_bs = (2 if dim <= 384 else 1) if args.regime == JOINT else (4 if dim <= 384 else 1)
    batch = args.batch or default_bs
    todo = [p for p in patches if not all(w.done(p) for w in writers.values())]
    centres = period_centres(args.window_start)
    centres_times = times_of(centres)
    centres_ts = torch.from_numpy(timestamps_of(centres))
    t0, done_now, pending = time.time(), 0, []
    print(f"[fm.extract] {args.model} {args.regime}: {len(patches) - len(todo)} done, {len(todo)} todo, batch={batch}", flush=True)

    for idx, patch in enumerate(todo):
        s2_raw, d_s2 = load_window_s2(root, patch, table[patch]["dates_s2"], args.window_start)
        s2_norm = np.asarray(norm_s2.normalize(Modality.SENTINEL2_L2A, to_oe_s2(s2_raw)), dtype=np.float32)
        if not np.isfinite(s2_norm).all():
            raise ValueError(f"Non-finite S2 values after OlmoEarth normalization (patch {patch})")
        c_s2, f_s2 = monthly_composites(s2_norm, d_s2)
        data, fills = {"sentinel2_l2a": c_s2}, {"sentinel2_l2a": f_s2}
        if args.regime == JOINT:
            s1_raw, d_s1 = load_window_s1(root, patch, table[patch]["dates_s1"], args.window_start)
            s1_norm = np.asarray(norm_s1.normalize(Modality.SENTINEL1, to_oe_s1(s1_raw)), dtype=np.float32)
            if not np.isfinite(s1_norm).all():
                raise ValueError(f"Non-finite S1 values after OlmoEarth normalization (patch {patch})")
            data["sentinel1"], fills["sentinel1"] = monthly_composites(s1_norm, d_s1)
        pending.append((patch, data, fills))
        if len(pending) == batch or idx == len(todo) - 1:
            ts = centres_ts[None].expand(len(pending), -1, -1).to(device).contiguous()
            stacked = {
                mod: torch.from_numpy(np.stack([d[mod] for _, d, _ in pending])).permute(0, 2, 3, 1, 4).to(device)
                for mod in pending[0][1]
            }
            toks = _encode(encoder, MaskedOlmoEarthSample, stacked, ts, ps, args.precision)
            for mod, tok in toks.items():
                arr = tok.permute(0, 3, 1, 2, 4).reshape(len(pending), PERIODS, n_tokens, dim).cpu().numpy()
                for i, (q, _, fl) in enumerate(pending):
                    writers[mod].store(q, arr[i], centres_times, fl[mod])
            done_now += len(pending)
            pending = []
            if done_now % 50 == 0 or idx == len(todo) - 1:
                for w in writers.values():
                    w.flush()
                rate = done_now / max(time.time() - t0, 1e-6)
                print(f"[fm.extract] {done_now}/{len(todo)} extracted ({rate:.2f} patch/s)", flush=True)

    for w in writers.values():
        w.finish(len(patches))
    print(f"[fm.extract] finished {args.model} {args.regime}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
