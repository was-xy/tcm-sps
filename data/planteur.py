"""PLANTEUR cross-regional dataset (official leave-one-island-out protocol, splits/loio.json).

Outputs the same three-stream format as PASTIS-R (S2 / S1A / S1D). Expected layout:
    <root>/metadata.geojson            ID_PATCH, dates-S2, dates-S1, orbits-S1 (A|D|AD), Island, Fold
    <root>/splits/loio.json            folds[island]: train / val / test patch IDs
    <root>/DATA_S2/S2_<id>.npy         (T, 10, 128, 128) uint16 (same band order as PASTIS-R)
    <root>/DATA_S1/S1_<id>.npy         (T, 2, 128, 128) float32 linear VV, VH backscatter (0 = missing)
    <root>/ANNOTATIONS/TARGET_<id>.npy (1, 128, 128) uint8, 8 classes (0..7), 255 = void
    <root>/NORM_S2_patch.json          Official S2 statistics (shared across all 5 LOIO folds)

Dataset protocol:
  * Fold k evaluates the k-th island in loio.json rotation (1 Guadeloupe, 2 Martinique, 3 Guyane,
    4 Reunion, 5 Mayotte); Saint-Martin (6 patches) stays in training.
  * S1 is split by orbit into S1A (A and AD) and S1D (D and AD), converted to 3 dB channels
    [VV_dB, VH_dB, VV_dB - VH_dB]; pixels with linear value <= 0 are treated as missing (0 after norm).
    Patches lacking one orbit (4 patches for S1D) fall back to all S1 acquisitions for that stream.
  * S2 uses official NORM_S2_patch.json; S1 dB stats are deterministically estimated once over 300
    training patches from the default split (cached as planteur_norm_S1dB.json) and reused across folds.
  * Frame dropout applies only during training; val and test keep full sequences.
  * Both present-class mIoU and all-class mIoU_all are reported (identical on all 5 PLANTEUR folds
    because every val and test split contains all 8/8 classes).
"""

import json
import os
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.utils.data as tdata

from data.calendar import date_times
from data.sampling import keep_mask

CLASS_NAMES = ("Background", "Meadow", "Fruits, vegetables, flowers", "Orchard", "Sugarcane", "Banana", "Pineapple",
               "Tropical tuber")
RAW_VOID = 255
IGNORE_INDEX = -100
SEASON_YEAR = 2019
CHANNELS = {"S2": 10, "S1A": 3, "S1D": 3}
ORBITS = {"S1A": ("A", "AD"), "S1D": ("D", "AD")}
ISLANDS = ("Guadeloupe", "Martinique", "Guyane", "Réunion", "Mayotte")      # loio.json rotation, fold 1..5
NORM_S1_FILE = "planteur_norm_S1dB.json"
NORM_S1_PATCHES = 300            # deterministic sample of 300 default-split training patches
NORM_S1_STRIDE = 4               # spatial sampling stride (every 4th row/column)


def _steps(value) -> list:
    """Parse {"0": v0, "1": v1, ...} (or JSON string) into a list ordered by integer step key."""
    if isinstance(value, str):
        value = json.loads(value)
    return [value[k] for k in sorted(value, key=int)]


def read_table(root: str) -> Dict[int, dict]:
    """Load {patch_id: {"dates": {stream: [yyyymmdd]}, "s1_index": {stream: [row_idx]}, "island", "fold"}}."""
    with open(os.path.join(root, "metadata.geojson"), encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    table = {}
    for feature in features:
        p = feature["properties"]
        patch = int(p["ID_PATCH"])
        s1_dates, orbits = _steps(p["dates-S1"]), _steps(p["orbits-S1"])
        assert len(s1_dates) == len(orbits), f"patch {patch}: {len(s1_dates)} S1 dates, {len(orbits)} orbits"
        index = {}
        for stream, keep in ORBITS.items():
            rows = [i for i, o in enumerate(orbits) if o in keep]
            index[stream] = rows if rows else list(range(len(orbits)))          # no pass of this orbit: all of S1
        table[patch] = {"dates": {"S2": _steps(p["dates-S2"]),
                                  **{s: [s1_dates[i] for i in index[s]] for s in ORBITS}},
                        "s1_index": index, "island": str(p["Island"]), "fold": int(p["Fold"])}
    return table


def loio_split(root: str, fold: int) -> Tuple[str, Dict[str, list]]:
    """Return (island_name, {"train", "val", "test": [patch_ids]}) for LOIO fold 1..5."""
    with open(os.path.join(root, "splits", "loio.json"), encoding="utf-8") as handle:
        loio = json.load(handle)
    rotation = list(loio["rotation"])
    if not 1 <= fold <= len(rotation):
        raise ValueError(f"PLANTEUR fold {fold}: loio.json has {len(rotation)} folds")
    island = rotation[fold - 1]
    split = loio["folds"][island]
    return island, {k: sorted(int(i) for i in split[k]) for k in ("train", "val", "test")}


def s2_norm(root: str):
    with open(os.path.join(root, "NORM_S2_patch.json"), encoding="utf-8") as handle:
        values = json.load(handle)["Fold_1"]
    return np.asarray(values["mean"], np.float32), np.asarray(values["std"], np.float32)


def to_db(linear: np.ndarray):
    """Convert (T, 2, H, W) linear VV/VH into ((T, 3, H, W) [VV_dB, VH_dB, VV_dB-VH_dB], (T, H, W) valid mask)."""
    valid = (linear > 0).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.where(linear > 0, linear, 1.0))
    out = np.concatenate([db, db[:, :1] - db[:, 1:2]], axis=1).astype(np.float32)
    return out, valid


def s1_db_norm(root: str, table: Dict[int, dict], cache: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load or compute 3-channel S1A/S1D dB normalization stats from default-split training patches."""
    if os.path.isfile(cache):
        with open(cache, encoding="utf-8") as handle:
            values = json.load(handle)
    else:
        train = sorted(p for p, row in table.items() if row["fold"] == 1)
        rng = np.random.default_rng(2019)
        chosen = sorted(rng.permutation(train)[:NORM_S1_PATCHES].tolist())
        acc = {s: [np.zeros(3), np.zeros(3), 0] for s in ORBITS}
        for patch in chosen:
            array = np.load(os.path.join(root, "DATA_S1", f"S1_{patch}.npy"), mmap_mode="r")
            sub = np.asarray(array[:, :, ::NORM_S1_STRIDE, ::NORM_S1_STRIDE], dtype=np.float32)
            db, valid = to_db(sub)
            for s in ORBITS:
                rows = table[patch]["s1_index"][s]
                x = db[rows].transpose(1, 0, 2, 3)[:, valid[rows]]               # (3, n valid pixels)
                acc[s][0] += x.sum(axis=1)
                acc[s][1] += (x.astype(np.float64) ** 2).sum(axis=1)
                acc[s][2] += x.shape[1]
        values = {}
        for s, (total, square, n) in acc.items():
            mean = total / n
            values[s] = {"mean": mean.tolist(), "std": np.sqrt(np.maximum(square / n - mean ** 2, 1e-12)).tolist(),
                         "pixels": int(n)}
        values["_source"] = (f"{len(chosen)} patches of the default training split (Fold 1), every "
                             f"{NORM_S1_STRIDE}th row / column, valid pixels only")
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=1)
        os.replace(tmp, cache)                       # atomic: two processes may compute it at the same time
    return {s: (np.asarray(values[s]["mean"], np.float32), np.asarray(values[s]["std"], np.float32)) for s in ORBITS}


class PlanteurPatches(tdata.Dataset):
    """Return ({stream: {x, times, gdd, valid, season}}, target), or (inputs, target) for a single stream."""

    def __init__(self, root: str, patch_ids: Sequence[int], table: Dict[int, dict], streams: Sequence[str],
                 norms: Dict[str, Tuple[np.ndarray, np.ndarray]], drop_rate: Dict[str, Tuple[float, float]],
                 deterministic: bool):
        super().__init__()
        self.root, self.table, self.streams = root, table, tuple(streams)
        self.patch_ids = [int(p) for p in patch_ids]
        self.norms, self.drop_rate, self.deterministic = norms, dict(drop_rate), deterministic

    def __len__(self) -> int:
        return len(self.patch_ids)

    def stream(self, patch: int, name: str, s1=None):
        """Load normalized (x (T, C, H, W), times (T, 2)) without frame dropout."""
        mean, std = self.norms[name]
        if name == "S2":
            x = np.load(os.path.join(self.root, "DATA_S2", f"S2_{patch}.npy")).astype(np.float32)
            x = (x - mean[None, :, None, None]) / std[None, :, None, None]
        else:
            rows = self.table[patch]["s1_index"][name]
            x, valid = to_db(s1[rows])
            x = (x - mean[None, :, None, None]) / std[None, :, None, None]
            x *= valid[:, None].astype(np.float32)                              # no observation -> 0 (the mean)
        times = date_times(self.table[patch]["dates"][name], SEASON_YEAR)
        assert x.shape[0] == len(times), f"patch {patch} {name}: {x.shape[0]} frames, {len(times)} dates"
        return x, times

    def __getitem__(self, index: int):
        patch = self.patch_ids[index]
        rng = (np.random.default_rng(patch) if self.deterministic
               else np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)))
        s1 = None
        if any(s != "S2" for s in self.streams):
            s1 = np.load(os.path.join(self.root, "DATA_S1", f"S1_{patch}.npy")).astype(np.float32)
        inputs = {}
        for name in self.streams:
            x, times = self.stream(patch, name, s1)
            keep = keep_mask(len(times), self.drop_rate.get(name, (0.0, 0.0)), rng)
            x, times = x[keep], times[keep]
            inputs[name] = {"x": torch.from_numpy(np.ascontiguousarray(x)), "times": torch.from_numpy(times),
                            "gdd": torch.zeros(len(times)), "valid": torch.ones(len(times), dtype=torch.bool),
                            "season": torch.tensor(0.0)}
        target = np.load(os.path.join(self.root, "ANNOTATIONS", f"TARGET_{patch}.npy"))[0].astype(np.int64)
        target[target == RAW_VOID] = IGNORE_INDEX
        target = torch.from_numpy(np.ascontiguousarray(target))
        if len(self.streams) == 1:
            return inputs[self.streams[0]], target
        return inputs, target


def build_planteur(cfg, root: str, fold: int, norm_cache: str, logger=None):
    """Build (train, val, test, island_name) datasets for LOIO fold."""
    table = read_table(root)
    island, split = loio_split(root, fold)
    missing = [p for k in split for p in split[k] if p not in table]
    if missing:
        raise ValueError(f"loio.json lists {len(missing)} patches that metadata.geojson does not have: {missing[:3]}")
    norms = {}
    if "S2" in cfg.streams:
        norms["S2"] = s2_norm(root)
    if any(s in ORBITS for s in cfg.streams):
        norms.update(s1_db_norm(root, table, norm_cache))
    if logger is not None:
        logger.info(f"PLANTEUR leave-one-island-out fold {fold}: test island {island}; S2 norm NORM_S2_patch.json, "
                    f"S1 dB norm {norm_cache}")
    drop = {s: (tuple(cfg.drop_rate) if s == "S2" else tuple(cfg.sar_drop_rate)) for s in cfg.streams}
    common = dict(root=root, table=table, streams=cfg.streams, norms=norms)
    return (PlanteurPatches(patch_ids=split["train"], drop_rate=drop, deterministic=False, **common),
            PlanteurPatches(patch_ids=split["val"], drop_rate={}, deterministic=True, **common),
            PlanteurPatches(patch_ids=split["test"], drop_rate={}, deterministic=True, **common), island)
