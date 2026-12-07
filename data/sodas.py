"""SODAS cross-year dataset (Seville; 2017-2020 train/val, 2021 test) in multi-stream format.

    <root>/metadata.json                         {"samples": [{"id_patch", "year", ...}]}
    <root>/split_4yr_2017-2020_test2021.json     train_keys / val_keys / test_keys = [[id, year], ...], norm_tag
    <root>/NORM_<stream>_<norm_tag>.json         {"mean": [...], "std": [...]}
    <root>/DATA_<stream>/<stream>_<id>_<year>.npy (T, C, 64, 64); S2 (5), S1 (3), S1coh (2)
    <root>/DATES/dates_<id>_<year>.json          {stream: [doy, ...]}
    <root>/ANNOTATIONS/TARGET_<id>_<year>.npy    0..18 crops/fallow, -100 non-crop -> class 19 ("other")

All three streams are kept separate. Dates use times = [0, doy] and season = 0 (per-sample year).
Frame dropout applies only during training (S2 40%, SAR 20%); val and test retain full sequences.
"""

import json
import os
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.utils.data as tdata

from data.sampling import keep_mask

OTHER_CLASS = 19
RAW_NO_CROP = -100
IGNORE_INDEX = -100
STREAMS = ("S2", "S1", "S1coh")
CHANNELS = {"S2": 5, "S1": 3, "S1coh": 2}


DEFAULT_SPLIT = "split_4yr_2017-2020_test2021.json"


def resolve_split_path(root: str, split_file: str) -> str:
    expanded = os.path.expanduser(split_file or DEFAULT_SPLIT)
    return expanded if os.path.isabs(expanded) else os.path.join(root, expanded)


def load_split(root: str, split_file: str) -> dict:
    path = resolve_split_path(root, split_file)
    with open(path, encoding="utf-8") as handle:
        split = json.load(handle)
    for name in ("train_keys", "val_keys", "test_keys"):
        split[name] = [(int(p), int(y)) for p, y in split[name]]
    return split


class SODASPatches(tdata.Dataset):
    def __init__(self, root: str, streams: Sequence[str], keys, norm_tag: str,
                 drop_rate: Dict[str, Tuple[float, float]], deterministic: bool):
        super().__init__()
        self.root, self.streams = root, tuple(streams)
        with open(os.path.join(root, "metadata.json")) as handle:
            metadata = json.load(handle)
        wanted = set((int(p), int(y)) for p, y in keys)
        self.keys = [(int(r["id_patch"]), int(r["year"])) for r in metadata["samples"]
                     if (int(r["id_patch"]), int(r["year"])) in wanted]          # preserve metadata order
        missing = wanted - set(self.keys)
        if missing:
            raise ValueError(f"{len(missing)} split keys are not in metadata.json, e.g. {sorted(missing)[:3]}")
        self.patch_ids = list(range(len(self.keys)))
        self.drop_rate, self.deterministic = dict(drop_rate), deterministic
        self.norm = {}
        for s in self.streams:
            with open(os.path.join(root, f"NORM_{s}_{norm_tag}.json")) as handle:
                values = json.load(handle)
            self.norm[s] = (np.asarray(values["mean"], np.float32), np.asarray(values["std"], np.float32))

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int):
        patch, year = self.keys[index]
        rng = (np.random.default_rng(index) if self.deterministic
               else np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)))
        with open(os.path.join(self.root, "DATES", f"dates_{patch}_{year}.json")) as handle:
            doy = json.load(handle)
        inputs = {}
        for s in self.streams:
            x = np.load(os.path.join(self.root, f"DATA_{s}", f"{s}_{patch}_{year}.npy")).astype(np.float32)
            days = np.asarray(doy[s], dtype=np.float32)
            assert x.shape[0] == len(days), f"{patch} {year} {s}: {x.shape[0]} frames, {len(days)} dates"
            order = np.argsort(days, kind="stable")
            x, days = x[order], days[order]
            keep = keep_mask(len(days), self.drop_rate.get(s, (0.0, 0.0)), rng)
            x, days = x[keep], days[keep]
            mean, std = self.norm[s]
            x = (x - mean[None, :, None, None]) / std[None, :, None, None]
            times = np.stack([np.zeros_like(days), days], axis=1).astype(np.float32)
            inputs[s] = {"x": torch.from_numpy(np.ascontiguousarray(x)), "times": torch.from_numpy(times),
                         "gdd": torch.zeros(len(days)), "valid": torch.ones(len(days), dtype=torch.bool),
                         "season": torch.tensor(0.0)}
        target = np.load(os.path.join(self.root, "ANNOTATIONS", f"TARGET_{patch}_{year}.npy")).astype(np.int64)
        target[target == RAW_NO_CROP] = OTHER_CLASS
        target = torch.from_numpy(np.ascontiguousarray(target.reshape(target.shape[-2:])))
        if len(self.streams) == 1:
            return inputs[self.streams[0]], target
        return inputs, target


def build_sodas(cfg, root: str, split_file: str):
    split = load_split(root, split_file)
    drop = {s: (tuple(cfg.drop_rate) if s == "S2" else tuple(cfg.sar_drop_rate)) for s in cfg.streams}
    common = dict(root=root, streams=cfg.streams, norm_tag=split["norm_tag"])
    return (SODASPatches(keys=split["train_keys"], drop_rate=drop, deterministic=False, **common),
            SODASPatches(keys=split["val_keys"], drop_rate={}, deterministic=True, **common),
            SODASPatches(keys=split["test_keys"], drop_rate={}, deterministic=True, **common))
