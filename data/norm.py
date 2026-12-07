"""Channel normalisation statistics.

Three JSON layouts are read:

    {"mean": [...], "std": [...]}                              one fixed set
    {"Fold_1": {"mean": [...], "std": [...], "count": n}, ...} per-fold statistics
    {"format": "band_stats", "products": {                     statistics per band
        "S2_L2A": {"B2": {"mean": m, "std": s, ...}, ...},     (per-band statistics file)
        ...}}

Per fold: the statistics of the *training* folds are pooled and used for every
split (train, val, test) of that fold, for classification and segmentation
alike, so the front-end defines its input convention once.  With a `count`
(per-fold exact counts) the folds are pooled exactly, without it (official
PASTIS files) the means and standard deviations are averaged.

Band layout: the product is chosen with `path#PRODUCT` and the bands by name,
in the channel order of the dataset (e.g. PASTIS_S2_BANDS), so that any subset
or order of bands can be taken from one fixed file.
"""

import json
import os
from typing import Optional, Sequence, Tuple

import numpy as np

# Channel order of the PASTIS / PASTIS-R arrays.  S1: sigma0 VV and VH in dB and
# their ratio in dB (VV - VH), as checked on the data (corr(VV - VH, ch2) = 1).
PASTIS_S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
PASTIS_S1_BANDS = ("VV", "VH", "VV_VH")


def _pool(entries) -> Tuple[np.ndarray, np.ndarray]:
    means = np.stack([np.asarray(e["mean"], np.float64) for e in entries])
    stds = np.stack([np.asarray(e["std"], np.float64) for e in entries])
    if all("count" in e for e in entries):
        counts = np.asarray([float(e["count"]) for e in entries])[:, None]
        mean = (counts * means).sum(0) / counts.sum()
        second = (counts * (stds ** 2 + means ** 2)).sum(0) / counts.sum()
        return mean, np.sqrt(np.maximum(second - mean ** 2, 1e-12))
    return means.mean(axis=0), stds.mean(axis=0)


def read_norm(path: str, folds: Optional[Sequence[int]] = None,
              bands: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    path, _, product = str(path).partition("#")
    with open(path) as handle:
        values = json.load(handle)
    if values.get("format") == "band_stats":
        if not product or product not in values["products"]:
            raise KeyError(f"{path}: choose a product with '{path}#<name>', "
                           f"available: {sorted(values['products'])}")
        if bands is None:
            raise ValueError("a band-statistics file needs the band names of the dataset")
        table = values["products"][product]
        missing = [b for b in bands if b not in table]
        if missing:
            raise KeyError(f"{path}#{product} has no statistics for bands {missing}")
        mean = np.array([table[b]["mean"] for b in bands])
        std = np.array([table[b]["std"] for b in bands])
    elif "mean" in values:
        mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
    else:
        keys = [f"Fold_{f}" for f in folds] if folds is not None else sorted(
            k for k in values if k.startswith("Fold_"))
        mean, std = _pool([values[k] for k in keys])
    return np.asarray(mean, np.float32), np.asarray(std, np.float32)


def write_norm(path: str, mean, std) -> None:
    """Through a temporary file: a concurrent job never reads a half-written cache."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as handle:
        json.dump({"mean": [float(v) for v in mean], "std": [float(v) for v in std]}, handle, indent=2)
    os.replace(tmp, path)
