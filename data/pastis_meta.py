"""Patch metadata of PASTIS / PASTIS-R (metadata.geojson), read with json."""

import json
import os
from typing import Dict

import numpy as np

PASTIS_SEASON_YEAR = 2019          # crops of the 2019 declarations (Sep 2018 - Nov 2019)
PASTIS_GDD_RANGE = (-1400.0, 4200.0)   # rough GDD span, initialises the thermal anchors
PASTIS_GRID_SPAN = (-122.0, 334.0)     # 1 Sep 2018 .. 30 Nov 2019 in season days (CropNet)
# Missing acquisitions are stored as frames filled with -10000 (every pixel and
# band of the frame, in PASTIS-R patches and pixel sets alike: about 0.5 % of
# the S2 frames, in one parcel out of five).  They are not observations and
# are removed before anything else.
PASTIS_FILL_VALUE = -10000


def observed_frames(array: np.ndarray) -> np.ndarray:
    """(T,) mask of the frames of a (T, C, ...) array that are not fill frames."""
    flat = array.reshape(array.shape[0], -1)
    return ~(flat == PASTIS_FILL_VALUE).all(axis=1)


def read_patch_table(root: str) -> Dict:
    """{"fold": {patch: fold}, "dates": {modality: {patch: [yyyymmdd, ...]}},
    "tile": {patch: S2 tile}} (tile "T0" when the metadata has no TILE field).

    Dates keep the storage order of the arrays (keys "0", "1", ... of the
    metadata), which is chronological in PASTIS.
    """
    with open(os.path.join(root, "metadata.geojson")) as handle:
        features = json.load(handle)["features"]
    folds, dates, tiles = {}, {}, {}
    for feature in features:
        props = feature["properties"]
        patch = int(props["ID_PATCH"])
        folds[patch] = int(props["Fold"])
        tiles[patch] = str(props.get("TILE", "T0"))
        for key, value in props.items():
            if not key.startswith("dates-") or value is None:
                continue
            if isinstance(value, str):
                value = json.loads(value)
            stamps = [value[k] for k in sorted(value, key=int)]
            dates.setdefault(key[len("dates-"):], {})[patch] = stamps
    return {"fold": folds, "dates": dates, "tile": tiles}


def load_gdd_table(path: str) -> Dict[int, Dict[str, float]]:
    """JSON {patch_id: {yyyymmdd: gdd}} mapping each date string to thermal time."""
    with open(path) as handle:
        table = json.load(handle)
    return {int(k): {str(d): float(g) for d, g in v.items()} for k, v in table.items()}
