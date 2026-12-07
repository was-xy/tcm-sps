"""Temporal dropout and pixel sampling."""

from typing import Tuple

import numpy as np


def keep_mask(length: int, rate_range: Tuple[float, float], rng) -> np.ndarray:
    """Drop a fraction of the acquisitions, keeping at least two.

    The fraction is drawn uniformly in `rate_range` (Exchanger: (0.2, 0.4));
    a degenerate range (0.4, 0.4) is the fixed rate of the PASTIS-R pipeline.
    """
    low, high = rate_range
    if high <= 0 or length <= 2:
        return np.ones(length, dtype=bool)
    rate = low if low == high else rng.uniform(low, high)
    n_keep = max(2, int(length * (1 - rate)))
    mask = np.zeros(length, dtype=bool)
    mask[np.sort(rng.choice(length, size=n_keep, replace=False))] = True
    return mask


def sample_pixels(pixels: np.ndarray, n: int, mode: str, rng):
    """(T, C, N) parcel pixels -> (T, C, n) pixels and a (n,) validity mask.

    random  n pixels without replacement; smaller parcels repeat their last
            pixel and mark the copies invalid (pastis-benchmark loader)
    bins    Exchanger: n pseudo-pixels, each the mean of N // n random pixels
    """
    t, c, total = pixels.shape
    if mode == "bins":
        size = total // n if total >= n else 1
        index = rng.choice(total, size=size * n, replace=total < size * n)
        out = pixels[:, :, index].reshape(t, c, n, size).mean(axis=-1)
        return out.astype(np.float32), np.ones(n, dtype=bool)
    if total == 0:
        mask = np.zeros(n, dtype=bool)
        mask[0] = True
        return np.zeros((t, c, n), dtype=np.float32), mask
    if total >= n:
        index = rng.choice(total, size=n, replace=False)
        return pixels[:, :, index], np.ones(n, dtype=bool)
    pad = np.repeat(pixels[:, :, -1:], n - total, axis=2)
    mask = np.concatenate([np.ones(total, dtype=bool), np.zeros(n - total, dtype=bool)])
    return np.concatenate([pixels, pad], axis=2), mask
