"""Test-time removal of acquisitions (no torch, so the reports can reproduce the masks)."""

import numpy as np


def retention_mask(length: int, keep: float, removal: str, patch: int, level_key: int) -> np.ndarray:
    """(T,) bool mask of the kept acquisitions; identical for every model (seeded by patch and level)."""
    if keep >= 1.0 or length <= 2:
        return np.ones(length, dtype=bool)
    rng = np.random.default_rng([int(patch), int(level_key), 0 if removal == "random" else 1])
    mask = np.zeros(length, dtype=bool)
    if removal == "random":
        n_keep = max(2, int(length * keep))
        mask[np.sort(rng.choice(length, size=n_keep, replace=False))] = True
        return mask
    if removal == "block":
        n_drop = min(length - 2, int(length * (1.0 - keep)))
        start = int(rng.integers(0, length - n_drop + 1))
        mask[:] = True
        mask[start:start + n_drop] = False
        return mask
    raise ValueError(removal)
