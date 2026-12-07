"""PASTIS-R single-stream semantic segmentation dataset (S2 / S1A / S1D).

Each sample yields:
    inputs = {x: (T, C, H, W), times: (T, 2) = [year - ref_year, doy], gdd: (T,) zeros, valid: (T,) True, season: ()}
    target = (H, W), classes 0..18, void (19) -> IGNORE_INDEX

Normalization uses the provided training-fold statistics across all splits.
Frame dropout (drop_rate) is applied to train/val when configured; test keeps all valid frames.
Padded fill frames (-10000; see data/pastis_meta.py) are removed across all splits.
"""

import os
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.utils.data as tdata

from data.calendar import date_times
from data.pastis_meta import PASTIS_SEASON_YEAR, observed_frames
from data.sampling import keep_mask

VOID_LABEL = 19
IGNORE_INDEX = -100


class PastisPatches(tdata.Dataset):
    def __init__(self, root: str, folds: Sequence[int], table: Dict, norm: Tuple[np.ndarray, np.ndarray],
                 modality: str = "S2", drop_rate: Tuple[float, float] = (0.0, 0.0), deterministic: bool = False,
                 season_year: int = PASTIS_SEASON_YEAR, reference_year: int = PASTIS_SEASON_YEAR):
        super().__init__()
        self.root = root
        self.modality = modality
        self.mean, self.std = norm
        self.drop_rate = tuple(drop_rate)
        self.deterministic = deterministic
        self.season = float(season_year - reference_year)
        self.reference_year = reference_year
        self.patch_ids = sorted(p for p, f in table["fold"].items() if f in set(folds))
        self.dates = table["dates"][modality]

    def __len__(self) -> int:
        return len(self.patch_ids)

    def load(self, patch: int):
        """Return (images (T, C, H, W) float32 unnormalized without fill frames, times (T, 2), target (H, W))."""
        path = os.path.join(self.root, f"DATA_{self.modality}", f"{self.modality}_{patch}.npy")
        images = np.load(path).astype(np.float32)
        times = date_times(self.dates[patch], self.reference_year)
        target = np.load(os.path.join(self.root, "ANNOTATIONS", f"TARGET_{patch}.npy"))[0].astype(np.int64)
        target[target == VOID_LABEL] = IGNORE_INDEX
        observed = observed_frames(images)
        return images[observed], times[observed], target

    def pack(self, images, times, target):
        images = (images - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        inputs = {
            "x": torch.from_numpy(np.ascontiguousarray(images)),
            "times": torch.from_numpy(times),
            "gdd": torch.zeros(len(times)),
            "valid": torch.ones(len(times), dtype=torch.bool),
            "season": torch.tensor(self.season),
        }
        return inputs, torch.from_numpy(np.ascontiguousarray(target))

    def __getitem__(self, index: int):
        patch = self.patch_ids[index]
        # Seed deterministically per patch for val/test, or draw from global NumPy RNG for training
        rng = (np.random.default_rng(patch) if self.deterministic
               else np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)))
        images, times, target = self.load(patch)
        keep = keep_mask(len(times), self.drop_rate, rng)
        return self.pack(images[keep], times[keep], target)
