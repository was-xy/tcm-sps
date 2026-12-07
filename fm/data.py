"""Datasets over cached frozen foundation-model patch tokens."""

import json
import os

import numpy as np
import torch
import torch.utils.data as tdata

from fm.config import IGNORE, VOID_LABEL


class TokenCache:
    """Read-only view of one cache folder (<cache_root>/<model>/<regime>)."""

    def __init__(self, folder):
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as handle:
            meta = json.load(handle)
        if not meta.get("complete"):
            raise SystemExit(f"[fm] the token cache {folder} is incomplete; regenerate before training")
        self.layout, self.done = meta["layout"], meta["done"]
        lay = self.layout
        self.n_tokens, self.dim, self.grid = lay["n_tokens"], lay["dim"], tuple(lay["grid"])
        self.patch_size = lay["patch_size"]
        self.tokens = np.memmap(os.path.join(folder, "tokens.f16"), dtype=np.float16, mode="r",
                                shape=(lay["frames"], self.n_tokens, self.dim))
        self.location = None
        if lay.get("has_location"):
            self.location = np.memmap(os.path.join(folder, "location.f16"), dtype=np.float16, mode="r",
                                      shape=(len(lay["patches"]), self.n_tokens, self.dim))
        self.index = {int(p): i for i, p in enumerate(lay["patches"])}

    def frames(self, patch):
        entry = self.done[str(patch)]
        return self.tokens[entry["offset"]:entry["offset"] + entry["length"]], np.asarray(entry["times"], np.int64)


class PatchSet(tdata.Dataset):
    """Samples of a list of patches: tokens (T, N, D) float16, times (T, 2), target (H, W) int64 with IGNORE on
    void and on the pixels outside the label budget, location (N, D) when requested."""

    def __init__(self, cache, labels, patches, budget=None, with_location=False, void=VOID_LABEL):
        self.cache, self.patches = cache, [int(p) for p in patches]
        self.void = void                       # PASTIS-R void label: 19
        self.labels = labels
        self.label_index = {int(p): i for i, p in enumerate(labels["patches"])}
        self.parcels = None
        if budget is not None and budget.get("parcels"):
            self.parcels = {int(k): np.asarray(v, np.int64) for k, v in budget["parcels"].items()}
        self.with_location = with_location

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, i):
        patch = self.patches[i]
        feats, times = self.cache.frames(patch)
        j = self.label_index[patch]
        target = self.labels["target"][j].astype(np.int64)
        keep = target != self.void
        if self.parcels is not None:
            inst = self.labels["instances"][j]
            keep &= np.isin(inst, self.parcels.get(patch, np.zeros(0, np.int64))) | (target == 0)
        target = np.where(keep, target, IGNORE)
        sample = {"feats": torch.from_numpy(np.array(feats)), "times": torch.from_numpy(times),
                  "target": torch.from_numpy(target), "patch": patch}
        if self.with_location:
            sample["location"] = torch.from_numpy(np.array(self.cache.location[self.cache.index[patch]]))
        return sample


class PairSet(PatchSet):
    """Two-modality samples for the fusion read-outs: the PatchSet sample of the Sentinel-2 cache (feats, times,
    target, ...) plus feats1 (T1, N, D1) and times1 (T1, 2) of the Sentinel-1 cache, same patch, same target."""

    def __init__(self, cache, cache1, labels, patches, budget=None):
        super().__init__(cache, labels, patches, budget, with_location=False)
        if cache1.grid != cache.grid:
            raise SystemExit(f"[fm] the two caches have different token grids {cache.grid} / {cache1.grid}")
        self.cache1 = cache1

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        feats1, times1 = self.cache1.frames(sample["patch"])
        sample["feats1"], sample["times1"] = torch.from_numpy(np.array(feats1)), torch.from_numpy(times1)
        return sample


class JointSet(PatchSet):
    """Joint S2 + S1 monthly composite token cache: aligns two per-modality caches by date and
    concatenates channels into feats (T, N, D2 + D1); missing modality dates are zero-filled."""

    def __init__(self, cache, cache1, labels, patches, budget=None):
        super().__init__(cache, labels, patches, budget, with_location=False)
        if cache1.grid != cache.grid:
            raise SystemExit(f"[fm] the two caches have different token grids {cache.grid} / {cache1.grid}")
        self.cache1 = cache1

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        feats1, times1 = self.cache1.frames(sample["patch"])
        times0 = sample["times"].numpy()
        keys = sorted({tuple(t) for t in times0.tolist()} | {tuple(t) for t in times1.tolist()})
        where = {k: j for j, k in enumerate(keys)}
        n, d0, d1 = feats1.shape[1], sample["feats"].shape[2], feats1.shape[2]
        out = torch.zeros(len(keys), n, d0 + d1, dtype=torch.float16)
        for j, t in enumerate(times0.tolist()):
            out[where[tuple(t)], :, :d0] = sample["feats"][j]
        for j, t in enumerate(times1.tolist()):
            out[where[tuple(t)], :, d0:] = torch.from_numpy(np.array(feats1[j]))
        sample["feats"], sample["times"] = out, torch.tensor(keys, dtype=torch.long).reshape(-1, 2)
        return sample


def pad_time(samples, feats_key, times_key):
    """Pads time with zeros (valid = False) up to the longest series of the batch."""
    t_max = max(s[feats_key].shape[0] for s in samples)
    b = len(samples)
    n, d = samples[0][feats_key].shape[1:]
    feats = torch.zeros(b, t_max, n, d, dtype=torch.float16)
    times = torch.zeros(b, t_max, 2, dtype=torch.long)
    times[..., 1] = 1
    valid = torch.zeros(b, t_max, dtype=torch.bool)
    for i, s in enumerate(samples):
        t = s[feats_key].shape[0]
        feats[i, :t], times[i, :t], valid[i, :t] = s[feats_key], s[times_key], True
    return feats, times, valid


def collate(samples):
    """Batch of PatchSet / PairSet samples; every modality padded in time separately (valid / valid1 masks)."""
    feats, times, valid = pad_time(samples, "feats", "times")
    out = {"feats": feats, "times": times, "valid": valid, "target": torch.stack([s["target"] for s in samples]),
           "patch": torch.tensor([s["patch"] for s in samples])}
    if "location" in samples[0]:
        out["location"] = torch.stack([s["location"] for s in samples])
    if "feats1" in samples[0]:
        out["feats1"], out["times1"], out["valid1"] = pad_time(samples, "feats1", "times1")
    return out


def load_labels(path):
    data = np.load(path)
    return {"patches": data["patches"], "target": data["target"], "instances": data["instances"]}
