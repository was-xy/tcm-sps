"""Dataset split builders for PASTIS-R, SODAS, and PLANTEUR, plus S2 dropout evaluation."""

import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch

from data.norm import PASTIS_S1_BANDS, PASTIS_S2_BANDS, read_norm
from data.pastis import IGNORE_INDEX, PastisPatches
from data.pastis_meta import PASTIS_GDD_RANGE, read_patch_table
from data.retention import retention_mask
from utils.runtime import FOLD_SEQUENCE

BANDS = {"S2": PASTIS_S2_BANDS, "S1A": PASTIS_S1_BANDS, "S1D": PASTIS_S1_BANDS}


@dataclass
class Splits:
    train: object
    val: object
    test: object
    info: Dict


def fold_norm(modality: str, norm_file: str, fold: int):
    train_folds = FOLD_SEQUENCE[fold][0]
    mean, std = read_norm(norm_file, folds=train_folds, bands=BANDS[modality])
    if len(mean) != len(BANDS[modality]):
        raise ValueError(f"{norm_file}: {len(mean)} channels, {modality} has {len(BANDS[modality])}")
    return mean, std


def _drop(cfg, stream, split):
    """Per-stream temporal dropout rates during train and (if enabled) validation."""
    if split == "train" or (split == "val" and cfg.drop_on_val):
        if cfg.multi_stream and stream != "S2":
            return tuple(cfg.sar_drop_rate)
        return tuple(cfg.drop_rate)
    return (0.0, 0.0)


def label_subset(patch_ids, fraction: float, fold: int):
    """Fixed per-fold training subset for low-label experiments (shared across models)."""
    ids = sorted(int(p) for p in patch_ids)
    if fraction >= 1.0:
        return ids
    rng = np.random.default_rng(1000 + fold)
    count = max(1, int(round(fraction * len(ids))))
    return sorted(rng.permutation(ids)[:count].tolist())


class MultiStreamPatches(torch.utils.data.Dataset):
    """Wraps aligned single-stream datasets into ({stream: inputs}, target)."""

    def __init__(self, datasets: Dict[str, object]):
        self.datasets = datasets
        ids = [list(d.patch_ids) for d in datasets.values()]
        if not all(i == ids[0] for i in ids):
            raise ValueError("All streams must expose identical patch_ids order")
        self.patch_ids = ids[0]

    def __len__(self) -> int:
        return len(self.patch_ids)

    def __getitem__(self, index: int):
        inputs, target = {}, None
        for name, dataset in self.datasets.items():
            inputs[name], target = dataset[index]
        return inputs, target


def build_splits(cfg, data_root: str, fold: int, norms: Dict[str, str], logger=None) -> Splits:
    """Build official PASTIS-R 5-fold train / val / test splits with training-fold norm."""
    table = read_patch_table(data_root)
    train_folds, val_folds, test_folds = FOLD_SEQUENCE[fold]
    stats = {s: fold_norm(s, norms[s], fold) for s in cfg.streams}
    if logger is not None:
        for s in cfg.streams:
            logger.info(f"normalisation {s}: {norms[s]} (training folds {list(train_folds)})")

    def split(stream, folds, name):
        return PastisPatches(
            root=data_root, folds=folds, table=table, norm=stats[stream],
            modality=stream, drop_rate=_drop(cfg, stream, name), deterministic=name != "train",
        )

    info = dict(
        num_classes=cfg.num_classes, in_channels=len(stats[cfg.modality][0]),
        gdd_range=PASTIS_GDD_RANGE, ignore_index=IGNORE_INDEX,
        streams={s: len(stats[s][0]) for s in cfg.streams},
    )
    sets = {}
    for name, folds in (("train", train_folds), ("val", val_folds), ("test", test_folds)):
        per_stream = {s: split(s, folds, name) for s in cfg.streams}
        if name == "train" and cfg.train_fraction < 1.0:
            subset = label_subset(per_stream[cfg.modality].patch_ids, cfg.train_fraction, fold)
            for dataset in per_stream.values():
                dataset.patch_ids = list(subset)
            if logger is not None:
                logger.info(f"few labels: {len(subset)} training patches ({cfg.train_fraction:.0%})")
        sets[name] = per_stream[cfg.modality] if not cfg.multi_stream else MultiStreamPatches(per_stream)
    info["image_size"] = image_size(sets["test"])
    return Splits(train=sets["train"], val=sets["val"], test=sets["test"], info=info)


def image_size(dataset) -> int:
    """Spatial patch side length in pixels (PASTIS-R / PLANTEUR: 128, SODAS: 64)."""
    _, target = dataset[0]
    return int(target.shape[-1])


def build_cross_domain(cfg, paths, logger=None, fold: int = 1) -> Splits:
    """Build PLANTEUR (leave-one-island-out) or SODAS (2017-2020 -> 2021) splits."""
    where = ""
    if cfg.dataset == "planteur":
        from data.planteur import CHANNELS, IGNORE_INDEX as IGN, NORM_S1_FILE, build_planteur
        cache = paths.get("planteur_norm") or os.path.join(paths["analysis"], NORM_S1_FILE)
        train, val, test, where = build_planteur(cfg, paths["planteur_root"], fold, cache, logger=logger)
    elif cfg.dataset == "sodas":
        from data.sodas import CHANNELS, IGNORE_INDEX as IGN, build_sodas
        split_file = paths.get("sodas_split", "split_4yr_2017-2020_test2021.json")
        train, val, test = build_sodas(cfg, paths["sodas_root"], split_file)
        where = "2021"
    else:
        raise ValueError(f"Unsupported cross-domain dataset: {cfg.dataset!r}")
    if logger is not None:
        logger.info(
            f"{cfg.dataset} {where}: train {len(train)}, val {0 if val is None else len(val)}, "
            f"test {len(test)}"
        )
    info = dict(
        num_classes=cfg.num_classes, in_channels=CHANNELS[cfg.modality],
        gdd_range=PASTIS_GDD_RANGE, ignore_index=IGN,
        streams={s: CHANNELS[s] for s in cfg.streams},
        image_size=image_size(test), domain=where,
    )
    return Splits(train=train, val=val, test=test, info=info)


class RetentionPatches(PastisPatches):
    """Test-fold PASTIS-R dataset retaining a deterministic fraction of observations."""

    def __init__(self, *args, keep: float = 1.0, removal: str = "random", **kwargs):
        super().__init__(*args, drop_rate=(0.0, 0.0), deterministic=True, **kwargs)
        self.keep, self.removal = float(keep), removal
        self.level_key = int(round(self.keep * 1000))

    def __getitem__(self, index: int):
        patch = self.patch_ids[index]
        images, times, target = self.load(patch)
        keep = retention_mask(len(times), self.keep, self.removal, patch, self.level_key)
        return self.pack(images[keep], times[keep], target)


def retention_split(cfg, data_root: str, fold: int, norms: Dict[str, str], keep: float, removal: str, table=None):
    """Test fold with S2 subsampled according to `keep`/`removal` and all SAR retained."""
    table = table or read_patch_table(data_root)
    folds = FOLD_SEQUENCE[fold][2]
    per_stream = {}
    for s in cfg.streams:
        norm = fold_norm(s, norms[s], fold)
        if s == "S2":
            per_stream[s] = RetentionPatches(
                root=data_root, folds=folds, table=table, norm=norm,
                modality=s, keep=keep, removal=removal,
            )
        else:
            per_stream[s] = PastisPatches(
                root=data_root, folds=folds, table=table, norm=norm,
                modality=s, drop_rate=(0.0, 0.0), deterministic=True,
            )
    return per_stream[cfg.modality] if not cfg.multi_stream else MultiStreamPatches(per_stream)
