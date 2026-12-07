"""Generate and verify deterministic PASTIS-R label-fraction budgets for frozen FM readouts.

Usage:
    python -m fm.budgets --paths configs/paths.json
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.paths import load_paths  # noqa: E402
from fm.config import CONDITIONS, FM_FOLDS, FM_SEEDS, FOLDS, FRACTIONS, budget_path, labels_path  # noqa: E402

FRACTION_10 = 0.10


def make_budget(condition, train_patches, seed, fold):
    """Deterministic patch subset sampling matching the reported Table 3b / Table S5 protocol."""
    rng = np.random.default_rng(1000 * fold + seed)
    train_patches = sorted(int(p) for p in train_patches)
    if condition == "full":
        return {"condition": condition, "patches": train_patches, "parcels": None}
    if condition == "frac10":
        n = max(1, int(round(FRACTION_10 * len(train_patches))))
        chosen = sorted(int(p) for p in rng.choice(train_patches, size=n, replace=False))
        return {"condition": condition, "patches": chosen, "parcels": None}
    if condition in FRACTIONS:
        fraction = FRACTIONS[condition]
        own = np.random.default_rng([fold, seed, int(round(fraction * 1000))])
        n = max(1, int(round(fraction * len(train_patches))))
        chosen = sorted(int(p) for p in own.choice(train_patches, size=n, replace=False))
        return {"condition": condition, "patches": chosen, "parcels": None}
    raise ValueError(f"Unknown label condition: {condition!r}")


def patch_folds(pastis_root):
    with open(os.path.join(pastis_root, "metadata.geojson"), encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return {int(f["properties"]["ID_PATCH"]): int(f["properties"]["Fold"]) for f in features}


def ensure_labels_npz(pastis_root: str, out_path: str) -> str:
    """Create <fm_cache>/labels.npz from PASTIS-R annotations if not already present."""
    if os.path.isfile(out_path):
        return out_path
    from fm.extract import build_labels
    patches, targets, instances = build_labels(pastis_root)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = f"{out_path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, patches=patches, target=targets, instances=instances)
    os.replace(tmp, out_path)
    print(f"labels: wrote {out_path} ({len(patches)} patches)", flush=True)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default=None)
    parser.add_argument("--seeds", default=",".join(str(s) for s in FM_SEEDS))
    args = parser.parse_args(argv)
    paths = load_paths(args.paths)
    if not paths.get("fm_cache"):
        raise SystemExit("Set 'fm_cache' in configs/paths.json before running fm.budgets.")
    lbl_file = ensure_labels_npz(paths["pastis_root"], labels_path(paths))
    folds_of = patch_folds(paths["pastis_root"])
    with np.load(lbl_file, allow_pickle=False) as lbl:
        patches = [int(p) for p in lbl["patches"]]
    seeds = sorted({int(s) for s in args.seeds.split(",") if s.strip()})
    written, checked = 0, 0
    for fold in FM_FOLDS:
        train = [p for p in patches if folds_of[p] in FOLDS[fold][0]]
        for seed in seeds:
            for condition in CONDITIONS:
                budget = make_budget(condition, train, seed, fold)
                budget.update(fold=fold, seed=seed)
                path = budget_path(paths, fold, seed, condition)
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as handle:
                        old = json.load(handle)
                    if old != json.loads(json.dumps(budget)):
                        raise SystemExit(f"Budget mismatch in existing file: {path}")
                    checked += 1
                else:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as handle:
                        json.dump(budget, handle)
                    written += 1
    print(f"budgets: {checked} verified, {written} written (seeds={seeds})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
