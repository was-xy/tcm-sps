"""Constants and cache path helpers for frozen OlmoEarth-v1.2 readout on PASTIS-R.

Expected cache layout under `paths["fm_cache"]`:
    <fm_cache>/<model>/<regime>/{tokens.f16, meta.json}
    <fm_cache>/labels.npz              (keys: patches, target, instances)
    <fm_cache>/budgets/fold<f>_seed<s>_<condition>.json
For joint S2 + S1 monthly composites (`regime="s2_s1_monthly"`), place the two
aligned modality token caches under `<model>/s2_s1_monthly_s2` and
`<model>/s2_s1_monthly_s1`.
"""

import os

FOLDS = {
    1: ([1, 2, 3], [4], [5]),
    2: ([2, 3, 4], [5], [1]),
    3: ([3, 4, 5], [1], [2]),
    4: ([4, 5, 1], [2], [3]),
    5: ([5, 1, 2], [3], [4]),
}
N_CLASSES = 19
VOID_LABEL = 19
IGNORE = -100
MODEL = "OlmoEarth-v1_2-Tiny"
REGIMES = ("s2_monthly",)
JOINT = "s2_s1_monthly"
ALL_REGIMES = REGIMES + (JOINT,)
CONDITIONS = ("full", "frac20", "frac10", "frac05", "frac01")
FRACTIONS = {"frac20": 0.20, "frac10": 0.10, "frac05": 0.05, "frac01": 0.01}
FM_FOLDS = (1, 2, 3, 4, 5)
FM_SEEDS = (1,)


def cache_dir(paths, model, regime):
    return os.path.join(paths["fm_cache"], model, regime)


def labels_path(paths):
    return os.path.join(paths["fm_cache"], "labels.npz")


def budget_path(paths, fold, seed, condition):
    return os.path.join(paths["fm_cache"], "budgets", f"fold{fold}_seed{seed}_{condition}.json")


def result_path(paths, model, regime, condition, fold, seed):
    return os.path.join(paths["results"], "fm", model, regime, condition, f"fold{fold}_seed{seed}.json")
