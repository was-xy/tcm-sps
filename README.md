# What to Summarize and Where: Front-End Statistical Compression for Resource-Constrained Multi-Modal Crop Mapping

Official code and representative PASTIS-R checkpoints for **TCM + SPS**, a compact front-end combining per-pixel seasonal **Temporal Compression Module (TCM)**, window-wise linear fusion, and vector-free **Soft-Parcel Statistics (SPS)** for asynchronous multi-modal satellite image time series.

*Status: Manuscript under submission (publication details marked `TBD`).*

## 1. Repository Layout

```text
tcm-sps/
├── train.py                  # Unified end-to-end training entry point (45 configs)
├── configs/
│   ├── experiments.py        # Registered experiments mapped 1:1 to paper tables
│   ├── norm/pastis/          # Precomputed per-fold PASTIS-R channel stats (excl. -10000 fill frames)
│   ├── paths.py              # Local path loader ($TCM_SPS_PATHS or configs/paths.json)
│   └── paths.example.json    # Template dataset/output path configuration
├── data/                     # PASTIS-R, SODAS, PLANTEUR datasets, collation, dropout
├── models/                   # TCM, SPS, PixelStem, fusion baselines, 4 backbones, Triton kernels
├── fm/                       # Frozen OlmoEarth-v1.2 cache extractor, label budgets, readouts (F0–F5)
├── tools/
│   ├── evaluate.py           # PASTIS-R full and test-time optical dropout evaluation
│   ├── measure_cost.py       # Parameter, GFLOPs, latency, and peak memory profiling
│   ├── smoke_test.py         # Synthetic CPU/GPU forward check and checkpoint load test
│   ├── sodas_data.py         # SODAS NetCDF-to-patch conversion and fingerprint verification
│   └── sodas_subsets.py      # SODAS 2021 train-grid vs. held-out-grid evaluation (Table S7 / Fig. S3b)
├── utils/                    # Training engine, losses, metrics, schedulers, fold summaries
├── checkpoints/              # Full-precision seed-1 test metrics, summary.json, SHA256SUMS (4 sets)
├── logs/                     # Sanitized seed-1 training logs (4 sets x 5 folds) and SHA256SUMS
├── requirements.txt          # Minimal direct dependencies
├── LICENSE                   # Apache-2.0 (code and released self-trained checkpoints)
└── THIRD_PARTY_NOTICES       # Upstream licenses and commit SHAs (utae-paps, DeepSatModels)
```

## 2. Environment

Tested with Python 3.9–3.12 across PyTorch 2.4.1 + Triton 3.0.0 (CUDA), PyTorch 2.8.0 + Triton 3.4.0 (CUDA 12.8), and PyTorch 2.15.0 (CPU); minimum requirements in `requirements.txt` are `torch>=2.4`, `numpy>=1.24`, and `triton>=3.0; sys_platform == "linux"`.

```bash
git clone https://github.com/was-xy/tcm-sps.git
cd tcm-sps
pip install -r requirements.txt
```

- On Linux CUDA GPUs, TCM and SPS automatically use fused Triton kernels (mathematically equivalent to the reference PyTorch paths); pass `--allow_slow` to `train.py`, `tools.evaluate`, or `tools.sodas_subsets` when Triton is unavailable (`tools.measure_cost` requires Triton on CUDA for timing).
- Paper compute-cost benchmarks (epoch time, inference latency, and peak GPU memory) were profiled in FP32 on one NVIDIA RTX A6000 (48 GB). S2-centered cross-attention and TSViT train in FP16 mixed precision; all other models train in FP32.
- Optional extras (only for specific standalone scripts): `netCDF4>=1.6` and `scipy>=1.10` (for `tools/sodas_data.py`), and `olmoearth-pretrain-minimal==0.1.5` together with `einops` (for `fm/extract.py`; requires Python >= 3.11 and PyTorch >= 2.7).

## 3. Datasets and Frozen Foundation Model

No raw datasets or external pretrained weights are redistributed in this repository. Obtain them directly from their official sources under their respective licenses, then configure paths (leave unused optional roots as `""` and verify with `python -m configs.paths`):

```bash
cp configs/paths.example.json configs/paths.json
```

| Asset | Source & License | Protocol & Normalization Notes |
|---|---|---|
| **PASTIS-R** | Garnot et al. (2022), `10.1016/j.isprsjprs.2022.03.012`; [Zenodo `10.5281/zenodo.5735646`](https://doi.org/10.5281/zenodo.5735646), `CC-BY-4.0` | Official 5-fold CV (2,433 patches, 128×128, 19 classes, void=19). Precomputed per-fold channel stats (excluding `-10000` fill frames) are included in `configs/norm/pastis/NORM_PARCEL_{S2,S1A,S1D}_clean.json` and pooled over each fold's 3 training folds (`data/norm.py`). |
| **SODAS** | Villarroya-Carpio et al. (2026), [`10.1038/s41597-026-07419-5`](https://doi.org/10.1038/s41597-026-07419-5), `CC-BY-4.0` | 2017–2020 split 80:20 by spatial grid, 2021 test (540 patches, 64×64, 20 classes). Convert `Dataset_2017-21.nc` with `python -m tools.sodas_data prepare --src ... --reference sodas_reference.zip --dst ...` (`sodas_reference.zip` is distributed via [GitHub Releases](https://github.com/was-xy/tcm-sps/releases) with `SHA256SUMS`; contains split indices, train-split normalization stats, class names, and array checksums—no raw imagery). |
| **PLANTEUR** | Wolters et al. (2026), [`10.48550/arXiv.2611.05223`](https://doi.org/10.48550/arXiv.2611.05223); [allenai/planteur-benchmark](https://github.com/allenai/planteur-benchmark), dataset `ODC-BY` / code `MIT` | Official LOIO `splits/loio.json` (8 classes, void=255; Saint-Martin always in train). Uses official `NORM_S2_patch.json` (not redistributed; SHA-256 `8b7a4452ac746d6233b8fc33037ecd651b248f4a5faa860665a674f182ccce67`) and deterministic 300-patch S1 dB stats (`planteur_norm_S1dB.json`, auto-generated by `data/planteur.py`, SHA-256 `d30142db4df03021dba912b5527f3a38c1494ec0f96524140fa5a39e6e1e0acc`). |
| **OlmoEarth-v1.2** | Herzog et al. (2025), `arXiv:2511.13655`; Tseng et al. (2026), `arXiv:2605.20804`; [Hugging Face `allenai/OlmoEarth-v1_2-{Tiny,Base}`](https://huggingface.co/allenai/OlmoEarth-v1_2-Base), `OlmoEarth Artifact License` | Place downloaded `{config.json,weights.pth}` under `<fm_weights>/<model>/`. Build `labels.npz` and monthly token caches (`s2_monthly`, joint `s2_s1_monthly_{s2,s1}`) via `python -m fm.extract` (uses external `olmoearth-pretrain-minimal==0.1.5`, `Apache-2.0`), then `python -m fm.budgets`. |

## 4. Released Checkpoints and Logs

Binary checkpoints (`*.pth.tar`) are hosted on [GitHub Releases](https://github.com/was-xy/tcm-sps/releases) as four symmetric 5-fold PASTIS-R `seed 1` archives (20 checkpoints total) plus outer `SHA256SUMS`. Every checkpoint directory name matches its registered config in `configs/experiments.py`. Each `model.pth.tar` stores only `state_dict` (pure CPU tensors), `epoch` (0-based), and `val_score`, serialized with `pickle_protocol=2` and verified with `weights_only=True` and `strict=True`. Training commands for all 45 paper experiments appear in Section 6 (`python train.py --list`).

| Experiment | Modality | Active Params | GFLOPs | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± SD (`ddof=1`) | CM-pooled | Paper Ref. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pastis_mm_tcm_sps` | S2+S1A+S1D | 1,117,897 | 73.8 | 68.88 | 71.24 | 69.37 | 68.49 | 70.06 | **69.61 ± 1.09** | 69.72 | Table 1 |
| `pastis_s2_utae` | S2 | 1,049,081 | 72.8 | 64.11 | 66.83 | 65.61 | 63.06 | 66.31 | **65.18 ± 1.57** | 65.32 | Table 3a, S2a |
| `pastis_s2_tcm` | S2 | 1,075,013 | 23.3 | 65.35 | 67.69 | 67.36 | 64.84 | 67.74 | **66.60 ± 1.39** | 66.69 | Table S2a |
| `pastis_s2_tcm_sps` | S2 | 1,096,201 | 27.0 | 67.34 | 69.09 | 68.16 | 66.35 | 69.26 | **68.04 ± 1.22** | 68.18 | Table 3a, S2a |

Full-precision per-fold test metrics (`test_metrics.json`), `summary.json`, and `SHA256SUMS` are tracked under `checkpoints/<exp>/seed1/`. Unpack downloaded archive(s) with `-n` (keeps tracked JSONs intact) and verify checksums:

```bash
for z in pastis_*_seed1_checkpoints.zip; do
  unzip -n "$z" -d checkpoints/
done
for exp in pastis_mm_tcm_sps pastis_s2_utae pastis_s2_tcm pastis_s2_tcm_sps; do
  (cd "checkpoints/${exp}/seed1" && sha256sum -c SHA256SUMS)      # macOS: shasum -a 256 -c SHA256SUMS
done
```

Strict FP32 re-evaluation (`--no_tf32`) reproduces every released fold mIoU within `0.0012` percentage points across all 20 checkpoints (`pastis_mm_tcm_sps` test-time S2 dropout: `random@0.5` `68.08 ± 1.04`, `random@0.2` `59.21 ± 0.65`, `block@0.5` `53.98 ± 1.25`, matching Table S2b). Optimizer state and 21 unused legacy entries were stripped from `pastis_mm_tcm_sps` (263 tensors); the three S2 checkpoint sets have zero dropped keys (158 / 183 / 195 tensors).

*Logs*: Sanitized `seed 1` per-fold training logs (`Fold_{1..5}/train.log`) and `SHA256SUMS` for all four released sets (20 logs total) are included under `logs/<exp>/seed1/` (only leading local normalization-file paths are redacted; all epochs, losses, metrics, and timings are unchanged; see `logs/README.md`).

*Note on calendar-prior ablation (`pastis_mm_nocal*`)*: Uses `TCM(calendar=False)` with `window="none"` and `window_mask=False`, retaining LayerNorm, content query/key projections, valid-frame masking, and post-scoring value date encoding while removing positional score terms, the circular Gaussian prior, and empty-window masking (`−2,572` active parameters; `1,115,325` with SPS, `1,094,137` without).

*Note on fixed-window config keys*: `*_composite_monthly` uses 15 calendar months (Sep 2018–Nov 2019), whereas `pastis_mm_fixed_calendar` (Table 2b) and `pastis_s2_fixed_monthly` (Table S2a) divide the 426-day span (Sep 2018–Oct 2019) into 4 (`106.5`-day) and 14 (`~30.43`-day) equal-width bins with end-bin clamping.

## 5. Quick Start

```bash
# 1. Synthetic smoke test (CPU or CUDA; no dataset required)
python -m tools.smoke_test --device cpu

# 2. Optional: include released Fold-1 checkpoint load check
python -m tools.smoke_test --device cpu --exp pastis_mm_tcm_sps \
  --ckpt checkpoints/pastis_mm_tcm_sps/seed1/Fold_1/model.pth.tar

# 3. Parameter and GFLOPs count (CPU supported)
python -m tools.measure_cost --exp pastis_mm_tcm_sps --flops_only

# 4. Evaluate released PASTIS-R seed-1 checkpoints (separate out_dir + strict FP32)
python -m tools.evaluate \
  --exp pastis_mm_tcm_sps,pastis_s2_utae,pastis_s2_tcm,pastis_s2_tcm_sps \
  --folds all --settings full --seed 1 \
  --ckpt_root checkpoints --out_dir analysis/eval_released --no_tf32 --paths configs/paths.json
```

## 6. Reproducing Paper Experiments

List all 45 registered end-to-end experiments with their table mappings:

```bash
python train.py --list
```

```bash
# PASTIS-R main model & full-sequence baselines (Table 1, 5 folds, seed 1)
python train.py --exp pastis_mm_tcm_sps,pastis_mm_early,pastis_mm_late,pastis_mm_decision,pastis_mm_xattn \
  --folds all --seed 1 --paths configs/paths.json

# PASTIS-R ablations & front-end comparisons (Tables 2a, 2b, 2c, S2a)
python train.py --exp pastis_mm_tcm,pastis_mm_nocal_sps,pastis_mm_tcm_mean_sps,pastis_mm_tcm_flat_sps,pastis_mm_tcm_k1_sps,pastis_mm_tcm_k2_sps,pastis_mm_tcm_k8_sps,pastis_mm_composite_monthly,pastis_mm_fixed_calendar,pastis_mm_ltae_front,pastis_mm_nocal,pastis_mm_tcm_flat,pastis_mm_tcm_sps_lab10,pastis_mm_nocal_sps_lab10,pastis_mm_tcm_lab10,pastis_mm_nocal_lab10,pastis_s2_composite_monthly,pastis_s2_fixed_monthly,pastis_s2_ltae_front,pastis_s2_tcm \
  --folds all --seed 1 --paths configs/paths.json

# PASTIS-R test-time optical dropout (Table S2b: released weights -> pass --ckpt_root checkpoints;
# self-trained full 9-model set uses default --ckpt_root results)
python -m tools.evaluate --exp pastis_mm_tcm_sps --folds all \
  --settings full,random@0.5,random@0.2,block@0.5 --seed 1 \
  --ckpt_root checkpoints --out_dir analysis/eval_released --no_tf32 --paths configs/paths.json
python -m tools.evaluate \
  --exp pastis_mm_tcm_sps,pastis_mm_early,pastis_mm_late,pastis_mm_decision,pastis_mm_xattn,pastis_mm_tcm,pastis_mm_nocal_sps,pastis_mm_composite_monthly,pastis_mm_ltae_front \
  --folds all --settings full,random@0.5,random@0.2,block@0.5 --seed 1 --no_tf32 --paths configs/paths.json

# Four end-to-end S2 backbones (Table 3a)
python train.py --exp pastis_s2_utae,pastis_s2_tcm_sps,pastis_s2_uconvlstm,pastis_s2_uconvlstm_tcm_sps,pastis_s2_unet3d_nodrop,pastis_s2_unet3d_tcm_sps,pastis_s2_tsvit,pastis_s2_tsvit_tcm_sps \
  --folds all --seed 1 --paths configs/paths.json

# Cross-year SODAS (Table 3c, 5 seeds) and train- vs. held-out-grid subsets (Table S7 / Fig. S3b)
python train.py --exp sodas_mm_tcm_sps,sodas_mm_early,sodas_mm_late,sodas_mm_decision,sodas_mm_xattn,sodas_s2_utae \
  --folds 1 --seed 1-5 --paths configs/paths.json
python -m tools.sodas_subsets --seeds 1,2,3,4,5 --paths configs/paths.json

# Tropical PLANTEUR LOIO (Table 3d, 3 seeds x 5 folds; all 5 folds hold 8/8 classes: mIoU == mIoU_all)
python train.py --exp planteur_mm_tcm_sps,planteur_mm_early,planteur_mm_late,planteur_mm_decision,planteur_mm_xattn,planteur_s2_utae \
  --folds all --seed 1-3 --paths configs/paths.json

# Frozen OlmoEarth-v1.2 cache extraction, label budgets, & readout heads (Table 3b / Table S5a)
for M in OlmoEarth-v1_2-Tiny OlmoEarth-v1_2-Base; do
  python -m fm.extract --model "$M" --regime s2_monthly --paths configs/paths.json
  python -m fm.extract --model "$M" --regime s2_s1_monthly --paths configs/paths.json
done
python -m fm.budgets --paths configs/paths.json
for M in OlmoEarth-v1_2-Tiny OlmoEarth-v1_2-Base; do
  python -m fm.train --model "$M" --regimes s2_monthly --conditions full,frac20,frac10,frac05,frac01 --paths configs/paths.json
  python -m fm.train --model "$M" --regimes s2_s1_monthly --conditions full --paths configs/paths.json
done

# Sequence-length compute scaling (Table S1; add --flops_only on CPU)
python -m tools.measure_cost --t_curve --scales 0.5,1,1.5,2 --paths configs/paths.json
```

Pass `--no_tf32` for strict FP32 execution without TF32 rounding, `--share` to distribute folds across concurrent processes, or `--branch_checkpoint` for lower peak memory on large multi-stream baselines.

*Scope note*: Auxiliary post-hoc analysis scripts outside the core model repository—specifically training-free mechanism probes (Fig. 4, Tables S3–S4), frozen OlmoEarth encoder profiling (Table S5b), and probability-level ensemble fusion with the external RSI4EO 25-model baseline (Table S6; Zhao et al., 2026, `arXiv:2610.18845`, MIT commit `5839b2eb`)—are not bundled in this repository.

## 7. License, Attribution, and Citation

- **Code and released checkpoints**: Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- **Third-party code**: Incorporates modified components from `utae-paps` (MIT, including nested `ConvLSTM` attributed to `TUM-LMF/MTLCC-pytorch` and `UNet3D` attributed to `roserustowicz/crop-type-mapping`) and `DeepSatModels` (Apache-2.0); upstream license texts for `utae-paps` and `DeepSatModels`, commit SHAs, modification notes, and nested source attributions are recorded in [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
- **External assets**: PASTIS-R, SODAS, PLANTEUR, and OlmoEarth-v1.2 remain governed by their respective upstream licenses (see `THIRD_PARTY_NOTICES` Section 3).

```bibtex
@article{tcm_sps_tbd,
  title   = {What to Summarize and Where: Front-End Statistical Compression for Resource-Constrained Multi-Modal Crop Mapping},
  author  = {TBD},
  journal = {TBD},
  year    = {TBD},
  doi     = {TBD}
}
```
