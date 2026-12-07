# Released Checkpoints

Binary model weights (`*.pth.tar`) are excluded from Git history and distributed through [GitHub Releases](https://github.com/was-xy/tcm-sps/releases) (four 5-fold `.zip` archives + outer `SHA256SUMS`).

## Included Artifacts (PASTIS-R, Official 5-Fold CV, `seed 1`, 20 Checkpoints)

| Experiment | Modality | Paper Table | Active Params | GFLOPs | Tensors / Ckpt | 5-Fold mIoU (%) | Release Archive |
|---|---|---|---:|---:|---:|---:|---|
| `pastis_mm_tcm_sps` | S2 + S1A + S1D | Table 1 | 1,117,897 | 73.8 | 263* | 69.61 ± 1.09 | `pastis_mm_tcm_sps_seed1_checkpoints.zip` |
| `pastis_s2_utae` | S2 | Table 3a, S2a | 1,049,081 | 72.8 | 158 | 65.18 ± 1.57 | `pastis_s2_utae_seed1_checkpoints.zip` |
| `pastis_s2_tcm` | S2 | Table S2a | 1,075,013 | 23.3 | 183 | 66.60 ± 1.39 | `pastis_s2_tcm_seed1_checkpoints.zip` |
| `pastis_s2_tcm_sps` | S2 | Table 3a, S2a | 1,096,201 | 27.0 | 195 | 68.04 ± 1.22 | `pastis_s2_tcm_sps_seed1_checkpoints.zip` |

*\*Optimizer state and 21 unused legacy entries were stripped from `pastis_mm_tcm_sps` during packaging; the three S2 checkpoint sets have zero extra keys.*

- **Directory & config alignment**: Every folder name matches its registered experiment key in `configs/experiments.py` (so `python train.py --exp <name>` trains from scratch into `results/<name>/seed1/Fold_{1..5}/`, and `python -m tools.evaluate --exp <name> --ckpt_root checkpoints` loads these released weights directly).
- **Serialization format**: Each `model.pth.tar` stores only `state_dict` (pure CPU tensors), `epoch` (0-based best epoch, e.g., `59` denotes epoch 60), and `val_score`, serialized with `pickle_protocol=2` and verified via `torch.load(..., map_location="cpu", weights_only=True)` and `strict=True`.
- **Metric files**: `<exp>/seed1/Fold_{1..5}/test_metrics.json` and `<exp>/seed1/summary.json` store full-precision per-fold and aggregated test metrics (`n_parameters` lists active forward parameters).
- **License**: Apache-2.0 (same as repository code; see root `LICENSE`).

## Download, Verify, and Evaluate

1. Download the desired `<exp>_seed1_checkpoints.zip` archive(s) and outer `SHA256SUMS` from GitHub Releases, then verify the outer archive checksum(s):

   ```bash
   sha256sum --ignore-missing -c SHA256SUMS   # Linux (inside download folder)
   shasum -a 256 -c SHA256SUMS                # macOS (when all listed assets are present)
   ```

2. Unpack without overwriting tracked JSON files (`-n`):

   ```bash
   for z in pastis_*_seed1_checkpoints.zip; do
     unzip -n "$z" -d checkpoints/
   done
   ```

3. Verify all per-file SHA-256 checksums inside subshells (keeps current directory at repo root):

   ```bash
   for exp in pastis_mm_tcm_sps pastis_s2_utae pastis_s2_tcm pastis_s2_tcm_sps; do
     (cd "checkpoints/${exp}/seed1" && sha256sum -c SHA256SUMS)      # macOS: shasum -a 256 -c SHA256SUMS
   done
   ```

4. Re-evaluate on PASTIS-R from the repository root (strict FP32):

   ```bash
   python -m tools.evaluate \
     --exp pastis_mm_tcm_sps,pastis_s2_utae,pastis_s2_tcm,pastis_s2_tcm_sps \
     --folds all \
     --settings full \
     --seed 1 \
     --ckpt_root checkpoints \
     --out_dir analysis/eval_released \
     --no_tf32 \
     --paths configs/paths.json
   ```
