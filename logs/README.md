# Training Logs

Sanitized per-fold training logs for all four released PASTIS-R (`seed 1`, Folds 1–5; 20 logs total) checkpoint sets:

```text
logs/
├── pastis_mm_tcm_sps/seed1/{Fold_1..Fold_5/train.log, SHA256SUMS}
├── pastis_s2_utae/seed1/{Fold_1..Fold_5/train.log, SHA256SUMS}
├── pastis_s2_tcm/seed1/{Fold_1..Fold_5/train.log, SHA256SUMS}
└── pastis_s2_tcm_sps/seed1/{Fold_1..Fold_5/train.log, SHA256SUMS}
```

Verify checksums:

```bash
for exp in pastis_mm_tcm_sps pastis_s2_utae pastis_s2_tcm pastis_s2_tcm_sps; do
  (cd "logs/${exp}/seed1" && sha256sum -c SHA256SUMS)      # macOS: shasum -a 256 -c SHA256SUMS
done
```

## Sanitization & Notes

- Only leading local normalization-file paths (3 lines per fold in `pastis_mm_tcm_sps`, 1 line per fold in the three S2 sets) are replaced with `<REDACTED_PATH>`. All epochs, losses, metrics, hyperparameters, and timings are kept byte-faithful and verified for numeric-fact conservation.
- Wall-clock timings reflect the original training runs and are not directly comparable to the paper's controlled single-GPU NVIDIA RTX A6000 (48 GB) compute-cost benchmarks.
- `pastis_mm_tcm_sps` logs print `1,134,864` total parameters because 21 unused legacy entries were removed when packaging its released checkpoints (`1,117,897` active parameters). The three S2 logs (`1,049,081`, `1,075,013`, `1,096,201`) match their released active parameter counts exactly.
