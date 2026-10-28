# Data Card

Documentation of every dataset used in this thesis, for reproducibility and for
the ethics / data-provenance section of the written report.

## Summary

| Dataset | Source | Licence | Role in thesis | Used for training? |
|---|---|---|---|---|
| Poultry faecal images | Zenodo 4628934 (Machuve et al., 2021) | CC BY 4.0 | Train + in-distribution test | **Yes** |
| Poultry faecal, PCR-annotated | Zenodo 5801834 (Machuve et al., 2021) | CC BY 4.0 | High-confidence test | No (test only) |
| Poultry faecal, Nigeria | Mendeley Data 8pnbzpt2k9 (Adebayo et al., 2023) | see Mendeley record | Cross-dataset generalisation test | **No** (held out) |

## Classes

`coccidiosis`, `salmonella`, `newcastle`, `healthy`

The Newcastle class is the smallest; class-weighted loss and augmentation handle
the imbalance. Class balance per split is reported in `results/eda/class_balance.png`.

## Provenance and known caveats

- **Zenodo sets (Tanzania).** Salmonella and Newcastle images in the source data
  come from *experimentally inoculated* birds, not only naturally occurring cases.
  This is disclosed because it can affect how the models generalise to field
  conditions, and is stated in the thesis limitations.
- **Mendeley set (Nigeria).** Different country, camera and protocol, and labelled
  `healthy` / `unhealthy` (binary) rather than by disease. It is therefore used
  **only** to measure cross-dataset generalisation, never for training, and its
  labels are mapped accordingly.

## Processing pipeline (Phase 1)

1. `download` — fetch raw files (Zenodo via API; Mendeley manual).
2. `inventory` — per-image manifest; flag corrupt files; infer labels.
3. `deduplicate` — perceptual-hash near-duplicate removal **within** each dataset
   to prevent train/test leakage. Dropped list saved to `results/dedup_dropped.csv`.
4. `split` — stratified train/val/test on the Zenodo main set; PCR and Mendeley
   held out whole. Seeded (`configs/default.yaml: seed`) for exact reproducibility.
5. `eda` — class-balance, size distribution and sample-grid figures.

## Leakage guarantees (asserted in code)

- No Mendeley image appears in `train` or `val`.
- No image path appears in more than one split.
- `train` / `val` / `test_indist` draw only from the Zenodo main set.

## Ethics

No new animal experiments. All data is observational or reused from the public
datasets above under their licences. No personal data about farm workers is
collected or used. See the thesis "Ethical Considerations and Responsible Use of
AI" section for the full statement.

## How to cite the data

- D. Machuve et al., "Machine learning dataset for poultry diseases diagnostics,"
  Zenodo, 2021. doi:10.5281/zenodo.4628934 (and PCR-annotated: 10.5281/zenodo.5801834)
- S. Adebayo et al., "Poultry birds poo imagery dataset for health status
  prediction: a case of South-West Nigeria," Mendeley Data, 2023.
  doi:10.17632/8pnbzpt2k9.1
