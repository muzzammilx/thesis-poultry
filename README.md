# Adversarially Robust CV for Poultry Disease Detection

MS Data Science thesis — FAST-NUCES Karachi
Muzzammil Muhammad Saleem (24K-8078) · Supervisor: Mr. Farrukh Shahid

A multi-agent architecture for poultry disease detection and cross-segment loss
prediction, studied under adversarial and natural perturbation.

## Repository layout

```
src/
  data/        dataset download, de-duplication, splitting, EDA  (Phase 1)
  models/      baseline CV classifiers: MobileNetV3, EfficientNet-B0, ResNet50, ViT-S  (Phase 2)
  attacks/     FGSM, PGD, C&W, AutoAttack, transfer, patch, corruptions  (Phase 3)
  defenses/    adversarial training, input transforms, detection  (Phase 4)
  agents/      A1 perception, A2 verification, A3 forecasting, A4 advisory  (Phase 5-6)
  utils/       shared helpers (seeding, metrics, io)
notebooks/     Colab-ready notebooks, one per phase
configs/       experiment configuration (YAML)
results/       metrics, figures, logs (git-ignored except .gitkeep)
docs/          notes, data cards, meeting log exports
```

## Phase 1 — Data preparation (current sprint)

```bash
pip install -r requirements.txt
python -m src.data.download        # fetch Zenodo + Mendeley public datasets
python -m src.data.inventory       # count classes, image sizes, corrupt files
python -m src.data.deduplicate     # perceptual-hash near-duplicate removal
python -m src.data.split           # stratified train/val/test; Mendeley held out
python -m src.data.eda             # class balance + sample grids -> results/eda/
```

Or run `notebooks/phase1_data_prep.ipynb` end-to-end on Colab.

## Datasets

| Dataset | Source | Role |
|---|---|---|
| Poultry faecal (Zenodo 4628934) | Machuve et al. 2021, CC BY | Train + in-distribution test |
| Poultry faecal, PCR-annotated (Zenodo 5801834) | Machuve et al. 2021, CC BY | High-confidence test |
| Poultry faecal, Nigeria (Mendeley 8pnbzpt2k9) | Adebayo et al. 2023 | Cross-dataset generalisation test only |

Raw data is **not** committed. Each `download` run reconstructs `data/raw/`.

## Reproducibility

All scripts honour a global seed (`configs/default.yaml`). Standard open-source
implementations are used for attacks and defences; code is released on completion.


## Contributors

This repository is the implementation of the Advanced Artificial Intelligence course project, built on Thesis 1 (MS Data Science) of Muzzammil Muhammad Saleem.

| Contributor | Contribution |
|---|---|
| **Kiran** ([@KiranKhann](https://github.com/KiranKhann)) | Engineering: data pipeline (inventory, perceptual-hash de-duplication, stratified splits, leakage assertions, resize cache), training and evaluation code, attack and corruption suites |
| **Muzzammil Muhammad Saleem** ([@muzzammilx](https://github.com/muzzammilx)) | Research framing: literature review, threat model, attack harness, interpretation of results, Thesis 1 defence |
| **Both** | Experimental design decisions, running seeds and attacks, results analysis, course report |

**Note on commit history:** only one author had a Google Colab Pro subscription, so both authors worked in a single shared Colab Pro workspace. All code was run and pushed from that one account, so the commit history shows a single committer and does not reflect the split of work above.
