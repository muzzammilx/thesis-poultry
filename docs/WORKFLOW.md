# Development workflow

How this repository is worked on, matching the governance commitments in the
thesis proposal (version control + supervisor log + reproducibility).

## Branching

- `main` — always runnable; each phase merged here when its deliverable is done.
- `phase/<n>-<name>` — one branch per sprint, e.g. `phase/1-data-prep`,
  `phase/2-baselines`. Open a PR into `main` at the end of each sprint.

## Commit messages

Short imperative subject, phase tag where useful:

```
P1: add perceptual-hash de-duplication step
P2: train MobileNetV3 baseline + eval table
fix: guard stratified split when a class has <2 samples
```

## Per-sprint checklist (Definition of Done)

1. Code runs end-to-end from a clean checkout (`pip install -r requirements.txt`).
2. Seeds fixed; results reproducible across two runs.
3. Figures/tables written to `results/` and referenced in the progress notes.
4. `docs/` updated (data card, notes) where relevant.
5. Sprint tracker row set to **Done**; supervisor log updated after the review.
6. PR merged into `main`.

## Environment

- Python 3.10+ (Colab default is fine).
- Phase 1 needs CPU only. Phase 2 onward needs a GPU runtime.
- Never commit raw data, checkpoints, or large result images — see `.gitignore`.
  Manifests (`results/*.csv`) *are* committed, as they are small and define splits.

## Reproducing a result

```bash
git checkout <tag-or-commit>
pip install -r requirements.txt
python -m src.data.download && python -m src.data.inventory \
  && python -m src.data.deduplicate && python -m src.data.split \
  && python -m src.data.eda
```
