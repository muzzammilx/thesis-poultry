# Contributing

This repository holds the implementation of the MS Data Science thesis (Thesis 1) of Muzzammil Muhammad Saleem (24K-8078, FAST-NUCES Karachi), supervised by Dr. Muhammad Farrukh Shahid. With the permission of the supervisor and the course instructor, the same work was also submitted as the Advanced Artificial Intelligence course project of Kiran (26K-7604) and Muzzammil Muhammad Saleem. The thesis itself remains individual work; this repository is shared between the thesis and the course project.

## Contributors

- **Kiran**: engineering — the data pipeline (inventory, perceptual-hash de-duplication, stratified splits, leakage assertions and the resize cache), the training and evaluation code, and the attack and corruption suites.
- **Muzzammil Muhammad Saleem** (thesis author): research framing — the literature review, the threat model, the attack harness, the interpretation of results and the Thesis 1 defence.
- **Both**: experimental design decisions, running the seeds and attacks, results analysis and the course report.

**Note on commit history:** only one author had a Google Colab Pro subscription, so both authors worked in a single shared Colab Pro workspace, and all code was run and pushed from that one account. The commit history therefore shows a single committer and does not reflect the split of work above.

## Workflow

The workflow is documented in `docs/WORKFLOW.md`.

* One branch per sprint/phase; PR into `main` when the phase deliverable is done.
* Keep `main` runnable from a clean checkout.
* Never commit raw data or model checkpoints (see `.gitignore`).
* Update the data card (`docs/DATA_CARD.md`) when datasets or processing change.
