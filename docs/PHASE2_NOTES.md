# Phase 2 — Baseline models: design notes (for the viva)

**Goal (RQ1):** how accurately do four architectures detect poultry disease, and
how much accuracy is lost on an independent dataset?

**Models (one protocol for all four, so differences are architectural):**
- MobileNetV3-Large, EfficientNet-B0 — lightweight / deployable
- ResNet50 — reference heavy CNN used in prior poultry work
- ViT-S/16 — attention baseline (lets us compare CNN vs transformer robustness in Sprint 3)

**Training choices and why:**
- Transfer learning from ImageNet; 2-epoch head warm-up then full fine-tune.
- **Class-weighted cross-entropy** (inverse-frequency, mean-normalised) to counter the
  Newcastle minority class (~262 training images).
- **Model selected by validation macro-F1**, not accuracy — accuracy would be dominated
  by the majority classes and hide poor Newcastle recall.
- Mild, physically-plausible augmentation only (lighting, small rotation/zoom); nothing
  that could change a diagnosis.

**Evaluation:**
- `test_indist` (same distribution) and `test_highconf` (PCR lab-confirmed) — four-class
  accuracy, macro-F1, per-class recall, confusion matrix.
- `test_crossdataset` (Mendeley, Nigeria) — **binary** healthy-vs-unhealthy. The model
  emits four logits; we collapse argmax to healthy-vs-not-healthy and score against the
  binary ground truth, and report AUC. Two caveats to state with this number: it is a
  different country/camera (domain shift) **and** 100×100 resolution, so a lower score is
  partly resolution, not only domain shift.

**Reproducibility:** fixed seed; checkpoints and per-epoch history saved; results written
to `results/phase2/`.
