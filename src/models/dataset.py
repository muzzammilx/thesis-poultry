"""
Phase 2 · dataset & transforms.

Reads results/split_manifest.csv (produced in Phase 1) and serves images for a
given split. Labels are mapped to integer indices via an explicit class->idx
map so the ordering is fixed and reproducible (never relies on sort order).

For the four-class splits (train / val / test_indist / test_highconf) the map is
the four disease classes. For the binary cross-dataset split (Mendeley) the map
is {healthy:0, unhealthy:1}; evaluation collapses the model's four-class
prediction to healthy-vs-unhealthy (see evaluate.py).
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
except Exception:  # noqa: BLE001 — allows import on machines without torch (docs/CI)
    torch = None
    Dataset = object


def build_class_map(classes: list[str]) -> dict[str, int]:
    """Fixed, explicit label -> index map."""
    return {c: i for i, c in enumerate(classes)}


def build_transforms(img_size: int, mean, std, train: bool):
    """Training augmentation vs. deterministic eval transform.
    Augmentations are mild and physically plausible for farm imagery
    (lighting, slight rotation/zoom) — nothing that would change a diagnosis."""
    if train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class PoultryDataset(Dataset):
    """One split of the manifest. Rows with a label not in class_map are skipped."""

    def __init__(self, manifest_csv, split: str, class_map: dict[str, int], transform=None):
        df = pd.read_csv(manifest_csv)
        df = df[df.split == split].copy()
        df = df[df.label.isin(class_map.keys())].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No rows for split '{split}' with labels {list(class_map)}")
        self.df = df
        self.class_map = class_map
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def class_counts(self) -> dict[int, int]:
        counts = self.df.label.map(self.class_map).value_counts().to_dict()
        return {int(k): int(v) for k, v in counts.items()}

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = Image.open(row.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = self.class_map[row.label]
        return img, target


def clean01_transform(img_size):
    """Images in [0,1] with NO normalization — for adversarial attacks, which
    must perturb in pixel space. Normalization happens inside the wrapped model."""
    from torchvision import transforms
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])
