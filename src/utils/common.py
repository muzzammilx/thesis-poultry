"""Shared helpers: config loading, seeding, paths, logging."""
from __future__ import annotations
import os
import random
import logging
from pathlib import Path

import numpy as np
import yaml

# Repo root = two levels up from this file (src/utils/common.py -> repo/)
ROOT = Path(__file__).resolve().parents[2]


def tqdm(iterable=None, **kwargs):
    """Use real tqdm if installed, else a no-op passthrough (keeps scripts
    runnable in minimal environments; Colab/requirements install the real one)."""
    try:
        from tqdm import tqdm as _tqdm
        return _tqdm(iterable, **kwargs)
    except Exception:  # noqa: BLE001
        return iterable if iterable is not None else []


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load the YAML config. Defaults to configs/default.yaml at the repo root."""
    cfg_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def abspath(rel: str) -> Path:
    """Resolve a config-relative path against the repo root and create parents."""
    p = ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int = 42) -> None:
    """Seed Python and NumPy for reproducibility. (Torch seeded in Phase 2.)"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root: Path):
    """Yield every image file under root (recursively), by extension."""
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def infer_class(path: Path, classes: list[str]) -> str | None:
    """Infer the class label from any part of the file path (case-insensitive)."""
    import re
    words = set(re.findall(r'[a-z0-9]+', str(path).lower()))

    # Direct folder/name match
    for c in classes:
        if c.lower() in words:
            return c

    # Common aliases seen across these datasets
    aliases = {
        "cocci": "coccidiosis", "coccidiosis": "coccidiosis", "pcrcocci": "coccidiosis",
        "salmo": "salmonella", "salmonella": "salmonella", "pcrsalmo": "salmonella",
        "ncd": "newcastle", "newcastle": "newcastle", "pcrncd": "newcastle",
        "healthy": "healthy", "health": "healthy", "normal": "healthy", "pcrhealthy": "healthy",
    }

    # Safeguard 'unhealthy' files from matching 'healthy'
    if 'unhealthy' in words:
        return None

    for key, val in aliases.items():
        if key in words and val in classes:
            return val
    return None

    for key, val in aliases.items():
        if key in words and val in classes:
            return val
    return None

    for key, val in aliases.items():
        if key in words and val in classes:
            return val
    return None

    for key, val in aliases.items():
        if key in words and val in classes:
            return val
    return None
