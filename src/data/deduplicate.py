"""
Phase 1 · Step 3 — Remove near-duplicate images (prevents train/test leakage).

Why this matters for the thesis: prior poultry-CV papers report very high
accuracy partly because near-identical frames land in both train and test.
We compute a perceptual hash (pHash) per image and drop images whose hash is
within a small Hamming distance of one already kept — WITHIN each dataset.
(De-dup is per-dataset; cross-dataset overlap is handled by keeping Mendeley
entirely held out.)

Writes manifest_dedup.csv (the surviving images) and a log of what was dropped.

Usage:
    python -m src.data.deduplicate
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd
from PIL import Image

from src.utils.common import tqdm, load_config, abspath, get_logger

log = get_logger("dedupe")

try:
    import imagehash  # preferred: battle-tested perceptual hash
    _HAS_IMAGEHASH = True
except Exception:  # noqa: BLE001
    _HAS_IMAGEHASH = False


def _phash_fallback(im: "Image.Image", hash_size: int = 8) -> int:
    """Minimal DCT-free pHash fallback (average-hash) when imagehash is absent.
    Returns an int; Hamming distance = bin(a ^ b).count('1'). The real pHash
    from `imagehash` (in requirements.txt) is used whenever it is installed."""
    import numpy as np
    g = im.convert("L").resize((hash_size, hash_size))
    a = np.asarray(g, dtype=np.float32)
    bits = (a > a.mean()).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def phash_series(paths: list[str]) -> dict:
    out = {}
    for p in tqdm(paths, desc="hashing", leave=False):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                out[p] = imagehash.phash(im) if _HAS_IMAGEHASH else _phash_fallback(im)
        except Exception:  # noqa: BLE001
            continue
    return out


def _hamming(a, b) -> int:
    """Distance that works for both imagehash.ImageHash and the int fallback."""
    if _HAS_IMAGEHASH:
        return a - b
    return bin(a ^ b).count("1")


def dedup_dataset(df_ds: pd.DataFrame, threshold: int) -> tuple[list[str], list[tuple[str, str, int]]]:
    """Greedy near-duplicate removal within one dataset. Returns (keep, dropped)."""
    hashes = phash_series(df_ds.path.tolist())
    kept: list[str] = []
    kept_hashes: list = []
    dropped: list[tuple[str, str, int]] = []
    # sort for determinism
    for p in sorted(hashes.keys()):
        h = hashes[p]
        dup_of, dist = None, None
        for kp, kh in zip(kept, kept_hashes):
            d = _hamming(h, kh)
            if d <= threshold:
                dup_of, dist = kp, d
                break
        if dup_of is None:
            kept.append(p)
            kept_hashes.append(h)
        else:
            dropped.append((p, dup_of, dist))
    return kept, dropped


def main() -> None:
    cfg = load_config()
    results = abspath(cfg["paths"]["results"])
    thr = cfg["dedupe"]["hamming_threshold"]

    man = results / "manifest_raw.csv"
    if not man.exists():
        raise SystemExit("run `python -m src.data.inventory` first.")
    df = pd.read_csv(man)
    df = df[(~df.corrupt) & (df.label.notna())].copy()

    keep_all, drop_all = [], []
    for ds, g in df.groupby("dataset"):
        keep, dropped = dedup_dataset(g, thr)
        log.info("%s: kept %d / %d  (dropped %d near-dupes)", ds, len(keep), len(g), len(dropped))
        keep_all.extend(keep)
        drop_all.extend([(ds, *d) for d in dropped])

    df_keep = df[df.path.isin(set(keep_all))].copy()
    df_keep.to_csv(results / "manifest_dedup.csv", index=False)
    pd.DataFrame(drop_all, columns=["dataset", "dropped", "duplicate_of", "hamming"]) \
        .to_csv(results / "dedup_dropped.csv", index=False)
    log.info("kept %d images total -> manifest_dedup.csv", len(df_keep))


if __name__ == "__main__":
    main()
