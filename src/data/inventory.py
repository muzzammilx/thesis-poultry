"""
Phase 1 · Step 2 — Inventory the raw data.

Walks every downloaded dataset and reports, per dataset and per class:
  - image count
  - image size distribution (min/median/max width & height)
  - unreadable / corrupt files
Writes a per-image manifest CSV the later steps build on.

Usage:
    python -m src.data.inventory
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd
from PIL import Image


from src.utils.common import (
    tqdm,
    load_config, abspath, get_logger, iter_images, infer_class,
)

log = get_logger("inventory")


def build_manifest(raw_root: Path, classes: list[str]) -> pd.DataFrame:
    rows = []
    datasets = [d for d in sorted(raw_root.iterdir()) if d.is_dir()]
    for ds_dir in datasets:
        imgs = list(iter_images(ds_dir))
        log.info("%s: %d image files", ds_dir.name, len(imgs))
        for p in tqdm(imgs, desc=ds_dir.name[:20], leave=False):
                        label = infer_class(p, classes)
            # Mendeley Nigeria is a binary set (Healthy / Unhealthy) used only
            # for cross-dataset testing; map its "Unhealthy" folder explicitly
            # instead of leaving it unlabeled.
            if label is None and ds_dir.name.startswith("mendeley"):
                label = "unhealthy"
            row = {
                "dataset": ds_dir.name,
                "path": str(p),
                "label": label,
                "width": None, "height": None, "mode": None, "corrupt": False,
            }
            try:
                with Image.open(p) as im:
                    im.verify()                 # catch truncated files
                with Image.open(p) as im:
                    row["width"], row["height"] = im.size
                    row["mode"] = im.mode
            except Exception as e:              # noqa: BLE001
                row["corrupt"] = True
                log.warning("corrupt: %s (%s)", p.name, type(e).__name__)
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> None:
    print("\n==================== INVENTORY SUMMARY ====================")
    for ds, g in df.groupby("dataset"):
        good = g[~g.corrupt]
        print(f"\n■ {ds}   ({len(g)} files, {g.corrupt.sum()} corrupt)")
        print("  class balance:")
        counts = good.label.value_counts(dropna=False)
        for label, n in counts.items():
            print(f"      {str(label):14s} {n:6d}")
        if len(good):
            print(f"  width : min {good.width.min():.0f}  median {good.width.median():.0f}  max {good.width.max():.0f}")
            print(f"  height: min {good.height.min():.0f}  median {good.height.median():.0f}  max {good.height.max():.0f}")
            unlabeled = good.label.isna().sum()
            if unlabeled:
                print(f"  ⚠ {unlabeled} images had no inferable label — check folder names")
    print("\n===========================================================")


def main() -> None:
    cfg = load_config()
    raw = abspath(cfg["paths"]["raw"])
    results = abspath(cfg["paths"]["results"])
    df = build_manifest(raw, cfg["classes"])
    out = results / "manifest_raw.csv"
    df.to_csv(out, index=False)
    summarise(df)
    log.info("manifest written -> %s", out)


if __name__ == "__main__":
    main()
