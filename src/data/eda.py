"""
Phase 1 · Step 5 — Exploratory data analysis figures.

Produces, under results/eda/:
  - class_balance.png       bar chart of images per class per split
  - image_sizes.png         scatter of width vs height by dataset
  - samples_<class>.png      a small grid of example images per class
These figures go straight into the Thesis-1 progress report / slides.

Usage:
    python -m src.data.eda
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.utils.common import load_config, abspath, get_logger

log = get_logger("eda")
PALETTE = {"coccidiosis": "#ED7D31", "salmonella": "#FFC000",
           "newcastle": "#C0392B", "healthy": "#70AD47"}


def class_balance(df: pd.DataFrame, out: Path) -> None:
    order = ["train", "val", "test_indist", "test_highconf", "test_crossdataset"]
    present = [s for s in order if s in df.split.unique()]
    ct = pd.crosstab(df.split, df.label).reindex(present)
    ax = ct.plot(kind="bar", figsize=(10, 5),
                 color=[PALETTE.get(c, "#4472C4") for c in ct.columns])
    ax.set_ylabel("images"); ax.set_xlabel("")
    ax.set_title("Class balance per split")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(out / "class_balance.png", dpi=160); plt.close()
    log.info("wrote class_balance.png")


def image_sizes(df: pd.DataFrame, out: Path) -> None:
    plt.figure(figsize=(7, 7))
    for ds, g in df.groupby("dataset"):
        plt.scatter(g.width, g.height, s=6, alpha=0.3, label=ds)
    plt.xlabel("width (px)"); plt.ylabel("height (px)")
    plt.title("Image dimensions by dataset"); plt.legend(markerscale=3)
    plt.tight_layout(); plt.savefig(out / "image_sizes.png", dpi=160); plt.close()
    log.info("wrote image_sizes.png")


def sample_grids(df: pd.DataFrame, out: Path, n: int = 6) -> None:
    for label, g in df[df.label.notna()].groupby("label"):
        sample = g.sample(min(n, len(g)), random_state=0)
        cols = min(n, len(sample));
        fig, axes = plt.subplots(1, cols, figsize=(2.2 * cols, 2.4))
        if cols == 1:
            axes = [axes]
        for ax, (_, row) in zip(axes, sample.iterrows()):
            try:
                with Image.open(row.path) as im:
                    ax.imshow(im.convert("RGB"))
            except Exception:  # noqa: BLE001
                pass
            ax.axis("off")
        fig.suptitle(f"{label}  (n={len(g)})", color=PALETTE.get(label, "#333"))
        plt.tight_layout(); plt.savefig(out / f"samples_{label}.png", dpi=140); plt.close()
    log.info("wrote per-class sample grids")


def main() -> None:
    cfg = load_config()
    results = abspath(cfg["paths"]["results"])
    out = abspath(f'{cfg["paths"]["results"]}/eda')
    man = results / "split_manifest.csv"
    if not man.exists():
        raise SystemExit("run `python -m src.data.split` first.")
    df = pd.read_csv(man)
    class_balance(df, out)
    image_sizes(df, out)
    sample_grids(df, out)
    log.info("EDA figures under %s", out)


if __name__ == "__main__":
    main()
