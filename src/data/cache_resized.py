"""
Phase 2 · optional speed-up — pre-resize every image to a fast LOCAL cache.

Reading full-resolution images (2-4 MP) from Google Drive every epoch is the
training bottleneck: Drive is slow for many small reads and the JPEGs are large.
This resizes every image used by the splits ONCE to a modest square size on
Colab's local disk (fast, and immune to Drive disconnects during training), and
writes results/split_manifest_cached.csv pointing at the cached copies.

train.py and evaluate.py automatically prefer the cached manifest when it exists,
so after running this you just train as normal and it's fast.

Note: the training/eval transforms already resize to a square, so caching at a
square size introduces no new distortion.

Run once per fresh runtime (local disk is wiped when the runtime recycles):
    python -m src.data.cache_resized --out /content/thesis_cache --size 256
"""
from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from src.utils.common import load_config, abspath, get_logger, tqdm

log = get_logger("cache")


def main() -> None:
    cfg = load_config()
    results = abspath(cfg["paths"]["results"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/thesis_cache", help="local cache dir (fast disk)")
    ap.add_argument("--size", type=int, default=256, help="square resize; keep >= training img_size")
    args = ap.parse_args()

    man = results / "split_manifest.csv"
    if not man.exists():
        raise SystemExit("run Phase 1 split first (results/split_manifest.csv missing)")
    df = pd.read_csv(man)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    new_paths, done, skipped = [], 0, 0
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="caching")):
        dst = out_root / str(row.split) / str(row.label) / f"{i:06d}.jpg"
        if dst.exists():
            new_paths.append(str(dst)); done += 1; continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(row.path) as im:
                im.convert("RGB").resize((args.size, args.size)).save(dst, "JPEG", quality=90)
            new_paths.append(str(dst)); done += 1
        except Exception as e:  # noqa: BLE001
            log.warning("skip %s (%s)", Path(row.path).name, type(e).__name__)
            new_paths.append(None); skipped += 1

    df2 = df.copy()
    df2["path"] = new_paths
    df2 = df2[df2.path.notna()].reset_index(drop=True)
    out_csv = results / "split_manifest_cached.csv"
    df2.to_csv(out_csv, index=False)
    log.info("cached %d images (%d skipped) under %s", done, skipped, out_root)
    log.info("wrote %s — train.py / evaluate.py will use it automatically", out_csv)


if __name__ == "__main__":
    main()
