"""
Phase 1 · Step 1 — Download public datasets.

Zenodo exposes a clean REST API, so the two Zenodo sets download automatically.
Mendeley Data has no stable public API for bulk file download, so that one is
semi-manual: the script prints the exact page to open and where to unzip it,
then verifies the files once present.

Usage:
    python -m src.data.download                  # all datasets
    python -m src.data.download --only zenodo_main
"""
from __future__ import annotations
import argparse
import zipfile
from pathlib import Path

import requests


from src.utils.common import tqdm, load_config, abspath, get_logger

log = get_logger("download")


def _download_file(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("exists, skipping: %s", dest.name)
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name[:30]
        ) as bar:
            for part in r.iter_content(chunk_size=chunk):
                f.write(part)
                bar.update(len(part))


def _unzip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    log.info("unzipped -> %s", out_dir)


def download_zenodo(record_url: str, out_dir: Path) -> None:
    """Fetch every file attached to a Zenodo record via its public API."""
    log.info("querying Zenodo: %s", record_url)
    meta = requests.get(record_url, timeout=60).json()
    files = meta.get("files", [])
    if not files:
        log.warning("no files listed on record — check the URL")
        return
    for f in files:
        key = f["key"]
        link = f["links"]["self"]
        dest = out_dir / key
        _download_file(link, dest)
        if dest.suffix.lower() == ".zip":
            _unzip(dest, out_dir / dest.stem)


def mendeley_instructions(url: str, out_dir: Path) -> None:
    log.warning("Mendeley has no bulk API — manual step required:")
    print(
        f"""
    ┌─ MANUAL DOWNLOAD (one-time) ───────────────────────────────────────┐
    │ 1. Open:   {url}
    │ 2. Click 'Download All' (a single .zip).
    │ 3. Unzip its contents into:
    │        {out_dir}
    │ 4. Re-run `python -m src.data.inventory` to verify.
    │                                                                     │
    │ This set is CROSS-DATASET TEST ONLY — never used for training.      │
    └─────────────────────────────────────────────────────────────────────┘
    """
    )
    out_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cfg = load_config()
    raw = abspath(cfg["paths"]["raw"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="download a single dataset key", default=None)
    args = ap.parse_args()

    ds = cfg["datasets"]
    keys = [args.only] if args.only else list(ds.keys())
    for k in keys:
        spec = ds[k]
        out_dir = raw / k
        log.info("=== %s  (role: %s) ===", k, spec["role"])
        if k.startswith("zenodo"):
            download_zenodo(spec["url"], out_dir)
        else:
            mendeley_instructions(spec["url"], out_dir)
    log.info("download step complete. Raw data under: %s", raw)


if __name__ == "__main__":
    main()
