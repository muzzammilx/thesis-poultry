"""
Phase 1 · Step 4 — Stratified train / val / test split.

Rules enforced here (these are defensible design choices for the viva):
  - Mendeley (Nigeria) is NEVER split into train/val — it is held out WHOLE as
    the cross-dataset test set (answers RQ1's generalisation question).
  - The Zenodo sets are split stratified by class so every split keeps the same
    class balance (important because the Newcastle class is smallest).
  - The PCR-annotated Zenodo subset is reserved as a high-confidence test set.
  - Splitting is seeded, so the partition is identical on every machine.

Writes split_manifest.csv with a `split` column in
{train, val, test_indist, test_highconf, test_crossdataset}.

Usage:
    python -m src.data.split
"""
from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.common import load_config, abspath, get_logger, set_seed

log = get_logger("split")


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    results = abspath(cfg["paths"]["results"])

    man = results / "manifest_dedup.csv"
    if not man.exists():
        raise SystemExit("run `python -m src.data.deduplicate` first.")
    df = pd.read_csv(man)
    df["split"] = None

    ds = cfg["datasets"]
    # map dataset key -> role
    role = {k: v["role"] for k, v in ds.items()}

    # --- cross-dataset test: Mendeley, held out whole ---
    cross_keys = [k for k, r in role.items() if r == "cross_dataset_test_only"]
    df.loc[df.dataset.isin(cross_keys), "split"] = "test_crossdataset"

    # --- high-confidence test: PCR-annotated Zenodo, held out whole ---
    hc_keys = [k for k, r in role.items() if r == "highconf_test"]
    df.loc[df.dataset.isin(hc_keys), "split"] = "test_highconf"

    # --- main set: stratified train/val/test ---
    main_keys = [k for k, r in role.items() if r == "train_indist_test"]
    main = df[df.dataset.isin(main_keys)].copy()
    if len(main):
        ts = cfg["split"]["test_size"]
        vs = cfg["split"]["val_size"]
        # Guard: stratification needs >=2 samples per class. If any class is too
        # small (can happen on a heavily filtered subset), fall back gracefully.
        want_strat = cfg["split"]["stratify"]
        min_per_class = main.label.value_counts().min() if len(main) else 0
        if want_strat and min_per_class < 2:
            log.warning("a class has <2 samples (%d) — disabling stratification for this run", min_per_class)
            want_strat = False
        strat = main.label if want_strat else None
        train_val, test = train_test_split(
            main, test_size=ts, random_state=cfg["seed"], stratify=strat
        )
        strat2 = train_val.label if want_strat else None
        # val fraction relative to the remaining train_val pool
        val_rel = vs / (1 - ts)
        train, val = train_test_split(
            train_val, test_size=val_rel, random_state=cfg["seed"], stratify=strat2
        )
        df.loc[train.index, "split"] = "train"
        df.loc[val.index, "split"] = "val"
        df.loc[test.index, "split"] = "test_indist"

    out = results / "split_manifest.csv"
    df.to_csv(out, index=False)

    print("\n==================== SPLIT SUMMARY ====================")
    pivot = pd.crosstab(df.split, df.label, margins=True)
    print(pivot)
    print("=======================================================")
    log.info("split manifest written -> %s", out)
    log.info("Mendeley rows are test_crossdataset only (never trained on).")


if __name__ == "__main__":
    main()
