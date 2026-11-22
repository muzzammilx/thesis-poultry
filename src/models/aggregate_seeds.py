"""
Phase 2 · aggregate multi-seed runs into mean +/- std (fixes the single-run issue).

After training/evaluating each model over several seeds (seed<N>/ subdirs), this
reads every eval.json and reports, per model and per test split, the mean and
standard deviation across seeds. That turns the RQ1 numbers from a single-run
anecdote into a reportable result with error bars.

Usage (after the multi-seed train+eval loop):
    python -m src.models.aggregate_seeds
Writes results/phase2/seed_summary.csv and prints the table.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger

log = get_logger("aggregate")

METRICS = [
    ("indist_acc", ["test_indist", "accuracy"]),
    ("indist_macroF1", ["test_indist", "macro_f1"]),
    ("highconf_acc", ["test_highconf", "accuracy"]),
    ("highconf_macroF1", ["test_highconf", "macro_f1"]),
    ("crossdataset_acc", ["test_crossdataset", "accuracy"]),
    ("crossdataset_AUC", ["test_crossdataset", "roc_auc"]),
]


def _dig(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None:
            return np.nan
    return d


def main() -> None:
    cfg = load_config()
    import yaml
    from pathlib import Path
    tcfg = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "train.yaml"))
    phase2 = abspath(f'{cfg["paths"]["results"]}/phase2')

    rows = []
    for model_key in tcfg["models"].keys():
        seed_dirs = sorted((phase2 / model_key).glob("seed*"))
        evals = []
        for sd in seed_dirs:
            ej = sd / "eval.json"
            if ej.exists():
                evals.append(json.loads(ej.read_text()))
        if not evals:
            log.warning("%s: no seed*/eval.json found — did you run the multi-seed train+eval?", model_key)
            continue
        row = {"model": model_key, "n_seeds": len(evals)}
        for name, path in METRICS:
            vals = np.array([_dig(e, path) for e in evals], dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals):
                row[f"{name}_mean"] = round(float(vals.mean()), 4)
                row[f"{name}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        rows.append(row)

    if not rows:
        raise SystemExit("no multi-seed results found under results/phase2/<model>/seed*/")
    df = pd.DataFrame(rows)
    out = phase2 / "seed_summary.csv"
    df.to_csv(out, index=False)

    print("\n============== MULTI-SEED SUMMARY (mean +/- std) ==============")
    for _, r in df.iterrows():
        print(f"\n{r['model']}  (seeds={int(r['n_seeds'])})")
        for name, _ in METRICS:
            m, s = r.get(f"{name}_mean"), r.get(f"{name}_std")
            if m is not None and not pd.isna(m):
                print(f"    {name:20s} {m:.3f} +/- {s:.3f}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
