"""
Phase 2 · evaluation (RO1 / RQ1).

Scores a checkpoint on test_indist, test_highconf (four-class) and
test_crossdataset (binary healthy-vs-unhealthy, collapsed from four logits).

Usage:
    python -m src.models.evaluate --model mobilenetv3
    python -m src.models.evaluate --all
    python -m src.models.evaluate --all --seed 101     # evaluate a multi-seed run
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger
from src.utils.metrics import classification_metrics, collapse_to_binary

log = get_logger("evaluate")


def _manifest(cfg):
    results = abspath(cfg["paths"]["results"])
    cached = results / "split_manifest_cached.csv"
    return cached if cached.exists() else results / "split_manifest.csv"


def _predict(model, dl, device):
    import torch
    model.eval()
    probs, preds, ys = [], [], []
    with torch.no_grad():
        for x, y in dl:
            p = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
            probs.append(p); preds.append(p.argmax(1)); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(probs)


def evaluate_one(model_key: str, cfg: dict, tcfg: dict, seed: int | None = None) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_transforms, build_class_map
    from src.models.factory import build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = cfg["classes"]
    class_map = build_class_map(classes)
    healthy_idx = class_map["healthy"]
    manifest = _manifest(cfg)

    sub = f'phase2/{model_key}' if seed is None else f'phase2/{model_key}/seed{seed}'
    out_dir = abspath(f'{cfg["paths"]["results"]}/{sub}')
    ckpt_path = out_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"no checkpoint at {ckpt_path} — train first")

    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt["timm_name"], len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    tf = build_transforms(tcfg["img_size"], tcfg["norm_mean"], tcfg["norm_std"], train=False)
    dl_kw = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], shuffle=False)
    report = {"model": model_key, "timm_name": ckpt["timm_name"], "seed": ckpt.get("seed"), "best_epoch": ckpt["epoch"]}

    for split in ["test_indist", "test_highconf"]:
        ds = PoultryDataset(manifest, split, class_map, tf)
        y, pred, _ = _predict(model, DataLoader(ds, **dl_kw), device)
        report[split] = classification_metrics(y, pred, classes)
        log.info("[%s] %-16s acc=%.3f  macro-F1=%.3f  (n=%d)", model_key, split, report[split]["accuracy"], report[split]["macro_f1"], report[split]["n"])

    bin_map = {"healthy": 0, "unhealthy": 1}
    ds = PoultryDataset(manifest, "test_crossdataset", bin_map, tf)
    y_bin, pred4, prob4 = _predict(model, DataLoader(ds, **dl_kw), device)
    pred_bin = collapse_to_binary(pred4, healthy_idx)
    prob_unhealthy = 1.0 - prob4[:, healthy_idx]
    report["test_crossdataset"] = classification_metrics(y_bin, pred_bin, ["healthy", "unhealthy"], y_prob=prob_unhealthy)
    log.info("[%s] %-16s acc=%.3f  macro-F1=%.3f  AUC=%s  (n=%d, BINARY)", model_key, "test_crossdataset",
             report["test_crossdataset"]["accuracy"], report["test_crossdataset"]["macro_f1"],
             report["test_crossdataset"].get("roc_auc"), report["test_crossdataset"]["n"])

    (out_dir / "eval.json").write_text(json.dumps(report, indent=2))
    return report


def _leaderboard(reports, results_dir: Path) -> None:
    rows = [{
        "model": r["model"], "seed": r.get("seed"),
        "indist_acc": r["test_indist"]["accuracy"], "indist_macroF1": r["test_indist"]["macro_f1"],
        "highconf_acc": r["test_highconf"]["accuracy"], "highconf_macroF1": r["test_highconf"]["macro_f1"],
        "crossdataset_acc": r["test_crossdataset"]["accuracy"], "crossdataset_AUC": r["test_crossdataset"].get("roc_auc"),
    } for r in reports]
    df = pd.DataFrame(rows).sort_values("highconf_macroF1", ascending=False)
    (results_dir / "phase2").mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "phase2" / "leaderboard.csv", index=False)
    print("\n==================== PHASE 2 LEADERBOARD ====================")
    print(df.to_string(index=False))
    print("============================================================")


def main() -> None:
    cfg = load_config()
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("pass --model <key> or --all")
    reports = [evaluate_one(k, cfg, tcfg, seed=args.seed) for k in keys]
    _leaderboard(reports, abspath(cfg["paths"]["results"]))


if __name__ == "__main__":
    main()
