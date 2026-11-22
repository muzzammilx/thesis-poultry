"""
Phase 2 · training (RO1).

Fine-tunes an ImageNet-pretrained backbone on the four-class task with a fixed
protocol across architectures; class-weighted loss for the Newcastle minority;
best epoch by validation macro-F1 with early stopping.

Usage:
    python -m src.models.train --model mobilenetv3
    python -m src.models.train --all
    python -m src.models.train --all --seed 101     # multi-seed run (RQ1 error bars)

Without --seed, outputs go to  results/phase2/<model>/.
With    --seed N, outputs go to results/phase2/<model>/seed<N>/   (keeps runs separate).
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, set_seed, get_logger
from src.utils.metrics import classification_metrics

log = get_logger("train")


def _manifest(cfg):
    results = abspath(cfg["paths"]["results"])
    cached = results / "split_manifest_cached.csv"
    return cached if cached.exists() else results / "split_manifest.csv"


def _loaders(cfg, tcfg, class_map):
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_transforms

    manifest = _manifest(cfg)
    mean, std = tcfg["norm_mean"], tcfg["norm_std"]
    tf_train = build_transforms(tcfg["img_size"], mean, std, train=True)
    tf_eval = build_transforms(tcfg["img_size"], mean, std, train=False)
    train_ds = PoultryDataset(manifest, "train", class_map, tf_train)
    val_ds = PoultryDataset(manifest, "val", class_map, tf_eval)
    common = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], pin_memory=True)
    return train_ds, DataLoader(train_ds, shuffle=True, **common), DataLoader(val_ds, shuffle=False, **common)


def _class_weights(train_ds, num_classes):
    import torch
    counts = train_ds.class_counts()
    freq = np.array([counts.get(i, 0) for i in range(num_classes)], dtype=np.float64)
    freq[freq == 0] = 1.0
    w = freq.sum() / (num_classes * freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def _evaluate(model, dl, device, classes):
    import torch
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps.append(model(x.to(device)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return classification_metrics(np.concatenate(ys), np.concatenate(ps), classes)


def train_one(model_key: str, timm_name: str, cfg: dict, tcfg: dict, seed: int | None = None) -> dict:
    import torch
    from torch import nn
    from src.models.factory import build_model, freeze_backbone
    from src.models.dataset import build_class_map

    seed_val = cfg["seed"] if seed is None else seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = cfg["classes"]
    num_classes = len(classes)
    class_map = build_class_map(classes)

    set_seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    train_ds, train_dl, val_dl = _loaders(cfg, tcfg, class_map)
    log.info("[%s|seed %d] device=%s  train=%d  val=%d", model_key, seed_val, device, len(train_ds), len(val_dl.dataset))

    model = build_model(timm_name, num_classes, pretrained=True).to(device)
    weight = _class_weights(train_ds, num_classes).to(device) if tcfg["class_weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=tcfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    sub = f'phase2/{model_key}' if seed is None else f'phase2/{model_key}/seed{seed_val}'
    out_dir = abspath(f'{cfg["paths"]["results"]}/{sub}')
    history, best_f1, best_epoch, patience = [], -1.0, -1, 0

    for epoch in range(tcfg["epochs"]):
        freeze_backbone(model, freeze=(epoch < tcfg["freeze_backbone_epochs"]))
        model.train()
        running, t0 = 0.0, time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()
        train_loss = running / len(train_dl.dataset)
        val = _evaluate(model, val_dl, device, classes)
        log.info("[%s|seed %d] epoch %2d/%d  loss=%.4f  val_acc=%.3f  val_f1=%.3f  (%.0fs)",
                 model_key, seed_val, epoch + 1, tcfg["epochs"], train_loss, val["accuracy"], val["macro_f1"], time.time() - t0)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, patience = val["macro_f1"], epoch + 1, 0
            torch.save({"model": model.state_dict(), "timm_name": timm_name, "classes": classes,
                        "epoch": epoch + 1, "seed": seed_val, "val": val}, out_dir / "best.pt")
        else:
            patience += 1
            if patience >= tcfg["early_stop_patience"]:
                log.info("[%s|seed %d] early stop at epoch %d (best %d, f1=%.3f)", model_key, seed_val, epoch + 1, best_epoch, best_f1)
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    summary = {"model": model_key, "timm_name": timm_name, "seed": seed_val, "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "classes": classes}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("[%s|seed %d] done. best epoch %d, val macro-F1 %.3f -> %s", model_key, seed_val, best_epoch, best_f1, out_dir)
    return summary


def main() -> None:
    cfg = load_config()
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="override seed; outputs to seed<N>/ subdir")
    args = ap.parse_args()
    keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("pass --model <key> or --all")
    for k in keys:
        train_one(k, tcfg["models"][k], cfg, tcfg, seed=args.seed)


if __name__ == "__main__":
    main()
