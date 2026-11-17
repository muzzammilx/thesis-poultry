"""
Phase 2 · training (RO1).

Fine-tunes an ImageNet-pretrained backbone on the four-class poultry disease
task, with the SAME protocol for every architecture so later comparisons are
fair. Handles the Newcastle minority class with class-weighted loss. Selects the
best epoch by validation macro-F1 (not accuracy, which the majority classes
would dominate), with early stopping.

Usage (GPU runtime):
    python -m src.models.train --model mobilenetv3
    python -m src.models.train --all          # trains all four, one after another

Outputs per model, under results/phase2/<model>/:
    best.pt           best checkpoint (by val macro-F1)
    history.csv       per-epoch train/val loss and metrics
    summary.json      best epoch + final val metrics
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


def _loaders(cfg, tcfg, class_map):
    import torch
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_transforms

    results = abspath(cfg["paths"]["results"])
    manifest = results / "split_manifest.csv"
    mean, std = tcfg["norm_mean"], tcfg["norm_std"]
    tf_train = build_transforms(tcfg["img_size"], mean, std, train=True)
    tf_eval = build_transforms(tcfg["img_size"], mean, std, train=False)

    train_ds = PoultryDataset(manifest, "train", class_map, tf_train)
    val_ds = PoultryDataset(manifest, "val", class_map, tf_eval)
    common = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], pin_memory=True)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_dl = DataLoader(val_ds, shuffle=False, **common)
    return train_ds, train_dl, val_dl


def _class_weights(train_ds, num_classes):
    """Inverse-frequency weights, normalised to mean 1 (so the LR stays comparable)."""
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
            x = x.to(device)
            logits = model(x)
            ps.append(logits.argmax(1).cpu().numpy())
            ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return classification_metrics(y_true, y_pred, classes)


def train_one(model_key: str, timm_name: str, cfg: dict, tcfg: dict) -> dict:
    import torch
    from torch import nn
    from src.models.factory import build_model, freeze_backbone

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = cfg["classes"]
    num_classes = len(classes)
    from src.models.dataset import build_class_map
    class_map = build_class_map(classes)

    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    train_ds, train_dl, val_dl = _loaders(cfg, tcfg, class_map)
    log.info("[%s] device=%s  train=%d  val=%d", model_key, device, len(train_ds), len(val_dl.dataset))

    model = build_model(timm_name, num_classes, pretrained=True).to(device)

    weight = _class_weights(train_ds, num_classes).to(device) if tcfg["class_weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=tcfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    out_dir = abspath(f'{cfg["paths"]["results"]}/phase2/{model_key}')
    history, best_f1, best_epoch, patience = [], -1.0, -1, 0

    for epoch in range(tcfg["epochs"]):
        # progressive unfreeze: warm up head first, then fine-tune whole net
        freeze_backbone(model, freeze=(epoch < tcfg["freeze_backbone_epochs"]))

        model.train()
        running = 0.0
        t0 = time.time()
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
        dt = time.time() - t0
        log.info("[%s] epoch %2d/%d  loss=%.4f  val_acc=%.3f  val_f1=%.3f  (%.0fs)",
                 model_key, epoch + 1, tcfg["epochs"], train_loss, val["accuracy"], val["macro_f1"], dt)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, patience = val["macro_f1"], epoch + 1, 0
            torch.save({"model": model.state_dict(), "timm_name": timm_name,
                        "classes": classes, "epoch": epoch + 1, "val": val}, out_dir / "best.pt")
        else:
            patience += 1
            if patience >= tcfg["early_stop_patience"]:
                log.info("[%s] early stop at epoch %d (best epoch %d, f1=%.3f)",
                         model_key, epoch + 1, best_epoch, best_f1)
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    summary = {"model": model_key, "timm_name": timm_name, "best_epoch": best_epoch,
               "best_val_macro_f1": best_f1, "classes": classes}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("[%s] done. best epoch %d, val macro-F1 %.3f -> %s", model_key, best_epoch, best_f1, out_dir)
    return summary


def main() -> None:
    cfg = load_config()
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()), help="single model key")
    ap.add_argument("--all", action="store_true", help="train every model")
    args = ap.parse_args()

    if args.all:
        keys = list(tcfg["models"].keys())
    elif args.model:
        keys = [args.model]
    else:
        raise SystemExit("pass --model <key> or --all")

    for k in keys:
        train_one(k, tcfg["models"][k], cfg, tcfg)


if __name__ == "__main__":
    main()
