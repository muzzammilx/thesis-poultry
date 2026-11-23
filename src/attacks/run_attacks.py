"""
Sprint 3 · white-box attacks (RQ2): FGSM, PGD, AutoAttack, optional C&W.

Budgets are L-inf in k/255, measured in [0,1] pixel space. Prints a clean
self-check accuracy that MUST match evaluate.py, confirming normalization is right.

Usage:
    python -m src.attacks.run_attacks --all --split test_indist --eps 1 2 4 8
    python -m src.attacks.run_attacks --model efficientnet_b0 --include-cw
Writes results/phase3/<model>_whitebox.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger, set_seed
from src.attacks.common import manifest, wrapped_model

log = get_logger("whitebox")


def _acc(net, loader, device, attack=None):
    import torch
    robust = total = 0
    flipped, correct = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            c = (net(x).argmax(1) == y)
        if attack is not None:
            xadv = attack(x, y)
            with torch.no_grad():
                ap = net(xadv).argmax(1)
            robust += (ap == y).sum().item()
            flipped.append((c & (ap != y)).cpu().numpy())
        else:
            robust += c.sum().item()
        correct.append(c.cpu().numpy()); total += y.size(0)
    cc = np.concatenate(correct)
    fl = np.concatenate(flipped) if flipped else np.zeros_like(cc)
    return robust / total, fl, cc


def run_model(model_key, cfg, tcfg, splits, eps_list, include_cw, device):
    import torchattacks
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_class_map, clean01_transform
    net = wrapped_model(model_key, cfg, tcfg, device)
    if net is None:
        log.warning("%s: no checkpoint", model_key); return []
    cmap = build_class_map(cfg["classes"])
    tf = clean01_transform(tcfg["img_size"])
    rows = []
    for split in splits:
        dl = DataLoader(PoultryDataset(manifest(cfg), split, cmap, tf),
                        batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], shuffle=False)
        clean, _, _ = _acc(net, dl, device)
        log.info("[%s|%s] CLEAN self-check=%.3f  (must match evaluate.py)", model_key, split, clean)
        rows.append({"model": model_key, "split": split, "attack": "clean", "eps": 0, "robust_acc": clean, "ASR": 0.0})
        for k in eps_list:
            eps = k / 255.0
            for name, atk in {
                "FGSM": torchattacks.FGSM(net, eps=eps),
                "PGD": torchattacks.PGD(net, eps=eps, alpha=max(eps / 4, 1 / 255), steps=20),
                "AutoAttack": torchattacks.AutoAttack(net, norm="Linf", eps=eps, version="standard", n_classes=len(cfg["classes"])),
            }.items():
                racc, fl, cc = _acc(net, dl, device, atk)
                asr = fl.sum() / max(cc.sum(), 1)
                log.info("[%s|%s] %-11s eps=%d/255  robust=%.3f  ASR=%.3f", model_key, split, name, k, racc, asr)
                rows.append({"model": model_key, "split": split, "attack": name, "eps": k, "robust_acc": racc, "ASR": asr})
        if include_cw:
            atk = torchattacks.CW(net, c=1.0, kappa=0, steps=100, lr=0.01)
            racc, fl, cc = _acc(net, dl, device, atk)
            rows.append({"model": model_key, "split": split, "attack": "CW_L2", "eps": -1, "robust_acc": racc, "ASR": fl.sum() / max(cc.sum(), 1)})
            log.info("[%s|%s] CW_L2 robust=%.3f", model_key, split, racc)
    return rows


def main():
    cfg = load_config(); set_seed(cfg["seed"])
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", nargs="+", default=["test_indist"])
    ap.add_argument("--eps", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--include-cw", action="store_true")
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("pass --model or --all")
    for k in keys:
        rows = run_model(k, cfg, tcfg, args.split, args.eps, args.include_cw, device)
        if rows:
            out = abspath(f'{cfg["paths"]["results"]}/phase3') / f"{k}_whitebox.csv"
            pd.DataFrame(rows).to_csv(out, index=False); log.info("wrote %s", out)


if __name__ == "__main__":
    main()
