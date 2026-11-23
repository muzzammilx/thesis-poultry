"""
Sprint 3 · simulated adversarial patch (RQ2, the physical-world case).

A localised, high-contrast square patch is optimised to force misclassification
wherever it appears in the frame — the digital simulation of someone placing a
printed sticker in the camera's view. Uses Expectation Over Transformation (EOT):
the patch is optimised over random placements so it works regardless of position.

This is done digitally (no printing needed). The patch is optimised on the
training split and evaluated on the test split, both at random locations.

Usage:
    python -m src.attacks.patch --all --patch-frac 0.08 --iters 300
Writes results/phase3/<model>_patch.csv  (clean acc vs patched acc, patch size)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger, set_seed
from src.attacks.common import manifest, wrapped_model

log = get_logger("patch")


def _apply_patch(x, patch):
    """Paste the patch at a random location on every image in the batch (same loc per step)."""
    import torch
    b, c, h, w = x.shape
    ph, pw = patch.shape[-2:]
    top = int(torch.randint(0, h - ph + 1, (1,)).item())
    left = int(torch.randint(0, w - pw + 1, (1,)).item())
    out = x.clone()
    out[:, :, top:top + ph, left:left + pw] = patch
    return out


def optimise_patch(net, loader, device, patch_px, iters, lr):
    import torch
    from torch import nn
    patch = torch.rand(1, 3, patch_px, patch_px, device=device, requires_grad=True)
    opt = torch.optim.Adam([patch], lr=lr)
    ce = nn.CrossEntropyLoss()
    it = 0
    while it < iters:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            xb = _apply_patch(x, patch)
            loss = -ce(net(xb), y)          # maximise cross-entropy = force errors
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                patch.clamp_(0, 1)          # keep a valid image patch
            it += 1
            if it >= iters:
                break
    return patch.detach()


def _acc(net, loader, device, patch=None, reps=1):
    import torch
    ok = tot = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        for _ in range(reps):
            xb = _apply_patch(x, patch) if patch is not None else x
            with torch.no_grad():
                ok += (net(xb).argmax(1) == y).sum().item()
            tot += y.size(0)
    return ok / tot


def run_model(model_key, cfg, tcfg, patch_frac, iters, lr, device):
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_class_map, clean01_transform
    net = wrapped_model(model_key, cfg, tcfg, device)
    if net is None:
        log.warning("%s: no checkpoint", model_key); return []
    cmap = build_class_map(cfg["classes"])
    tf = clean01_transform(tcfg["img_size"])
    kw = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"])
    train_dl = DataLoader(PoultryDataset(manifest(cfg), "train", cmap, tf), shuffle=True, **kw)
    test_dl = DataLoader(PoultryDataset(manifest(cfg), "test_indist", cmap, tf), shuffle=False, **kw)

    patch_px = int(round(tcfg["img_size"] * (patch_frac ** 0.5)))   # side so area ~= frac
    log.info("[%s] optimising %dx%d patch (~%.0f%% area) for %d iters", model_key, patch_px, patch_px, patch_frac * 100, iters)
    patch = optimise_patch(net, train_dl, device, patch_px, iters, lr)
    clean = _acc(net, test_dl, device, patch=None)
    patched = _acc(net, test_dl, device, patch=patch, reps=3)   # average over random placements
    log.info("[%s] clean=%.3f  patched=%.3f  (drop=%.3f)", model_key, clean, patched, clean - patched)
    return [{"model": model_key, "attack": "adv_patch", "patch_frac": patch_frac, "patch_px": patch_px,
             "clean_acc": clean, "patched_acc": patched, "acc_drop": clean - patched}]


def main():
    cfg = load_config(); set_seed(cfg["seed"])
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--patch-frac", type=float, default=0.08, help="patch area as fraction of image")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.03)
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("pass --model or --all")
    p3 = abspath(f'{cfg["paths"]["results"]}/phase3')
    for k in keys:
        rows = run_model(k, cfg, tcfg, args.patch_frac, args.iters, args.lr, device)
        if rows:
            pd.DataFrame(rows).to_csv(p3 / f"{k}_patch.csv", index=False)


if __name__ == "__main__":
    main()
