"""
Sprint 3 · black-box attacks (RQ2): transfer + query-based.

The attacker has NO access to the target model's gradients. Two realistic cases:

  TRANSFER — the attacker trains their own model (here: each of the other three
  architectures) and crafts PGD on it, then transfers those adversarial images to
  the target. Produces a surrogate x target transfer matrix of robust accuracy.

  QUERY — the attacker can only send images and read the output scores. We use
  Square Attack (score-based, gradient-free). Reports robust accuracy and the mean
  number of queries used.

Usage:
    python -m src.attacks.blackbox transfer --eps 8
    python -m src.attacks.blackbox query --all --eps 8 --n-queries 2000
Writes results/phase3/blackbox_transfer.csv and results/phase3/<model>_query.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger, set_seed
from src.attacks.common import manifest, wrapped_model

log = get_logger("blackbox")


def _loader(cfg, tcfg, split):
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_class_map, clean01_transform
    cmap = build_class_map(cfg["classes"])
    ds = PoultryDataset(manifest(cfg), split, cmap, clean01_transform(tcfg["img_size"]))
    return DataLoader(ds, batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], shuffle=False)


def transfer(cfg, tcfg, split, k, device):
    """Craft PGD on each surrogate, evaluate on each target. Diagonal = white-box."""
    import torch, torchattacks
    keys = list(tcfg["models"].keys())
    nets = {m: wrapped_model(m, cfg, tcfg, device) for m in keys}
    nets = {m: n for m, n in nets.items() if n is not None}
    dl = _loader(cfg, tcfg, split)
    eps = k / 255.0
    rows = []
    for surr in nets:
        atk = torchattacks.PGD(nets[surr], eps=eps, alpha=max(eps / 4, 1 / 255), steps=20)
        # precompute adversarial batches on the surrogate once, reuse for all targets
        correct = {t: 0 for t in nets}
        total = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            xadv = atk(x, y)
            with torch.no_grad():
                for t in nets:
                    correct[t] += (nets[t](xadv).argmax(1) == y).sum().item()
            total += y.size(0)
        for t in nets:
            racc = correct[t] / total
            tag = "white-box" if surr == t else "transfer"
            rows.append({"surrogate": surr, "target": t, "eps": k, "robust_acc": racc, "type": tag})
            log.info("surrogate=%-15s target=%-15s eps=%d/255 robust=%.3f (%s)", surr, t, k, racc, tag)
    return rows


def query(model_key, cfg, tcfg, split, k, n_queries, device):
    import torch, torchattacks
    net = wrapped_model(model_key, cfg, tcfg, device)
    if net is None:
        log.warning("%s: no checkpoint", model_key); return []
    dl = _loader(cfg, tcfg, split)
    eps = k / 255.0
    atk = torchattacks.Square(net, norm="Linf", eps=eps, n_queries=n_queries, n_restarts=1)
    robust = total = 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        xadv = atk(x, y)
        with torch.no_grad():
            robust += (net(xadv).argmax(1) == y).sum().item()
        total += y.size(0)
    racc = robust / total
    log.info("[%s] Square (query) eps=%d/255 n_queries=%d robust=%.3f", model_key, k, n_queries, racc)
    return [{"model": model_key, "attack": "Square_query", "eps": k, "n_queries": n_queries, "robust_acc": racc}]


def main():
    cfg = load_config(); set_seed(cfg["seed"])
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["transfer", "query"])
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", default="test_indist")
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--n-queries", type=int, default=2000)
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p3 = abspath(f'{cfg["paths"]["results"]}/phase3')

    if args.mode == "transfer":
        rows = transfer(cfg, tcfg, args.split, args.eps, device)
        pd.DataFrame(rows).to_csv(p3 / "blackbox_transfer.csv", index=False)
        log.info("wrote %s", p3 / "blackbox_transfer.csv")
    else:
        keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
        if not keys:
            raise SystemExit("pass --model or --all")
        for k in keys:
            rows = query(k, cfg, tcfg, args.split, args.eps, args.n_queries, device)
            if rows:
                pd.DataFrame(rows).to_csv(p3 / f"{k}_query.csv", index=False)


if __name__ == "__main__":
    main()
