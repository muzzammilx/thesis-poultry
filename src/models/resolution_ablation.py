"""
Phase 2 · resolution-confound ablation (isolates resolution from domain shift).

The cross-dataset collapse is confounded: the Nigerian set is 100x100 while the
training data is 2-4 MP, so we cannot tell how much of the drop is domain shift
vs. pure resolution loss. This script removes the confound by degrading the
SAME-DOMAIN test set (test_highconf, Tanzanian) to lower resolutions and
re-measuring. If same-domain accuracy falls sharply at 100 px, then resolution —
not domain — explains much of the cross-dataset gap.

For each model and each resolution R, every image is downsampled to R x R and
upsampled back to the model's input size before inference (so only information
loss changes, not tensor shape).

Usage:
    python -m src.models.resolution_ablation --all --res 224 160 128 100 64
Writes results/phase2/resolution_ablation.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import load_config, abspath, get_logger
from src.utils.metrics import classification_metrics

log = get_logger("res-ablation")


def _manifest(cfg):
    results = abspath(cfg["paths"]["results"])
    cached = results / "split_manifest_cached.csv"
    return cached if cached.exists() else results / "split_manifest.csv"


def _degrade_transform(res: int, img_size: int, mean, std):
    """Downsample to res x res then upsample to img_size — simulates low-res capture."""
    from torchvision import transforms
    steps = [transforms.Resize((res, res))]
    if res != img_size:
        steps.append(transforms.Resize((img_size, img_size)))
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def ablate_model(model_key: str, cfg: dict, tcfg: dict, resolutions: list[int]) -> list[dict]:
    import torch
    from torch.utils.data import DataLoader
    from src.models.dataset import PoultryDataset, build_class_map
    from src.models.factory import build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = cfg["classes"]
    class_map = build_class_map(classes)
    manifest = _manifest(cfg)
    ckpt_path = abspath(f'{cfg["paths"]["results"]}/phase2/{model_key}') / "best.pt"
    if not ckpt_path.exists():
        log.warning("%s: no checkpoint, skipping", model_key)
        return []
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt["timm_name"], len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows = []
    for res in resolutions:
        tf = _degrade_transform(res, tcfg["img_size"], tcfg["norm_mean"], tcfg["norm_std"])
        ds = PoultryDataset(manifest, "test_highconf", class_map, tf)
        dl = DataLoader(ds, batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], shuffle=False)
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                ps.append(model(x.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
        m = classification_metrics(np.concatenate(ys), np.concatenate(ps), classes)
        log.info("[%s] res=%3d  highconf acc=%.3f  macro-F1=%.3f", model_key, res, m["accuracy"], m["macro_f1"])
        rows.append({"model": model_key, "resolution": res, "highconf_acc": m["accuracy"], "highconf_macroF1": m["macro_f1"]})
    return rows


def main() -> None:
    cfg = load_config()
    tcfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "train.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tcfg["models"].keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--res", type=int, nargs="+", default=[224, 160, 128, 100, 64])
    args = ap.parse_args()
    keys = list(tcfg["models"].keys()) if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("pass --model <key> or --all")

    all_rows = []
    for k in keys:
        all_rows += ablate_model(k, cfg, tcfg, args.res)
    df = pd.DataFrame(all_rows)
    out = abspath(f'{cfg["paths"]["results"]}/phase2') / "resolution_ablation.csv"
    df.to_csv(out, index=False)
    print("\n============== RESOLUTION ABLATION (same-domain test_highconf) ==============")
    if len(df):
        print(df.pivot(index="resolution", columns="model", values="highconf_acc").to_string())
    print("\nInterpretation: the drop from res=224 to res=100 is the PURE resolution effect")
    print("on same-domain data. Compare it to the cross-dataset gap to separate")
    print("resolution from domain shift.\nwrote", out)


if __name__ == "__main__":
    main()
