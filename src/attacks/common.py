"""Shared attack helpers: load a trained model wrapped to accept [0,1] inputs."""
from src.utils.common import abspath

def manifest(cfg):
    results = abspath(cfg["paths"]["results"])
    c = results / "split_manifest_cached.csv"
    return c if c.exists() else results / "split_manifest.csv"

def wrapped_model(model_key, cfg, tcfg, device):
    import torch
    from torch import nn
    from src.models.factory import build_model
    classes = cfg["classes"]
    ckpt_path = abspath(f'{cfg["paths"]["results"]}/phase2/{model_key}') / "best.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location=device)
    base = build_model(ckpt["timm_name"], len(classes), pretrained=False)
    base.load_state_dict(ckpt["model"])
    mean, std = tcfg["norm_mean"], tcfg["norm_std"]
    class Normalized(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
            self.register_buffer("mean", torch.tensor(mean).view(1,3,1,1))
            self.register_buffer("std", torch.tensor(std).view(1,3,1,1))
        def forward(self, x): return self.m((x - self.mean) / self.std)
    return Normalized(base).to(device).eval()
