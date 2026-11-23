"""Sprint 3 · natural corruption robustness (RQ2). Noise, blur, brightness, contrast, JPEG at 5 severities."""
from __future__ import annotations
import argparse, io
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageFilter
from src.utils.common import load_config, abspath, get_logger
from src.attacks.common import manifest
log = get_logger("corrupt")
def gaussian_noise(img,s):
    std=[8,16,32,48,64][s-1]; a=np.asarray(img).astype(np.float32)+np.random.normal(0,[8,16,32,48,64][s-1],np.asarray(img).shape)
    return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
def gaussian_blur(img,s): return img.filter(ImageFilter.GaussianBlur(radius=[1,2,3,4,6][s-1]))
def brightness(img,s):
    a=np.asarray(img).astype(np.float32)*[0.8,0.65,0.5,0.35,0.2][s-1]; return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
def contrast(img,s):
    a=np.asarray(img).astype(np.float32); m=a.mean(); a=(a-m)*[0.75,0.6,0.45,0.3,0.2][s-1]+m
    return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
def jpeg(img,s):
    b=io.BytesIO(); img.save(b,"JPEG",quality=[50,35,25,15,8][s-1]); b.seek(0); return Image.open(b).convert("RGB")
CORRUPTIONS={"gaussian_noise":gaussian_noise,"gaussian_blur":gaussian_blur,"brightness":brightness,"contrast":contrast,"jpeg":jpeg}
def run_model(model_key,cfg,tcfg,split,device):
    import torch
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from src.models.factory import build_model
    from src.models.dataset import build_class_map
    classes=cfg["classes"]; cmap=build_class_map(classes)
    ck=abspath(f'{cfg["paths"]["results"]}/phase2/{model_key}')/"best.pt"
    if not ck.exists(): log.warning("%s: no checkpoint",model_key); return []
    c=torch.load(ck,map_location=device); model=build_model(c["timm_name"],len(classes),pretrained=False).to(device).eval(); model.load_state_dict(c["model"])
    df=pd.read_csv(manifest(cfg)); df=df[(df.split==split)&(df.label.isin(cmap))].reset_index(drop=True)
    tt=transforms.Compose([transforms.Resize((tcfg["img_size"],tcfg["img_size"])),transforms.ToTensor(),transforms.Normalize(tcfg["norm_mean"],tcfg["norm_std"])])
    class C(Dataset):
        def __init__(s,fn,sev): s.fn,s.sev=fn,sev
        def __len__(s): return len(df)
        def __getitem__(s,i):
            r=df.iloc[i]; im=Image.open(r.path).convert("RGB")
            if s.fn is not None: im=s.fn(im,s.sev)
            return tt(im),cmap[r.label]
    def acc(ds):
        dl=DataLoader(ds,batch_size=tcfg["batch_size"],num_workers=tcfg["num_workers"]); ok=tot=0
        with torch.no_grad():
            for x,y in dl: ok+=(model(x.to(device)).argmax(1).cpu()==y).sum().item(); tot+=y.size(0)
        return ok/tot
    rows=[{"model":model_key,"corruption":"clean","severity":0,"accuracy":acc(C(None,1))}]
    log.info("[%s] clean=%.3f",model_key,rows[0]["accuracy"])
    for cn,fn in CORRUPTIONS.items():
        for sev in range(1,6): rows.append({"model":model_key,"corruption":cn,"severity":sev,"accuracy":acc(C(fn,sev))})
        log.info("[%s] %-15s done",model_key,cn)
    return rows
def main():
    cfg=load_config(); np.random.seed(cfg["seed"])
    tcfg=load_config(Path(__file__).resolve().parents[2]/"configs"/"train.yaml")
    ap=argparse.ArgumentParser(); ap.add_argument("--model",choices=list(tcfg["models"].keys())); ap.add_argument("--all",action="store_true"); ap.add_argument("--split",default="test_indist")
    a=ap.parse_args()
    import torch; device="cuda" if torch.cuda.is_available() else "cpu"
    keys=list(tcfg["models"].keys()) if a.all else ([a.model] if a.model else [])
    if not keys: raise SystemExit("pass --model or --all")
    for k in keys:
        rows=run_model(k,cfg,tcfg,a.split,device)
        if rows:
            out=abspath(f'{cfg["paths"]["results"]}/phase3')/f"{k}_corruptions.csv"; pd.DataFrame(rows).to_csv(out,index=False); log.info("wrote %s",out)
if __name__=="__main__": main()
