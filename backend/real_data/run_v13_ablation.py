
"""
VibraFauna v1.3 modality ablation
Evaluates the SAME fine-tuned v1.3 checkpoint under:
  A) normal seismic + vision
  B) seismic + blank vision
  C) blank seismic + vision

This is intended to determine whether the v1.3 checkpoint actually
uses both modalities or is effectively single-modality.

It reuses the exact v0.7 test split and the same encoders/checkpoint.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix
)
from torch.utils.data import Dataset, DataLoader

ROOT = Path("D:/VibraFauna")
SPLIT = ROOT / "data/real/SeisSavanna_splits_v07"
MODEL = ROOT / "models/multimodal_fusion_v13/fusion_v13_finetuned_residual_best.pth"
OUT = ROOT / "models/multimodal_fusion_v13_ablation"
OUT.mkdir(parents=True, exist_ok=True)

SEISMIC_MODEL = ROOT / "models/real_seismic_spectrogram/spectrogram_cnn_v09_best.pth"
VISION_MODEL = ROOT / "models/real_vision/vision_cnn_v10_best.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32

# Must match v1.3 preprocessing.
FS_ASSUMED = 204.8


class ShardedDataset(Dataset):
    def __init__(self, metadata_csv):
        self.df = pd.read_csv(metadata_csv).reset_index(drop=True)
        self._cache = {}
    def __len__(self): return len(self.df)
    def _load_shard(self, s):
        if s not in self._cache:
            p = ROOT / "data/real/SeisSavanna_sharded" / f"shard_{int(s):03d}.npz"
            # Support the expected v1.x shard layout.
            z = np.load(p, mmap_mode="r")
            self._cache[s] = z
        return self._cache[s]
    def __getitem__(self, i):
        r = self.df.iloc[i]
        z = self._load_shard(r["shard"])
        j = int(r["index_in_shard"])
        x = z["seismic"][j].astype(np.float32)
        img = z["images"][j].astype(np.float32) / 255.0
        y = int(r["class_id"])
        d = float(r["distance_m"])
        return torch.from_numpy(x), torch.from_numpy(img).permute(2,0,1), y, d


def stft_tensor(x):
    # x: [B,3,T]
    outs=[]
    win = torch.hann_window(256, device=x.device)
    for k in range(3):
        s = torch.stft(x[:,k], n_fft=256, hop_length=64, win_length=256,
                       window=win, return_complex=True)
        m = torch.log1p(torch.abs(s))
        outs.append(m)
    return torch.stack(outs, dim=1)


class ConvBlock(nn.Module):
    def __init__(self, a,b):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(a,b,3,padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
    def forward(self,x): return self.net(x)


class SpecEncoder(nn.Module):
    def __init__(self, ncls=7):
        super().__init__()
        self.features=nn.Sequential(
            ConvBlock(3,32), ConvBlock(32,64), ConvBlock(64,96),
            ConvBlock(96,128)
        )
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.fc=nn.Linear(128,192)
        self.cls=nn.Linear(192,ncls)
    def forward(self,x):
        z=self.pool(self.features(x)).flatten(1)
        z=torch.relu(self.fc(z))
        return z


class VisionEncoder(nn.Module):
    def __init__(self, ncls=7):
        super().__init__()
        self.features=nn.Sequential(
            ConvBlock(3,32), ConvBlock(32,64), ConvBlock(64,96),
            ConvBlock(96,128)
        )
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.fc=nn.Linear(128,192)
        self.cls=nn.Linear(192,ncls)
    def forward(self,x):
        z=self.pool(self.features(x)).flatten(1)
        z=torch.relu(self.fc(z))
        return z


class FusionV13(nn.Module):
    def __init__(self, ncls=7):
        super().__init__()
        self.seis=SpecEncoder(ncls)
        self.vision=VisionEncoder(ncls)
        self.gate=nn.Sequential(
            nn.Linear(384,128), nn.ReLU(inplace=True),
            nn.Linear(128,2)
        )
        self.head=nn.Sequential(
            nn.Linear(192,128), nn.ReLU(inplace=True), nn.Dropout(0.15),
            nn.Linear(128,ncls)
        )
        self.residual=nn.Linear(192,ncls)
    def forward(self,spec,img, return_gate=False,
                disable_seismic=False, disable_vision=False):
        zs=self.seis(spec)
        zv=self.vision(img)
        if disable_seismic:
            zs=torch.zeros_like(zs)
        if disable_vision:
            zv=torch.zeros_like(zv)
        logits=self.gate(torch.cat([zs,zv],1))
        w=torch.softmax(logits,1)
        z=w[:,0:1]*zs+w[:,1:2]*zv
        out=self.head(z)
        # vision residual is part of v1.3; only active when vision is available
        if not disable_vision:
            out=out+self.residual(zv)
        return (out,w) if return_gate else out


def load_checkpoint(model):
    ckpt=torch.load(MODEL, map_location=DEVICE)
    state=ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("Missing:", missing)
    print("Unexpected:", unexpected)


def summarize(name, ys, ps, ds, gates):
    labels=list(range(7))
    acc=accuracy_score(ys,ps)
    bal=balanced_accuracy_score(ys,ps)
    p,r,f,_=precision_recall_fscore_support(
        ys,ps,labels=labels,zero_division=0,average="macro"
    )
    cm=confusion_matrix(ys,ps,labels=labels)
    bins={}
    for label,mask in {
        "11-50m": (ds>=0)&(ds<=50),
        ">50-100m": (ds>50)&(ds<=100),
        ">100-150m": (ds>100)&(ds<=150)
    }.items():
        idx=np.where(mask)[0]
        if len(idx):
            bb=balanced_accuracy_score(np.asarray(ys)[idx],np.asarray(ps)[idx])
            _,_,ff,_=precision_recall_fscore_support(
                np.asarray(ys)[idx],np.asarray(ps)[idx],
                labels=labels,zero_division=0,average="macro"
            )
            bins[label]={
                "n": int(len(idx)),
                "accuracy": float(accuracy_score(np.asarray(ys)[idx],np.asarray(ps)[idx])),
                "balanced_accuracy": float(bb),
                "macro_f1": float(ff),
                "mean_seismic_gate": float(np.asarray(gates)[idx,0]),
                "mean_vision_gate": float(np.asarray(gates)[idx,1]),
            }
    result={
        "condition":name, "n":len(ys), "accuracy":float(acc),
        "balanced_accuracy":float(bal),
        "macro_precision":float(p),"macro_recall":float(r),
        "macro_f1":float(f),"confusion_matrix":cm.tolist(),
        "mean_seismic_gate":float(np.mean(gates[:,0])),
        "mean_vision_gate":float(np.mean(gates[:,1])),
        "distance_bins":bins,
    }
    print(f"\n=== {name} ===")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced accuracy: {bal:.4f}")
    print(f"Macro F1:          {f:.4f}")
    print(f"Mean gates: seismic={result['mean_seismic_gate']:.4f}, vision={result['mean_vision_gate']:.4f}")
    return result


def main():
    print("Device:", DEVICE)
    ds=ShardedDataset(SPLIT/"test.csv")
    dl=DataLoader(ds,batch_size=BATCH,shuffle=False,num_workers=0)

    model=FusionV13().to(DEVICE)
    load_checkpoint(model)
    model.eval()

    all_results={}
    with torch.no_grad():
        for condition in ["normal","seismic_only","vision_only"]:
            ys=[]; ps=[]; ds_all=[]; gates=[]
            for s,img,y,d in dl:
                s=s.to(DEVICE)
                img=img.to(DEVICE)
                # normalize seismic per trace, then spectrogram
                s=s-s.mean(dim=-1,keepdim=True)
                s=s/(s.std(dim=-1,keepdim=True)+1e-6)
                spec=stft_tensor(s)
                if condition=="seismic_only":
                    out,w=model(spec, torch.zeros_like(img),
                                return_gate=True, disable_vision=True)
                elif condition=="vision_only":
                    out,w=model(torch.zeros_like(spec), img,
                                return_gate=True, disable_seismic=True)
                else:
                    out,w=model(spec,img,return_gate=True)
                pred=out.argmax(1).cpu().numpy()
                ys.extend(y.numpy().tolist())
                ps.extend(pred.tolist())
                ds_all.extend(d.numpy().tolist())
                gates.append(w.cpu().numpy())
            gates=np.concatenate(gates,axis=0)
            all_results[condition]=summarize(
                condition,ys,ps,np.array(ds_all),gates
            )

    out_json=OUT/"ablation_metrics.json"
    out_json.write_text(json.dumps(all_results,indent=2))
    print("\nSaved:", out_json)
    print("\n=== KEY ABLATION COMPARISON ===")
    for k,v in all_results.items():
        print(f"{k:15s} Macro F1 = {v['macro_f1']:.4f}")


if __name__=="__main__":
    main()
