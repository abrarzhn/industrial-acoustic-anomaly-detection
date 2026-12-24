"""Read only the caller's locked normal manifest; no dataset traversal."""
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from .model import mel_for, windows
from .splits import sha_file

def features(audio_root, rows, cfg):
    mel=mel_for(cfg)
    out=[]
    root=Path(audio_root).resolve()
    with torch.no_grad():
        for row in rows:
            p=(root/row["relative_path"]).resolve()
            if root not in p.parents or sha_file(p)!=row["sha256"]:
                raise ValueError(f"Audio origin or hash mismatch: {row['clip_id']}")
            wave,sr=sf.read(p,frames=cfg["clip_samples"],dtype="float32")
            if sr!=cfg["sample_rate"] or wave.shape!=(cfg["clip_samples"],) or not np.isfinite(wave).all():
                raise ValueError(f"Incompatible waveform: {row['clip_id']}")
            out.append(mel(torch.from_numpy(wave)))
    if not out:
        raise ValueError("No recordings")
    return torch.stack(out)

def fit_statistics(fit):
    # Float64 accumulation. Statistics describe the fitting recordings only.
    total=torch.zeros(fit.shape[1],dtype=torch.float64)
    squared=torch.zeros_like(total)
    for part in fit.split(32):
        x=part.to(torch.float64)
        total+=x.sum(dim=(0,2))
        squared+=x.square().sum(dim=(0,2))
    n=fit.shape[0]*fit.shape[2]
    mean=total/n
    return mean.float(),(squared/n-mean.square()).clamp_min(1e-12).sqrt().float()

def normalize(x,mean,std):
    return (x-mean[None,:,None])/std[None,:,None]

def id_key(row):
    return row["machine_type"]+"/"+row["machine_id"]

def banks(rows, id_index, device):
    return torch.tensor([id_index[id_key(r)] for r in rows],device=device,dtype=torch.long)

def grid(feats,cfg,device):
    result=torch.tensor(list(windows(feats.shape[-1],cfg)),dtype=torch.long,device=device)
    if not result.numel():
        raise ValueError("Audio supplies no complete context window")
    return result

def contexts(feats, clips, starts, frame_offsets):
    # Index only the requested windows; never materialize all overlapping windows.
    return feats.transpose(1,2)[clips[:,None],starts[:,None]+frame_offsets].transpose(1,2).contiguous()
