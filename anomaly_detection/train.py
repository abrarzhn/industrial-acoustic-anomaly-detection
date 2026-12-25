"""Seeded, normal-only CNN pilot. Final checkpoint is fixed epoch, independent of test labels."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import traceback

import numpy as np
import torch
import torchaudio
import soundfile

from .data import features, fit_statistics, normalize, id_key, banks, grid, contexts
from .model import MaskedCNN, target_span
from .splits import read_locked, sha_file, encode

def utc():
    return datetime.now(timezone.utc).isoformat()

def runtime(device):
    info=dict(python=platform.python_version(),torch=str(torch.__version__),torchaudio=torchaudio.__version__,
              numpy=np.__version__,soundfile=soundfile.__version__,cuda=torch.version.cuda,
              cudnn=torch.backends.cudnn.version(),platform=platform.platform(),
              CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),device=str(device))
    if device.type=="cuda":
        info["gpu"]=torch.cuda.get_device_name(device)
    return info

def deterministic(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def select_device(name):
    device=torch.device(name)
    if device.type=="cuda":
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0","1"} or str(device)!="cuda:0":
            raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly one assigned physical GPU (0 or 1) and --device cuda:0")
    elif str(device)!="cpu":
        raise ValueError("Use cpu for local smoke tests or cuda:0 for the assigned server")
    return device

def evaluate(model, bank, clip_ids, starts, cfg, split_rows, device):
    model.eval()
    lo,hi=target_span(cfg)
    offsets=torch.arange(cfg["window_frames"],device=device)
    # Batches may cross clip boundaries; reshape ordered results after all batches.
    errs=[]
    n=len(clip_ids)*len(starts)
    with torch.inference_mode():
        for i in range(0,n,cfg["batch_size"]):
            idx=torch.arange(i,min(i+cfg["batch_size"],n),device=device)
            clips=idx//len(starts)
            x=contexts(bank,clips,starts[idx%len(starts)],offsets)
            errs.append((model(x,clip_ids[clips])-x[...,lo:hi]).square().mean(dim=(1,2)))
        scores=torch.cat(errs).reshape(len(clip_ids),len(starts)).mean(dim=1,dtype=torch.float64).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite normal validation MSE")
    by_type={m:float(np.mean([v for v,r in zip(scores,split_rows) if r["machine_type"]==m]))
             for m in sorted({r["machine_type"] for r in split_rows})}
    return float(scores.mean()),by_type

def atomic_checkpoint(out,name,payload):
    path=out/name
    temp=path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)

def train(a):
    began=time.monotonic()
    cfg=json.loads(a.config.read_text())
    deterministic(cfg["seed"])
    device=select_device(a.device)
    a.out.mkdir(parents=True,exist_ok=False)
    def log(**event):
        event.update(utc=utc(),seconds=round(time.monotonic()-began,3))
        line=json.dumps(event,allow_nan=False)
        with (a.out/"events.jsonl").open("a") as f:
            f.write(line+"\n")
        print(line,flush=True)
    def check_time():
        if time.monotonic()-began > cfg["max_seconds"]:
            raise TimeoutError("Pilot time budget exceeded")
    try:
        lock_hash=sha_file(a.frozen/"lock.json")
        fit, val=(read_locked(a.frozen,k) for k in ("fit","validation"))
        if {r["sha256"] for r in fit}&{r["sha256"] for r in val}:
            raise ValueError("Fit and validation overlap")
        ids={k:i for i,k in enumerate(sorted({id_key(r) for r in fit}))}
        revision=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,check=False)
        patience=cfg.get("validation_patience",0)
        provenance=dict(config=cfg,frozen_lock_sha256=lock_hash,config_sha256=sha_file(a.config),
                        id_index=ids,runtime=runtime(device),seed=cfg["seed"],
                        git_commit=a.revision or (revision.stdout.strip() if revision.returncode==0 else None),
                        artifacts_used=["fit.json","validation.json"],selection="normal-validation best" if patience else "fixed epoch",
                        deterministic_algorithms=True,tf32=False,started_utc=utc())
        (a.out/"provenance.json").write_bytes(encode(provenance))
        log(event="precompute_start",fit_clips=len(fit),validation_clips=len(val),n_ids=len(ids))
        fit_feats=features(a.audio,fit,cfg)
        mean,std=fit_statistics(fit_feats)
        fit_bank=normalize(fit_feats,mean,std).to(device)
        del fit_feats
        val_bank=normalize(features(a.audio,val,cfg),mean,std).to(device)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.isfinite(fit_bank).all():
            raise ValueError("Nonfinite fit preprocessing")
        fit_ids,val_ids=banks(fit,ids,device),banks(val,ids,device)
        starts=grid(fit_bank,cfg,device)
        offsets=torch.arange(cfg["window_frames"],device=device)
        groups=[np.flatnonzero([ids[id_key(r)]==i for r in fit]) for i in range(len(ids))]
        model=MaskedCNN(cfg,len(ids)).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"])
        lo,hi=target_span(cfg)
        val0, by_type=evaluate(model,val_bank,val_ids,starts,cfg,val,device)
        n_params=sum(p.numel() for p in model.parameters())
        log(event="epoch",epoch=0,validation_mse=val0,validation_by_type=by_type,
            validation_blocks=len(val)*len(starts),parameters=n_params)
        best_mse=float("inf")
        best_epoch=0
        for epoch in range(1,cfg["epochs"]+1):
            check_time()
            model.train()
            rng=np.random.default_rng(np.random.SeedSequence([cfg["seed"],epoch]))
            n=cfg["blocks_per_epoch"]
            gid=rng.integers(len(ids),size=n)
            clip_index=np.empty(n,dtype=np.int64)
            for i,group in enumerate(groups):
                members=np.flatnonzero(gid==i)
                clip_index[members]=rng.choice(group,size=len(members))
            t_index=rng.integers(len(starts),size=n)
            train_clips=torch.from_numpy(clip_index).to(device)
            train_starts=starts[torch.from_numpy(t_index).to(device)]
            running=0.
            for i in range(0,n,cfg["batch_size"]):
                check_time()
                clips=train_clips[i:i+cfg["batch_size"]]
                x=contexts(fit_bank,clips,train_starts[i:i+cfg["batch_size"]],offsets)
                y=x[...,lo:hi]
                opt.zero_grad(set_to_none=True)
                loss=(model(x,fit_ids[clips])-y).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss at epoch {epoch} offset {i}")
                loss.backward()
                opt.step()
                running+=loss.item()*len(clips)
            val_mse, by_type=evaluate(model,val_bank,val_ids,starts,cfg,val,device)
            state=dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                       mean=mean,std=std,provenance=provenance)
            atomic_checkpoint(a.out,"latest.pt",state)
            if val_mse<best_mse:
                best_mse,best_epoch=val_mse,epoch
                if patience:
                    atomic_checkpoint(a.out,"best.pt",state)
            log(event="epoch",epoch=epoch,train_mse=running/n,validation_mse=val_mse,
                validation_by_type=by_type,validation_blocks=len(val)*len(starts),fit_sampled_blocks=n)
            if patience and epoch-best_epoch>=patience:
                log(event="early_stop",epoch=epoch,best_epoch=best_epoch)
                break
        check_time()
        selected_epoch,selected_mse=(best_epoch,best_mse) if patience else (epoch,val_mse)
        (a.out/("best.pt" if patience else "latest.pt")).rename(a.out/"final.pt")
        (a.out/"final.pt").chmod(0o444)
        summary=dict(epochs=epoch,selected_epoch=selected_epoch,initial_validation_mse=val0,final_validation_mse=selected_mse,
            validation_relative_reduction=1-selected_mse/val0,parameter_count=n_params,final_checkpoint_sha256=sha_file(a.out/"final.pt"),
            learning_observed=selected_mse<val0,seconds=time.monotonic()-began,
            peak_gpu_tensor_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
            normal_fit=len(fit),normal_validation=len(val),scored_validation_blocks=len(val)*len(starts),finished_utc=utc())
        (a.out/"summary.json").write_bytes(encode(summary))
        log(event="complete", **{k:v for k,v in summary.items() if k!="seconds"})
    except Exception as exc:
        (a.out/"failure.txt").write_text(traceback.format_exc())
        log(event="failure",error=type(exc).__name__,message=str(exc))
        raise

def main():
    p=argparse.ArgumentParser()
    for name in ("config","frozen","audio","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--revision")
    train(p.parse_args())

if __name__=="__main__":
    main()
