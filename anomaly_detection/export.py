"""Batched local MSE inference, with holdout use gated by a frozen protocol."""
import argparse
import json
from pathlib import Path
import re

import torch

from .artifact import write_export
from .data import banks, contexts, features, grid, id_key, normalize
from .model import MaskedCNN, target_span
from .splits import CAL, read_locked, sha_file
from .train import deterministic, runtime, select_device

def verify_holdout_release(path, ck_digest, lock_digest):
    if path is None:
        raise ValueError('Holdout export requires a separately frozen release record')
    body=json.loads(path.read_text())
    if (body.get('schema')!='ee435.holdout_release.v1'
        or body.get('checkpoint_sha256')!=ck_digest
        or body.get('frozen_lock_sha256')!=lock_digest
        or body.get('confirm_no_holdout_tuning') is not True
        or not re.fullmatch(r'[0-9a-f]{64}',str(body.get('scoring_protocol_sha256')))):
        raise ValueError('Release does not match checkpoint, split lock and frozen scoring protocol')
    return body

def export(a):
    ck_digest=sha_file(a.checkpoint)
    lock_digest=sha_file(a.frozen/"lock.json")
    release = verify_holdout_release(a.release,ck_digest,lock_digest) if a.split=="holdout" else None
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    prv=ck["provenance"]
    cfg=prv["config"]
    valid_epoch=(1<=ck["epoch"]<=cfg["epochs"]) if prv["selection"]=="normal-validation best" else ck["epoch"]==cfg["epochs"]
    if not valid_epoch or prv["frozen_lock_sha256"]!=lock_digest:
        raise ValueError("Expected frozen run checkpoint from the fixed final epoch and identical split lock")
    deterministic(cfg["seed"])
    device=select_device(a.device)
    if release is not None and (a.protocol is None or sha_file(a.protocol)!=release["scoring_protocol_sha256"]):
        raise ValueError("Frozen protocol bytes must match release")
    if release is not None:
        # The evaluator holds the label manifest. Load only audio routing entries for trained IDs.
        rows=[r for r in read_locked(a.frozen,"holdout_inference") if id_key(r) in prv["id_index"]]
    else:
        rows=read_locked(a.frozen,a.split)
    ck_model=MaskedCNN(cfg,len(prv["id_index"]))
    ck_model.load_state_dict(ck["model"],strict=True)
    ck_model=ck_model.to(device).eval()
    bank=normalize(features(a.audio,rows,cfg),ck["mean"],ck["std"]).to(device)
    ids=banks(rows,prv["id_index"],device)
    starts=grid(bank,cfg,device)
    lo,hi=target_span(cfg)
    offsets=torch.arange(cfg["window_frames"],device=device)
    def records():
        with torch.inference_mode():
            size=len(starts)
            total=len(rows)*size
            errors=[]
            for i in range(0,total,cfg["batch_size"]):
                ix=torch.arange(i,min(i+cfg["batch_size"],total),device=device)
                clips=ix//size
                x=contexts(bank,clips,starts[ix%size],offsets)
                err=(ck_model(x,ids[clips])-x[...,lo:hi]).square().mean(dim=(1,2))
                errors.append(err.cpu())
            errors=torch.cat(errors).reshape(len(rows),size).numpy()
            t=(starts+lo).cpu().numpy()
            yield from ((row,t,err) for row,err in zip(rows,errors))
    write_export(a.out,records(),cfg,dict(split=a.split,checkpoint_sha256=ck_digest,
        lock_sha256=lock_digest,git_commit=prv["git_commit"],epoch=ck["epoch"],runtime=runtime(device),
        release_sha256=sha_file(a.release) if release is not None else None,
        scoring_protocol_sha256=release["scoring_protocol_sha256"] if release is not None else None,
        exporter_source_sha256=sha_file(Path(__file__))))
    print(f"Exported {len(rows)} recordings × {len(starts)} chronological blocks from {a.split}")

def main():
    p=argparse.ArgumentParser()
    for name in ("checkpoint","frozen","audio","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--split",choices=("validation",)+CAL+("holdout",),required=True)
    p.add_argument("--release",type=Path)
    p.add_argument("--protocol",type=Path)
    p.add_argument("--device",default="cpu")
    export(p.parse_args())
if __name__=="__main__":
    main()
