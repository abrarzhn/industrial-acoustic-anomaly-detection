"""Versioned label-free local error artifact and scoring-team reader."""
import csv
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .splits import sha_file

KEYS=("clip_id","machine_type","machine_id","split","sha256","offset","length")

def validate_sequence(starts,errors,first,stride):
    starts=np.asarray(starts)
    score=np.asarray(errors,dtype=np.float32)
    if (score.ndim!=1 or not len(score) or starts.shape!=score.shape
        or not np.array_equal(starts,first+stride*np.arange(len(score)))
        or not np.isfinite(score).all() or np.any(score<0)):
        raise ValueError("Invalid chronological frame grid or squared-error vector")
    return starts.astype(np.int32),score

def write_export(dest, items, cfg, provenance):
    dest=Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    first=(cfg["window_frames"]-cfg["target_frames"])//2
    stride=cfg["stride_frames"]
    rows, starts_all, err_all=[],[],[]
    seen=set()
    offset=0
    for row,starts,errors in items:
        if row["clip_id"] in seen or row["split"]!=provenance["split"]:
            raise ValueError("Repeated clip_id or inconsistent split")
        starts,errors=validate_sequence(starts,errors,first,stride)
        seen.add(row["clip_id"])
        rows.append({k:row[k] for k in KEYS[:-2]} | {"offset":offset,"length":len(starts)})
        offset+=len(starts)
        starts_all.append(starts)
        err_all.append(errors)
    if not rows:
        raise ValueError("No local error arrays")
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=f".{dest.name}-",dir=dest.parent))
    try:
        np.save(stage/"errors.npy",np.concatenate(err_all),allow_pickle=False)
        np.save(stage/"start_frames.npy",np.concatenate(starts_all),allow_pickle=False)
        with (stage/"clips.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,KEYS)
            writer.writeheader()
            writer.writerows(rows)
        descriptor=dict(schema="ee435.local_errors.v1",count=len(rows),n_blocks=offset,
                        quadratic_error="mean over target mel bins and target frames after fit-only normalization",
                        first_start_frame=first,stride_frames=stride,target_frames=cfg["target_frames"],
                        sample_rate=cfg["sample_rate"],hop=cfg["hop"],n_fft=cfg["n_fft"],
                        stft_center=False,window_frames=cfg["window_frames"],clip_samples=cfg["clip_samples"],
                        provenance=provenance,files={n:sha_file(stage/n) for n in
                        ("errors.npy","start_frames.npy","clips.csv")})
        (stage/"artifact.json").write_text(json.dumps(descriptor,sort_keys=True,indent=2)+"\n")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)

def read_export(dest):
    dest=Path(dest)
    schema=json.loads((dest/"artifact.json").read_text())
    if schema["schema"]!="ee435.local_errors.v1" or set(schema["files"])!={"errors.npy","start_frames.npy","clips.csv"}:
        raise ValueError("Not a supported local-error artifact")
    for name,digest in schema["files"].items():
        if sha_file(dest/name)!=digest:
            raise ValueError(f"Artifact integrity mismatch: {name}")
    err=np.load(dest/"errors.npy",allow_pickle=False,mmap_mode="r")
    starts=np.load(dest/"start_frames.npy",allow_pickle=False,mmap_mode="r")
    if err.dtype!=np.float32 or starts.dtype!=np.int32 or err.shape!=starts.shape or err.shape!=(schema["n_blocks"],):
        raise ValueError("Unexpected flat array format")
    with (dest/"clips.csv").open(newline="") as f:
        rdr=csv.DictReader(f)
        if tuple(rdr.fieldnames or ())!=KEYS:
            raise ValueError("Unexpected clip index schema")
        rows=list(rdr)
    offset=0
    seen=set()
    for r in rows:
        begin,length=int(r["offset"]),int(r["length"])
        if begin!=offset or length<1 or offset+length>len(err) or r["clip_id"] in seen or r["split"]!=schema["provenance"]["split"]:
            raise ValueError("Invalid clip index")
        seen.add(r["clip_id"])
        offset+=length
        validate_sequence(starts[begin:offset],err[begin:offset],schema["first_start_frame"],schema["stride_frames"])
        yield r,starts[begin:offset],err[begin:offset]
    if offset!=len(err) or len(rows)!=schema["count"]:
        raise ValueError("Inconsistent artifact totals")
