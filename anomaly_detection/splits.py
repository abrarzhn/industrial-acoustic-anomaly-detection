"""Immutable normal-only pilot splits and separately held evaluation metadata."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import re

FIT = ("fit", "validation")
CAL = ("calibration_c1", "calibration_c2")
LABELS = ("holdout_inference", "holdout_labels")

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()

def validate(row, source):
    machine, mid, name = (row[k] for k in ("machine_type","machine_id","relative_path"))
    if not re.fullmatch(r"[A-Za-z]+",machine) or not re.fullmatch(r"id_\d\d",mid):
        raise ValueError(f"Invalid machine metadata: {machine}/{mid}")
    condition="normal" if source=="train" else "(normal|anomaly)"
    if not re.fullmatch(f"{machine}/{source}/{condition}_{mid}"+r"_\d+\.wav",name):
        raise ValueError(f"Unexpected recording origin or ID: {name}")
    if not re.fullmatch(r"[a-f0-9]{64}",row["sha256"]):
        raise ValueError(f"Invalid file hash: {name}")

def clean(row, split):
    # Keep the official relative WAV path private to the inference manifest.
    return {k:row[k] for k in ("relative_path","sha256","machine_type","machine_id")} | {
        "clip_id":sha_bytes(row["relative_path"].encode()), "split":split}

def split_paths(normal, seed):
    groups=defaultdict(list)
    names, hashes=set(),set()
    for row in normal:
        validate(row,"train")
        name,h=row["relative_path"],row["sha256"]
        if name in names or h in hashes:
            raise ValueError(f"Repeated recording path or bytes: {name}")
        names.add(name)
        hashes.add(h)
        groups[row["machine_type"],row["machine_id"]].append(row)
    out={k:[] for k in FIT+CAL}
    for group in sorted(groups):
        ordered=sorted(groups[group],key=lambda x:sha_bytes(f"split-v1:{seed}:{x['relative_path']}".encode()))
        n=len(ordered)
        v, c = n//10, 15*n//100
        f = n-v-2*c
        if not (f and v and c):
            raise ValueError(f"Not enough recordings for four splits: {group}")
        for split, part in zip(FIT+CAL,(ordered[:f],ordered[f:f+v],ordered[f+v:f+v+c],ordered[f+v+c:])):
            out[split].extend(clean(r,split) for r in part)
    if not groups:
        raise ValueError("No normal recordings")
    return out

def freeze(normal, test, seed, output):
    splits=split_paths(normal,seed)
    hashes={r["sha256"] for r in normal}
    seen_path=set()
    inference, labels=[],[]
    for r in sorted(test,key=lambda x:x["relative_path"]):
        validate(r,"test")
        name=r["relative_path"]
        if r["sha256"] in hashes or name in seen_path:
            raise ValueError(f"Train/holdout hash overlap or duplicated holdout file: {name}")
        seen_path.add(name)
        c=clean(r,"holdout")
        inference.append(c)
        labels.append({k:c[k] for k in ("clip_id","relative_path","machine_type","machine_id","sha256")} | {
            "label":int(Path(name).name.startswith("anomaly_"))})
    classes=defaultdict(set)
    for r in labels:
        classes[r["machine_type"],r["machine_id"]].add(r["label"])
    if not classes or any(v!={0,1} for v in classes.values()):
        raise ValueError("Holdout needs both classes in each machine ID")
    all_manifests=splits | dict(zip(LABELS,(inference,labels)))
    output.mkdir(parents=True,exist_ok=False)
    files={}
    for split,rows in all_manifests.items():
        data=encode(rows)
        path=output/(split+".json")
        path.write_bytes(data)
        path.chmod(0o444)
        files[split]={"sha256":sha_bytes(data),"count":len(rows)}
    p=output/"lock.json"
    p.write_bytes(encode({"version":1,"seed":seed,"files":files,
        "grouping":"one official WAV per recording; exact byte duplicates rejected across normal splits and holdout",
        "holdout":"full existing labeled DCASE development test split; previously scored by reference only"}))
    p.chmod(0o444)
    return files

def read_locked(root, split):
    if split not in FIT+CAL+LABELS:
        raise ValueError(f"Invalid split: {split}")
    m=json.loads((root/"lock.json").read_text())
    raw=(root/(split+".json")).read_bytes()
    if sha_bytes(raw)!=m["files"][split]["sha256"]:
        raise ValueError(f"Manifest integrity mismatch: {split}")
    rows=json.loads(raw)
    if len(rows)!=m["files"][split]["count"]:
        raise ValueError(f"Manifest count mismatch: {split}")
    if split in FIT+CAL:
        for row in rows:
            validate(row,"train")
            if row["split"]!=split or "label" in row:
                raise ValueError(f"Wrong normal manifest row for {split}")
    return rows

def main():
    p=argparse.ArgumentParser()
    for name in ("config","train","baseline-test","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    normal=json.loads(a.train.read_text())["files"]
    test=json.loads(a.baseline_test.read_text())["files"]
    for r in test:
        r["machine_type"]=r["relative_path"].split("/")[0]
        r["machine_id"]="_".join(Path(r["relative_path"]).stem.split("_")[1:3])
    if len(test)!=10868 or len({(r["machine_type"],r["machine_id"]) for r in test})!=23:
        raise ValueError("Expected complete, previously verified development test set")
    counts=Counter((r["machine_type"],r["machine_id"]) for r in normal)
    if set(counts)!={(m,"id_"+mid) for m in cfg["types"] for mid in (
        ("01","02","03") if m=="ToyConveyor" else ("01","02","03","04") if m=="ToyCar" else ("00","02","04","06"))} or set(counts.values())!={cfg["normal_clips_per_id"]}:
        raise ValueError("Incomplete normal pilot subset")
    print(json.dumps(freeze(normal,test,cfg["seed"],a.out),indent=2))
if __name__=="__main__":
    main()
