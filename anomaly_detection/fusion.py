"""Fixed exploratory fusion with released STgram (its fit may overlap C2)."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from anomaly_detection.splits import read_locked,sha_file

def index(path,key):
    result={}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            k=r[key]
            if k in result:
                raise ValueError(f"Duplicate {key} in {path.name}")
            result[k]=r
    return result

def fit(c2_path,frozen,out):
    rows=read_locked(frozen,"calibration_c2")
    c2=index(c2_path,"clip_id")
    if set(c2)!={r["clip_id"] for r in rows}:
        raise ValueError("C2 membership mismatch")
    groups=defaultdict(list)
    for ref in rows:
        r=c2[ref["clip_id"]]
        for k in ("sha256","machine_type","machine_id"):
            if r[k]!=ref[k]:
                raise ValueError("C2 metadata mismatch")
        v=float(r["score"])
        if v<0 or not math.isfinite(v):
            raise ValueError("Invalid native negative log-probability")
        groups[r["machine_type"]+"/"+r["machine_id"]].append(v)
    params={}
    for k, scores in sorted(groups.items()):
        x=np.log(np.array(scores)+1e-7)
        med=float(np.median(x))
        params[k]=dict(log_median=med,log_scale=max(float(np.median(np.abs(x-med)))*1.4826,.25),
                       sorted_native=sorted(scores))
    with out.open("x") as f:
        json.dump(dict(schema="ee435.stgram_reference_c2.v1",groups=params,
            c2_scores_sha256=sha_file(c2_path),lock_sha256=sha_file(frozen/"lock.json"),
            author_fit_overlap_possible=True),f,indent=2,sort_keys=True)

def combine(local,baseline,global_calibration,out,protocol):
    method=json.loads(protocol.read_text())
    if method["fusion_weights"]!={"local":.5,"stgram":.5}:
        raise ValueError("Unexpected fixed fusion weights")
    if method["inputs"]["archived_stgram_scores"]!=sha_file(baseline) or method["inputs"]["global_calibration"]!=sha_file(global_calibration):
        raise ValueError("Locked STgram score/calibration hash mismatch")
    cal=json.loads(global_calibration.read_text())
    table=index(baseline,"relative_path")
    archive={hashlib.sha256(k.encode()).hexdigest():r for k,r in table.items()}
    clips=index(local,"clip_id")
    with out.open("x",newline="") as f:
        additions=["fused_multi","fused_mean","fused_max","fused_top10","fused_gwrp","fused_single","fused_shuffled","fused_pooled","fused_empirical"]
        w=csv.DictWriter(f,list(next(iter(clips.values())))+additions)
        w.writeheader()
        for key,r in clips.items():
            b=archive[key]
            if b["sha256"]!=r["sha256"]:
                raise ValueError("Local/baseline audio hash differs")
            p=cal["groups"][b["machine_type"]+"/"+b["machine_id"]]
            native=float(b["score"])
            if native<0 or not math.isfinite(native):
                raise ValueError("Invalid archived STgram score")
            gz=(math.log(native+1e-7)-p["log_median"])/p["log_scale"]
            s=p["sorted_native"]
            tail=-math.log((1+sum(x>=native for x in s))/(len(s)+1))
            pairs={"multi":"multi_c2","mean":"mean_c2","max":"max_c2","top10":"top10_c2","gwrp":"gwrp_c2","single":"single_scan_c2","shuffled":"shuffled_c2","pooled":"multi_pooled_c2"}
            for name,col in pairs.items():
                r["fused_"+name]=.5*float(r[col])+.5*gz
            r["fused_empirical"]=.5*float(r["multi_empirical"])+.5*tail
            w.writerow(r)

def main():
    p=argparse.ArgumentParser()
    q=p.add_subparsers(dest="cmd",required=True)
    for label, arguments in [("fit",("c2","frozen","out")),("combine",("local","baseline","global-calibration","out","protocol"))]:
        x=q.add_parser(label)
        for arg in arguments:x.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="fit":fit(a.c2,a.frozen,a.out)
    else:combine(a.local,a.baseline,a.global_calibration,a.out,a.protocol)
if __name__=="__main__":
    main()
