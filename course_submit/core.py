"""Strict manifests, immutable score joins, and Lecture 7 CSVs."""
import csv
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
import re

TYPES=("ToyCar","ToyConveyor","fan","pump","slider","valve")
DEV={t: (1,2,3,4) if t=="ToyCar" else (1,2,3) if t=="ToyConveyor" else (0,2,4,6) for t in TYPES}
EVAL={t: (5,6,7) if t=="ToyCar" else (4,5,6) if t=="ToyConveyor" else (1,3,5) for t in TYPES}
EXPECTED={"development":(10868,DEV),"official":(7103,EVAL)}
FACTORS={"fan":0,"pump":1,"slider":2,"valve":3,"ToyCar":4,"ToyConveyor":5}
ID=re.compile(r"id_[0-9]{2}")
HEX=re.compile(r"[0-9a-f]{64}")
SAFE=re.compile(r"[A-Za-z0-9_.-]+")
NUMBER=re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
EMBEDDED_ID=re.compile(r"(?:^|_)(id_[0-9]{2})(?:_|\.)")
DIRECTION="higher_is_more_anomalous"
PROFILES=("archived","representation")

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def archive_map():
    m={}
    for t in TYPES:
        for n in sorted(set(DEV[t]+EVAL[t])):
            m[f"{t}/id_{n:02}"]=FACTORS[t]*7+n-int(t.startswith("Toy"))
    if len(m)!=41 or set(m.values())!=set(range(41)):
        raise ValueError("Invalid historical class mapping")
    return m

def unpack(row,cohort):
    p=row["relative_path"]
    pp=PurePosixPath(p)
    parts=pp.parts
    if (pp.is_absolute() or str(pp)!=p or not parts or
        any(n in (".","..") or not SAFE.fullmatch(n) for n in parts) or pp.suffix.lower()!=".wav"):
        raise ValueError(f"Unsafe or non-audio path: {p}")
    if cohort in EXPECTED:
        pre="(?:normal|anomaly)_" if cohort=="development" else ""
        match=re.fullmatch(pre+r"(id_[0-9]{2})_[0-9]+\.wav",pp.name)
        if len(parts)!=3 or parts[1]!="test" or not match:
            raise ValueError(f"Wrong {cohort} path: {p}")
        machine,mid=parts[0],match[1]
    else:
        machine,mid=row["machine_type"],row["machine_id"]
    if not isinstance(machine,str) or not isinstance(mid,str) or machine not in TYPES or not ID.fullmatch(mid):
        raise ValueError(f"Unsupported machine/ID syntax: {machine}/{mid}")
    if any(k in row and row[k]!=v for k,v in (("machine_type",machine),("machine_id",mid))):
        raise ValueError("Explicit metadata contradicts official path")
    embedded=EMBEDDED_ID.findall(pp.name)
    if embedded and set(embedded)!={mid}:
        raise ValueError(f"Basename and requested ID disagree: {p}")
    sha=row["sha256"]
    if not isinstance(sha,str) or not HEX.fullmatch(sha):
        raise ValueError(f"Missing SHA-256: {p}")
    return {"relative_path":p,"filename":pp.name,"machine_type":machine,"machine_id":mid,"sha256":sha}

def manifest(path,cohort):
    doc=json.loads(Path(path).read_text())
    if cohort not in (*EXPECTED,"instructor"):
        raise ValueError("Unknown cohort")
    if not isinstance(doc,dict) or not isinstance(doc.get("files"),list):
        raise ValueError("Expected object with files list")
    if cohort=="official" and doc.get("record")!=3841772:
        raise ValueError("Official cohort requires Zenodo record 3841772")
    rows={}
    seen=set()
    for row in doc["files"]:
        r=unpack(row,cohort)
        key=r["relative_path"]
        identity=(r["machine_type"],r["machine_id"],r["filename"])
        if key in rows or identity in seen:
            raise ValueError(f"Duplicate path or per-ID basename: {key}")
        rows[key]=r;seen.add(identity)
    expected_ids={(r["machine_type"],r["machine_id"]) for r in rows.values()}
    if cohort in EXPECTED:
        count,ids=EXPECTED[cohort]
        if len(rows)!=count or expected_ids!={(m,f"id_{i:02}") for m,ix in ids.items() for i in ix}:
            raise ValueError("Incomplete documented cohort")
    elif not rows:
        raise ValueError("Empty instructor manifest")
    return rows

def as_number(s,nonnegative=True):
    if not isinstance(s,str) or not NUMBER.fullmatch(s):
        raise ValueError(f"Invalid numeric score: {s!r}")
    x=float(s)
    if not math.isfinite(x) or (nonnegative and x<0):
        raise ValueError("Nonfinite or negative score for the frozen negative-log-probability profile")
    return x

def read_scores(path,rows):
    out={}
    with Path(path).open(newline="",encoding="utf-8") as f:
        rdr=csv.DictReader(f,strict=True)
        fields=rdr.fieldnames or []
        if len(set(fields))!=len(fields) or not {"relative_path","sha256","score"}<=set(fields):
            raise ValueError("Score table needs unique relative_path/sha256/score columns")
        for r in rdr:
            p=r["relative_path"]
            if None in r or None in r.values() or p in out or p not in rows or r["sha256"]!=rows[p]["sha256"]:
                raise ValueError(f"Bad score row, path, or SHA-256: {p}")
            out[p]=as_number(r["score"])
    if out.keys()!=rows.keys():
        raise ValueError(f"Missing scored clips: {len(rows.keys()-out.keys())}")
    return out

def score_name(r):
    return f"anomaly_score_{r['machine_type']}_{r['machine_id']}.csv"

def groups(rows):
    out={}
    for p,r in sorted(rows.items()):
        out.setdefault(score_name(r),{})[r["filename"]]=p
    return out

def write_submission(dest,rows,scored):
    if rows.keys()!=scored.keys() or any(not math.isfinite(x) or x<0 for x in scored.values()):
        raise ValueError("Invalid scored clip set or values")
    dest=Path(dest)
    dest.mkdir(exist_ok=False,parents=True)
    for file,members in sorted(groups(rows).items()):
        with (dest/file).open("x",newline="",encoding="ascii") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerows((n,format(scored[p],".17g")) for n,p in sorted(members.items()))
    return verify_submission(dest,rows,scored)

def verify_submission(path,rows,reference=None):
    path=Path(path)
    files=groups(rows)
    if {p.name for p in path.iterdir()}!=set(files):
        raise ValueError("Wrong filenames, missing or extra IDs, or non-CSV files")
    observed={}
    for name,expected in files.items():
        f=path/name
        if not f.is_file() or f.is_symlink():
            raise ValueError("Score member is not a regular file")
        seen=set()
        with f.open(newline="",encoding="ascii") as fp:
            for r in csv.reader(fp,strict=True):
                if len(r)!=2 or r[0] not in expected or r[0] in seen:
                    raise ValueError("CSV row not a unique headerless filename,score pair")
                seen.add(r[0]); p=expected[r[0]]
                observed[p]=as_number(r[1])
                if reference is not None and observed[p]!=reference[p]:
                    raise ValueError(f"Score direction or value differs from frozen source: {p}")
        if seen!=set(expected):
            raise ValueError(f"Incomplete WAV coverage in {name}")
    return observed
