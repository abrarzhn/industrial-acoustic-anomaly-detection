"""Portable normal-only waveform scoring; a post-course synthetic demonstration.

The signal generator is deliberately a simplified example, not a simulator of
specific machines or a reproduction of DCASE results.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import roc_auc_score
from advanced_research.acoustics import describe
from competitive.scoring import native_family, normal_location_scale, normalize

SAMPLE_RATE = 16000
SCORE = "native_diag_mahalanobis"


def waveform(rng, frequency, fault=False):
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    # Vary rotation frequency, phase, amplitude and sensor noise for every clip.
    f = frequency + rng.normal(0, 8)
    amp = rng.uniform(.13, .38)
    x = amp*(np.sin(2*np.pi*f*t+rng.uniform(0,2*np.pi))
             + .35*np.sin(4*np.pi*f*t+rng.uniform(0,2*np.pi)))
    x += rng.normal(0, rng.uniform(.025,.08), len(t))
    if fault:
        # One toy abnormality: intermittent higher-frequency ringing.
        offset = rng.uniform(.12,.70)
        envelope = np.exp(-((t-offset)/.045)**2)
        x += rng.uniform(.14,.28)*envelope*np.sin(2*np.pi*2800*t)
    return x


def features(x):
    values = describe(x)
    # Log-amplitude is only one feature; spectral shape and periodicity remain.
    values["rms"] = np.log(max(values["rms"], 1e-8))
    vector = np.array(list(values.values()), dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite features")
    return vector


def run(seed=42):
    # Independent generators for each split and machine, no evaluation labels
    # participate in feature normalization, model fitting or thresholding.
    seeds = np.random.SeedSequence(seed).spawn(8)
    result = []
    for i, (machine, frequency) in enumerate([("motor-A", 300), ("motor-B", 750)]):
        fit_rng, cal_rng, normal_rng, fault_rng = [np.random.default_rng(s) for s in seeds[4*i:4*i+4]]
        fit = np.stack([features(waveform(fit_rng,frequency)) for _ in range(80)])
        cal = np.stack([features(waveform(cal_rng,frequency)) for _ in range(60)])
        normal = np.stack([features(waveform(normal_rng,frequency)) for _ in range(60)])
        fault = np.stack([features(waveform(fault_rng,frequency,True)) for _ in range(60)])
        cal_scores = native_family(fit,cal)[SCORE]
        center, scale = normal_location_scale(cal_scores,"normal_calibration")
        threshold = float(np.quantile(normalize(cal_scores,center,scale),.95))
        scores = normalize(native_family(fit,np.vstack([normal,fault]))[SCORE],center,scale)
        labels = np.r_[np.zeros(len(normal)),np.ones(len(fault))]
        result.append(dict(machine=machine, fit=len(fit), calibration=len(cal), normal=len(normal),
                           synthetic_faults=len(fault),
                           roc_auc=float(roc_auc_score(labels,scores)),
                           pauc_01=float(roc_auc_score(labels,scores,max_fpr=.1)),
                           threshold=threshold, test_normal_flag_rate=float(np.mean(scores[:len(normal)]>threshold)),
                           synthetic_fault_flag_rate=float(np.mean(scores[len(normal):]>threshold))))
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    print("SYNTHETIC SIGNALS ONLY; not a DCASE performance claim.")
    print(json.dumps(run(a.seed),indent=2))
