"""Label-free chronological scoring and two-bank calibration of local MSE."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .artifact import read_export
from .splits import CAL, encode, sha_file


DURATIONS = (1, 2, 4, 8)
SINGLE_DURATION = 4
GWRP_DECAY = 0.9
MAD_MULTIPLIER = 1.4826
MAD_FLOOR = 1e-6
SHUFFLE_DOMAIN = b"ee435.local-scoring.shuffle.v1\0"
CALIBRATION_SCHEMA = "ee435.local_calibration.v1"
SCORE_SCHEMA = "ee435.local_score_matrix.v1"
GRID_FIELDS = ("first_start_frame", "stride_frames", "target_frames", "sample_rate",
               "hop", "n_fft", "stft_center", "window_frames", "clip_samples")
NATIVE_METRICS = ("mean", "max", "top10", "gwrp", "single_scan", "multi_raw")
SCORE_FIELDS = (
    "clip_id", "sha256", *NATIVE_METRICS, "multi_c1", "multi_c2", "shuffled_c2",
    *(f"{metric}_c2" for metric in NATIVE_METRICS), "single_scan_c1",
    "multi_pooled_c1", "multi_pooled_c2", "multi_empirical", "shuffled_c1",
)


def algorithm():
    return {
        "duration_blocks": list(DURATIONS),
        "single_duration_blocks": SINGLE_DURATION,
        "gwrp_decay": GWRP_DECAY,
        "top10_rounding": "ceil",
        "mad_multiplier": MAD_MULTIPLIER,
        "mad_floor": MAD_FLOOR,
        "c1": "robust z of per-duration clip maxima",
        "c2": "unclipped robust z of the clip-level score",
        "empirical": "negative log of (1 + count(calibration_score >= score)) / (n + 1)",
        "shuffle": "sort block indices by SHA256(domain || clip_id bytes || uint64be(index))",
        "shuffle_domain_hex": SHUFFLE_DOMAIN.hex(),
    }


def _errors(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected a nonempty, finite, nonnegative local-error sequence")
    return values


def pool(errors):
    """The four order-independent baselines on identical block errors."""
    ranked = np.sort(_errors(errors))[::-1]
    weights = GWRP_DECAY ** np.arange(len(ranked))
    top_count = (len(ranked) + 9) // 10
    return {
        "mean": float(ranked.mean()),
        "max": float(ranked[0]),
        "top10": float(ranked[:top_count].mean()),
        "gwrp": float(np.dot(ranked, weights) / weights.sum()),
    }


def scan_maxima(errors):
    """Maximum contiguous rolling mean at each feasible duration, within one clip."""
    values = _errors(errors)
    return {
        duration: float(np.lib.stride_tricks.sliding_window_view(values, duration).mean(axis=1).max())
        for duration in DURATIONS if duration <= len(values)
    }


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def shuffle_errors(errors, clip_id):
    """Permute one clip by a fixed rule independent of row order and runtime RNG."""
    if not _is_sha256(clip_id):
        raise ValueError("Expected a SHA-256 clip_id for the shuffle")
    values = _errors(errors)
    prefix = SHUFFLE_DOMAIN + bytes.fromhex(clip_id)
    order = sorted(range(len(values)), key=lambda i: hashlib.sha256(prefix + i.to_bytes(8, "big")).digest())
    return values[order]


@dataclass
class ClipMetrics:
    clip_id: str
    sha256: str
    machine: tuple[str, str]
    native: dict[str, float]
    maxima: dict[int, float]
    shuffled_maxima: dict[int, float]


def _measure(artifact):
    clips = []
    for clip, _, errors in read_export(artifact):
        clip_id, wav_hash = clip["clip_id"], clip["sha256"]
        if not _is_sha256(clip_id) or not _is_sha256(wav_hash):
            raise ValueError("Expected SHA-256 clip_id and WAV sha256")
        machine = (clip["machine_type"], clip["machine_id"])
        if not all(machine):
            raise ValueError(f"Missing machine identity for {clip_id}")
        maxima = scan_maxima(errors)
        if SINGLE_DURATION not in maxima:
            raise ValueError(f"Fixed-duration comparison requires at least {SINGLE_DURATION} blocks: {clip_id}")
        native = pool(errors) | {"single_scan": maxima[SINGLE_DURATION], "multi_raw": max(maxima.values())}
        shuffled = scan_maxima(shuffle_errors(errors, clip_id))
        clips.append(ClipMetrics(clip_id, wav_hash, machine, native, maxima, shuffled))
    if not clips:
        raise ValueError("Local-error artifact contains no clips")
    return clips


def _metadata(artifact):
    descriptor_path = Path(artifact) / "artifact.json"
    descriptor = json.loads(descriptor_path.read_bytes())
    provenance = descriptor["provenance"]
    for key in ("checkpoint_sha256", "lock_sha256"):
        if not _is_sha256(provenance.get(key)):
            raise ValueError(f"Missing or invalid artifact {key}")
    return provenance, {key: descriptor[key] for key in GRID_FIELDS}, sha_file(descriptor_path)


def _require_source(provenance, grid, parameters):
    if provenance["checkpoint_sha256"] != parameters["checkpoint_sha256"]:
        raise ValueError("Local-error artifact checkpoint differs from calibration")
    if provenance["lock_sha256"] != parameters["frozen_lock_sha256"]:
        raise ValueError("Local-error artifact split lock differs from calibration")
    if grid != parameters["grid"]:
        raise ValueError("Local-error artifact frame grid differs from calibration")


def _robust(values):
    values = np.asarray(values, dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return {"median": median, "scale": max(MAD_MULTIPLIER * mad, MAD_FLOOR), "count": len(values)}


def _z(value, parameters):
    median, scale = parameters["median"], parameters["scale"]
    if not math.isfinite(median) or not math.isfinite(scale) or scale < MAD_FLOOR:
        raise ValueError("Invalid robust calibration location or scale")
    return (value - median) / scale


def _fit_durations(clips, attribute):
    banks = defaultdict(list)
    for clip in clips:
        for duration, value in getattr(clip, attribute).items():
            banks[str(duration)].append(value)
    return {duration: _robust(values) for duration, values in banks.items()}


def _multi(maxima, duration_parameters):
    if any(str(duration) not in duration_parameters for duration in maxima):
        raise ValueError("Clip duration has no corresponding C1 calibration")
    return max(_z(value, duration_parameters[str(duration)]) for duration, value in maxima.items())


def _score_c1(clip, parameters):
    durations = parameters["c1_durations"]
    return {
        "single_scan_c1": _z(clip.maxima[SINGLE_DURATION], durations[str(SINGLE_DURATION)]),
        "multi_c1": _multi(clip.maxima, durations),
        "shuffled_c1": _multi(clip.shuffled_maxima, parameters["c1_shuffled_durations"]),
    }


def _fit_group(c1, c2):
    parameters = {
        "c1_count": len(c1),
        "c2_count": len(c2),
        "c1_durations": _fit_durations(c1, "maxima"),
        "c1_shuffled_durations": _fit_durations(c1, "shuffled_maxima"),
    }
    c2_metrics = [clip.native | _score_c1(clip, parameters) for clip in c2]
    parameters["c2_scores"] = {metric: _robust([row[metric] for row in c2_metrics])
                               for metric in (*NATIVE_METRICS, "multi_c1", "shuffled_c1")}
    parameters["c2_multi_empirical"] = sorted(row["multi_c1"] for row in c2_metrics)
    return parameters


def _normal_groups(clips):
    groups = defaultdict(list)
    for clip in clips:
        groups[clip.machine].append(clip)
    return groups


def _require_disjoint_banks(c1, c2):
    first_hashes = {clip.sha256 for clip in c1}
    second_hashes = {clip.sha256 for clip in c2}
    if len(first_hashes) != len(c1) or len(second_hashes) != len(c2):
        raise ValueError("Repeated WAV bytes within a calibration bank")
    if first_hashes & second_hashes or {clip.clip_id for clip in c1} & {clip.clip_id for clip in c2}:
        raise ValueError("Recording overlap between C1 and C2 calibration banks")


def fit_calibration(c1_artifact, c2_artifact):
    """Fit duration scales only on C1 and final score scales only on C2."""
    c1_meta, grid, c1_hash = _metadata(c1_artifact)
    c2_meta, c2_grid, c2_hash = _metadata(c2_artifact)
    if (c1_meta["split"], c2_meta["split"]) != CAL:
        raise ValueError("Calibration requires calibration_c1 and calibration_c2 in that order")
    parameters = {
        "schema": CALIBRATION_SCHEMA,
        "algorithm": algorithm(),
        "scorer_source_sha256": sha_file(Path(__file__)),
        "checkpoint_sha256": c1_meta["checkpoint_sha256"],
        "frozen_lock_sha256": c1_meta["lock_sha256"],
        "calibration_inputs": dict(zip(CAL, (c1_hash, c2_hash))),
        "grid": grid,
    }
    _require_source(c2_meta, c2_grid, parameters)
    c1, c2 = _measure(c1_artifact), _measure(c2_artifact)
    _require_disjoint_banks(c1, c2)
    c1_groups, c2_groups = _normal_groups(c1), _normal_groups(c2)
    if set(c1_groups) != set(c2_groups):
        raise ValueError("C1 and C2 have different machine identities")
    parameters["machines"] = [
        {"machine_type": machine[0], "machine_id": machine[1],
         **_fit_group(c1_groups[machine], c2_groups[machine])}
        for machine in sorted(c1_groups)
    ]
    pooled_c1 = _fit_durations(c1, "maxima")
    parameters["pooled"] = {
        "c1_durations": pooled_c1,
        "c2_multi": _robust([_multi(clip.maxima, pooled_c1) for clip in c2]),
    }
    return parameters


def _score_clip(clip, machine, pooled):
    c1_scores = _score_c1(clip, machine)
    c2_parameters = machine["c2_scores"]
    c2_scores = {f"{key}_c2": _z(value, c2_parameters[key]) for key, value in clip.native.items()}
    multi_c1 = c1_scores["multi_c1"]
    baseline = machine["c2_multi_empirical"]
    tail = len(baseline) - int(np.searchsorted(baseline, multi_c1, side="left"))
    pooled_c1 = _multi(clip.maxima, pooled["c1_durations"])
    scores = clip.native | c1_scores | c2_scores | {
        "multi_c2": _z(multi_c1, c2_parameters["multi_c1"]),
        "shuffled_c2": _z(c1_scores["shuffled_c1"], c2_parameters["shuffled_c1"]),
        "multi_pooled_c1": pooled_c1,
        "multi_pooled_c2": _z(pooled_c1, pooled["c2_multi"]),
        "multi_empirical": -math.log((1 + tail) / (1 + len(baseline))),
    }
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"Nonfinite score for {clip.clip_id}")
    return {"clip_id": clip.clip_id, "sha256": clip.sha256, **scores}


def _score_export(artifact, parameters, metadata):
    if parameters.get("schema") != CALIBRATION_SCHEMA or parameters.get("algorithm") != algorithm():
        raise ValueError("Unsupported local calibration schema or algorithm")
    provenance, grid, descriptor_hash = metadata
    _require_source(provenance, grid, parameters)
    split = provenance["split"]
    if split in CAL and descriptor_hash != parameters["calibration_inputs"][split]:
        raise ValueError("Scored calibration artifact differs from the fitted calibration input")
    machines = {(row["machine_type"], row["machine_id"]): row for row in parameters["machines"]}
    if not machines or len(machines) != len(parameters["machines"]):
        raise ValueError("Empty or repeated calibration machine identities")
    rows = []
    for clip in _measure(artifact):
        if clip.machine not in machines:
            raise ValueError(f"Unsupported machine identity: {clip.machine}")
        rows.append(_score_clip(clip, machines[clip.machine], parameters["pooled"]))
    return rows


def score_export(artifact, parameters):
    """Return one finite row per clip in artifact order without refitting."""
    return _score_export(artifact, parameters, _metadata(artifact))


def _write_scores(artifact, calibration, output):
    parameters = json.loads(calibration.read_bytes())
    metadata = _metadata(artifact)
    rows = _score_export(artifact, parameters, metadata)
    provenance, _, descriptor_hash = metadata
    sidecar = output.with_suffix(output.suffix + ".json")
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"Output CSV and sidecar must be new: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        csv_path, json_path = Path(temp) / output.name, Path(temp) / sidecar.name
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        json_path.write_bytes(encode({
            "schema": SCORE_SCHEMA,
            "algorithm": parameters["algorithm"],
            "scorer_source_sha256": sha_file(Path(__file__)),
            "artifact_sha256": descriptor_hash,
            "calibration_sha256": sha_file(calibration),
            "checkpoint_sha256": parameters["checkpoint_sha256"],
            "frozen_lock_sha256": parameters["frozen_lock_sha256"],
            "scoring_protocol_sha256": provenance.get("scoring_protocol_sha256"),
            "release_sha256": provenance.get("release_sha256"),
            "score_sha256": sha_file(csv_path),
            "score_fields": list(SCORE_FIELDS[2:]),
            "split": provenance["split"],
            "count": len(rows),
            "supported_machines": [{"machine_type": row["machine_type"], "machine_id": row["machine_id"]}
                                   for row in parameters["machines"]],
        }))
        os.link(csv_path, output)
        try:
            os.link(json_path, sidecar)
        except OSError:
            output.unlink()
            raise
    print(f"Scored {len(rows)} clips from {provenance['split']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate")
    score = commands.add_parser("score")
    for command, arguments in ((calibrate, ("c1", "c2", "out")), (score, ("artifact", "calibration", "out"))):
        for name in arguments:
            command.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        parameters = fit_calibration(args.c1, args.c2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as handle:
            handle.write(encode(parameters))
        print(f"Calibrated {len(parameters['machines'])} machine identities")
    else:
        _write_scores(args.artifact, args.calibration, args.out)


if __name__ == "__main__":
    main()
