"""Evaluate frozen development test scores against the archived STgram scores."""

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve

from anomaly_detection.splits import sha_bytes, validate


BASELINE = "stgram"
MAX_FPR = 0.1
DEFAULT_IDS = ("id_00", "id_02", "id_04", "id_06")
OFFICIAL_IDS = {
    "ToyCar": ("id_01", "id_02", "id_03", "id_04"),
    "ToyConveyor": ("id_01", "id_02", "id_03"),
    "fan": DEFAULT_IDS,
    "pump": DEFAULT_IDS,
    "slider": DEFAULT_IDS,
    "valve": DEFAULT_IDS,
}
PILOT_TYPES = ("ToyConveyor", "pump", "valve")
OFFICIAL_CLIPS = 10868
PILOT_CLIPS = 5244
LABEL_KEYS = {"clip_id", "relative_path", "machine_type", "machine_id", "sha256", "label"}


def group_of(row):
    return row["machine_type"], row["machine_id"]


def validate_labels(raw):
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Labels must be a nonempty JSON list")

    paths = set()
    classes = defaultdict(set)
    for row in rows:
        if not isinstance(row, dict) or set(row) != LABEL_KEYS:
            raise ValueError("Unexpected frozen label row fields")
        if any(not isinstance(row[key], str) for key in LABEL_KEYS - {"label"}):
            raise ValueError("Frozen label metadata must be strings")

        path = row["relative_path"]
        validate(row, "test")
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"Invalid binary label for {path}")
        if row["label"] != int(Path(path).name.startswith("anomaly_")):
            raise ValueError(f"Frozen label disagrees with official filename: {path}")
        if row["clip_id"] != sha_bytes(path.encode("utf-8")):
            raise ValueError(f"clip_id disagrees with official filename: {path}")
        if path in paths:
            raise ValueError(f"Labels contain a duplicate relative_path: {path}")
        paths.add(path)
        classes[group_of(row)].add(row["label"])

    for group, observed in classes.items():
        if observed != {0, 1}:
            raise ValueError(f"Expected both classes in {group}")
    return sorted(rows, key=lambda row: row["relative_path"])


def validate_scope(labels, pilot):
    expected = {(machine, mid) for machine, ids in OFFICIAL_IDS.items() for mid in ids}
    actual = {group_of(row) for row in labels}
    if actual != expected or len(labels) != OFFICIAL_CLIPS:
        raise ValueError(
            f"Expected all {OFFICIAL_CLIPS} official development test labels across the 23 IDs. "
            f"Got {len(labels)} clips. Missing groups: {sorted(expected - actual)}. "
            f"Unexpected groups: {sorted(actual - expected)}."
        )
    if pilot:
        selected = [row for row in labels if row["machine_type"] in PILOT_TYPES]
        if len(selected) != PILOT_CLIPS:
            raise ValueError(f"Expected {PILOT_CLIPS} pilot clips, found {len(selected)}")
        return selected
    return labels


def validate_frozen_lock(lock_raw, labels_digest, count):
    data = json.loads(lock_raw)
    try:
        entry = data["files"]["holdout_labels"]
        if entry["sha256"] == labels_digest and entry["count"] == count:
            return
    except (KeyError, TypeError):
        pass
    raise ValueError("Label digest or count disagrees with the frozen split lock")


def read_score_csv(raw, labels, *, archive):
    kind = "Archive baseline" if archive else "Model scores"
    key = "relative_path" if archive else "clip_id"
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or any(not name or name != name.strip() for name in fields):
        raise ValueError(f"{kind} has invalid or duplicate headers")
    if not {key, "sha256"}.issubset(fields):
        raise ValueError(f"{kind} needs {key} and sha256")
    methods = [name for name in fields if name not in {key, "sha256"}]
    if archive:
        if "score" not in methods:
            raise ValueError("Archive baseline needs score")
        methods = ["score"]
    elif not methods or BASELINE in methods:
        raise ValueError(f"Model scores need method columns and reserve the name {BASELINE!r}")

    expected = {row[key]: row["sha256"] for row in labels}
    found = {}
    for row in reader:
        sample = row[key]
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{kind} has a malformed CSV row at line {reader.line_num}")
        if sample in found:
            raise ValueError(f"{kind} contains a duplicate {key}: {sample}")
        if sample not in expected:
            raise ValueError(f"{kind} contains an unexpected {key}: {sample}")
        if row["sha256"] != expected[sample]:
            raise ValueError(f"{kind} SHA-256 mismatch for {sample}")
        values = []
        for method in methods:
            try:
                value = float(row[method])
            except ValueError as exc:
                raise ValueError(f"{kind} needs a numeric {method!r} for {sample}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{kind} needs a finite {method!r} for {sample}")
            values.append(value)
        found[sample] = values

    missing = set(expected) - set(found)
    if missing:
        raise ValueError(f"{kind} is missing {len(missing)} clips, including {min(missing)}")
    name_list = [BASELINE] if archive else methods
    values = np.asarray([found[row[key]] for row in labels], dtype=np.float64).T
    return dict(zip(name_list, values))


def load_inputs(labels_path, scores_path, baseline_path, *, scope=None, lock_path=None):
    raw = {
        "labels": labels_path.read_bytes(),
        "model_scores": scores_path.read_bytes(),
        "archive_scores": baseline_path.read_bytes(),
    }
    provenance = {f"{name}_sha256": sha_bytes(data) for name, data in raw.items()}
    labels = validate_labels(raw["labels"])
    if lock_path is not None:
        lock_raw = lock_path.read_bytes()
        validate_frozen_lock(lock_raw, provenance["labels_sha256"], len(labels))
        provenance["frozen_lock_sha256"] = sha_bytes(lock_raw)
    selected = labels if scope is None else validate_scope(labels, pilot=scope == "pilot")
    archive = read_score_csv(raw["archive_scores"], labels, archive=True)[BASELINE]
    model_scores = read_score_csv(raw["model_scores"], selected, archive=False)
    chosen_ids = {row["clip_id"] for row in selected}
    mask = [row["clip_id"] in chosen_ids for row in labels]
    return selected, {BASELINE: archive[mask]} | model_scores, provenance


def metrics(labels, scores):
    return (
        float(roc_auc_score(labels, scores)),
        float(roc_auc_score(labels, scores, max_fpr=MAX_FPR)),
    )


def weighted_metrics(labels, scores, weights):
    """Apply sklearn's ROC integral and pAUC standardization to every bootstrap draw."""
    order = np.argsort(scores, kind="stable")[::-1]
    ordered_scores = scores[order]
    endpoints = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    counts = weights[:, order]
    positives = counts * labels[order]
    zeros = np.zeros((len(weights), 1))
    tp = np.concatenate([zeros, positives.cumsum(axis=1)[:, endpoints]], axis=1)
    fp = np.concatenate([zeros, (counts - positives).cumsum(axis=1)[:, endpoints]], axis=1)
    tpr = tp / tp[:, -1:]
    fpr = fp / fp[:, -1:]

    span = np.diff(fpr, axis=1)
    auc = np.sum(span * (tpr[:, :-1] + tpr[:, 1:]) / 2, axis=1)
    clipped_span = np.diff(np.minimum(fpr, MAX_FPR), axis=1)
    fraction = np.divide(clipped_span, span, out=np.zeros_like(span), where=span > 0)
    p_auc = np.sum(clipped_span * (tpr[:, :-1] + np.diff(tpr, axis=1) * fraction / 2), axis=1)
    chance = MAX_FPR ** 2 / 2
    standardized = 0.5 * (1 + (p_auc - chance) / (MAX_FPR - chance))
    return np.stack([auc, standardized], axis=1)


def bootstrap_weights(labels, draws, rng):
    weights = np.zeros((draws, len(labels)), dtype=np.int64)
    for label in (0, 1):
        members = np.flatnonzero(labels == label)
        weights[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=draws)
    return weights


def metric_fields(values, suffix=""):
    return {f"auc{suffix}": float(values[0]), f"pauc{suffix}": float(values[1])}


def summarize(labels, scores, *, bootstrap, seed):
    grouped = defaultdict(list)
    for index, row in enumerate(labels):
        grouped[group_of(row)].append(index)
    groups = sorted(grouped)
    machine_types = sorted({machine for machine, _ in groups})
    type_counts = Counter(machine for machine, _ in groups)
    methods = list(scores)
    baseline_index = methods.index(BASELINE)
    results = {name: [] for name in ("per_id", "per_type", "aggregate", "comparison", "roc")}
    observed = np.empty((len(groups), len(methods), 2))
    sampled = np.empty((len(groups), len(methods), bootstrap, 2))
    rng = np.random.default_rng(seed)
    total_labels = np.array([row["label"] for row in labels])

    for group_index, (machine, mid) in enumerate(groups):
        subset = grouped[machine, mid]
        truth = total_labels[subset]
        weights = bootstrap_weights(truth, bootstrap, rng) if bootstrap else None
        for method_index, method in enumerate(methods):
            values = scores[method][subset]
            observed[group_index, method_index] = metrics(truth, values)
            if weights is not None:
                sampled[group_index, method_index] = weighted_metrics(truth, values, weights)
            fpr, tpr, _ = roc_curve(truth, values)
            results["roc"].extend(
                {"method": method, "machine_type": machine, "machine_id": mid, "fpr": float(x), "tpr": float(y)}
                for x, y in zip(fpr, tpr)
            )
        baseline = observed[group_index, baseline_index]
        for method, point in zip(methods, observed[group_index]):
            results["per_id"].append({
                "method": method, "machine_type": machine, "machine_id": mid,
                "n_clips": len(subset), "n_normal": int(np.count_nonzero(truth == 0)),
                "n_anomaly": int(np.count_nonzero(truth == 1)),
                **metric_fields(point), **metric_fields(point - baseline, "_delta_vs_stgram"),
            })

    for machine in machine_types:
        indexes = [index for index, group in enumerate(groups) if group[0] == machine]
        points = observed[indexes].mean(axis=0)
        baseline = points[baseline_index]
        for method, point in zip(methods, points):
            results["per_type"].append({
                "method": method, "machine_type": machine, "n_ids": len(indexes),
                "n_clips": sum(len(grouped[groups[index]]) for index in indexes),
                **metric_fields(point), **metric_fields(point - baseline, "_delta_vs_stgram"),
            })

    aggregations = {
        "type_macro": [1 / type_counts[machine] for machine, _ in groups],
        "flat_id": np.ones(len(groups)),
    }
    for name, weights in aggregations.items():
        points = np.average(observed, weights=weights, axis=0)
        boot_points = np.average(sampled, weights=weights, axis=0) if bootstrap else None
        for method_index, (method, point) in enumerate(zip(methods, points)):
            results["aggregate"].append({
                "method": method, "aggregation": name, "n_types": len(machine_types),
                "n_ids": len(groups), "n_clips": len(labels), **metric_fields(point),
            })
            if method == BASELINE:
                continue
            row = {
                "method": method, "reference": BASELINE, "aggregation": name,
                "n_bootstrap": bootstrap, **metric_fields(point - points[baseline_index], "_delta"),
            }
            if bootstrap:
                diffs = boot_points[method_index] - boot_points[baseline_index]
                low, high = np.percentile(diffs, [2.5, 97.5], axis=0)
                row.update(metric_fields(low, "_ci_low"), **metric_fields(high, "_ci_high"))
            else:
                row.update({field: None for field in ("auc_ci_low", "pauc_ci_low", "auc_ci_high", "pauc_ci_high")})
            results["comparison"].append(row)

    results["coverage"] = {"clips": len(labels), "machine_types": len(machine_types), "machine_ids": len(groups)}
    return results


def write_reports(output, summary):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("per_id", "per_type", "aggregate", "comparison", "roc"):
        rows = summary[name]
        with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    metadata = {key: value for key, value in summary.items() if key != "roc"}
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "scores", "baseline", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock", type=Path, help="Verify the labels against this frozen split lock")
    parser.add_argument("--pilot", action="store_true", help="Compare only the 11 prespecified pilot IDs")
    parser.add_argument("--bootstrap", type=int, default=500, help="Paired bootstrap draws (0 disables intervals)")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.seed < 0:
        parser.error("--bootstrap and --seed must be nonnegative")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    scope = "pilot" if args.pilot else "full"
    try:
        labels, scores, provenance = load_inputs(
            args.labels, args.scores, args.baseline, scope=scope, lock_path=args.lock,
        )
        result = summarize(labels, scores, bootstrap=args.bootstrap, seed=args.seed)
        result.update(
            scope=scope, baseline_method=BASELINE, score_direction="higher_is_more_anomalous",
            partial_auc_max_fpr=MAX_FPR, partial_auc_standardization="McClish (scikit-learn)",
            aggregation={"type_macro": "equal weight by machine type, equal weight by ID within type",
                         "flat_id": "equal weight by machine ID across all types"},
            bootstrap={"draws": args.bootstrap, "seed": args.seed, "confidence_level": 0.95,
                       "unit": "WAV clip", "strata": ["machine_type", "machine_id", "label"],
                       "paired_across_methods": True, "interval": "percentile"},
            provenance=provenance | {"numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__},
        )
        write_reports(args.out, result)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
