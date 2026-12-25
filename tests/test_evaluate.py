import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from anomaly_detection import evaluate


def label_row(machine_type, machine_id, label, i):
    condition = "anomaly" if label else "normal"
    path = f"{machine_type}/test/{condition}_{machine_id}_{i:08}.wav"
    return {
        "relative_path": path,
        "clip_id": hashlib.sha256(path.encode()).hexdigest(),
        "sha256": hashlib.sha256(("synthetic:" + path).encode()).hexdigest(),
        "machine_type": machine_type,
        "machine_id": machine_id,
        "label": label,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_inputs(directory, labels, scores=None, baseline=None):
    paths = tuple(directory / name for name in ("labels.json", "scores.csv", "archive.csv"))
    paths[0].write_text(json.dumps(labels), encoding="utf-8")
    if scores is None:
        scores = [
            {"clip_id": row["clip_id"], "sha256": row["sha256"], "perfect": row["label"]}
            for row in reversed(labels)
        ]
    if baseline is None:
        baseline = [
            {"relative_path": row["relative_path"], "sha256": row["sha256"], "score": 1 - row["label"]}
            for row in labels
        ]
    write_csv(paths[1], scores)
    write_csv(paths[2], baseline)
    return paths


class MetricTests(unittest.TestCase):
    def test_auc_and_partial_auc_positive_class_and_ties(self):
        labels = np.array([0, 0, 1, 1])
        self.assertEqual(evaluate.metrics(labels, labels), (1.0, 1.0))
        np.testing.assert_allclose(
            evaluate.metrics(labels, 1 - labels), (0.0, 9 / 19), atol=1e-15
        )
        self.assertEqual(evaluate.metrics(labels, np.ones(4)), (0.5, 0.5))

    def test_weighted_bootstrap_matches_sklearn_with_ties_and_missing_draws(self):
        labels = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.0, 0.8, 0.2, 0.8, 0.4])
        weights = np.array([[2, 1, 0, 2, 0], [0, 1, 2, 0, 2], [1, 1, 1, 1, 1]])
        expected = [
            tuple(roc_auc_score(labels, scores, sample_weight=w, max_fpr=fpr) for fpr in (None, 0.1))
            for w in weights
        ]
        np.testing.assert_allclose(evaluate.weighted_metrics(labels, scores, weights), expected)

    def test_type_macro_and_flat_id_are_distinct_and_bootstrap_is_paired(self):
        labels = [
            label_row(machine, mid, y, 1)
            for machine, mid in (("pump", "id_00"), ("pump", "id_02"), ("valve", "id_00"))
            for y in (0, 1)
        ]
        scores = {
            "perfect": np.array([row["label"] for row in labels]),
            "stgram": np.array([row["label"] if row["machine_type"] == "pump" else 1 - row["label"]
                                for row in labels]),
            "copy": np.array([row["label"] if row["machine_type"] == "pump" else 1 - row["label"]
                              for row in labels]),
        }
        result = evaluate.summarize(labels, scores, bootstrap=9, seed=42)
        baseline = {row["aggregation"]: row for row in result["aggregate"] if row["method"] == "stgram"}
        self.assertEqual(baseline["type_macro"]["auc"], 0.5)
        self.assertAlmostEqual(baseline["flat_id"]["auc"], 2 / 3)
        by_type = {row["machine_type"]: row["auc"] for row in result["per_type"] if row["method"] == "stgram"}
        self.assertEqual(by_type, {"pump": 1.0, "valve": 0.0})
        comparisons = {(row["method"], row["aggregation"]): row for row in result["comparison"]}
        self.assertEqual(comparisons["perfect", "type_macro"]["auc_ci_low"], 0.5)
        self.assertEqual(comparisons["perfect", "type_macro"]["auc_ci_high"], 0.5)
        self.assertEqual(comparisons["copy", "type_macro"]["auc_ci_low"], 0.0)
        self.assertEqual(comparisons["copy", "type_macro"]["pauc_ci_high"], 0.0)


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        self.labels = [label_row("pump", "id_00", y, 0) for y in (0, 1)]
        self.scores = [
            {key: row[key] for key in ("clip_id", "sha256")} | {"value": row["label"]}
            for row in reversed(self.labels)
        ]
        self.baseline = [
            {key: row[key] for key in ("relative_path", "sha256")} | {"score": 1 - row["label"], "extra": "allowed"}
            for row in self.labels
        ]

    def test_path_and_id_joins_align_shuffled_scores(self):
        paths = write_inputs(self.base, self.labels, self.scores, self.baseline)
        labels, scores, _ = evaluate.load_inputs(*paths)
        np.testing.assert_array_equal(scores["value"], [row["label"] for row in labels])
        np.testing.assert_array_equal(scores["stgram"], [1 - row["label"] for row in labels])

    def test_optional_lock_verifies_the_bytes_before_reporting_metrics(self):
        paths = write_inputs(self.base, self.labels, self.scores, self.baseline)
        digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        lock = self.base / "lock.json"
        lock.write_text(json.dumps({"files": {"holdout_labels": {"count": 2, "sha256": digest}}}))
        _, _, provenance = evaluate.load_inputs(*paths, lock_path=lock)
        self.assertEqual(provenance["labels_sha256"], digest)
        self.assertEqual(provenance["frozen_lock_sha256"], hashlib.sha256(lock.read_bytes()).hexdigest())
        paths[0].write_bytes(paths[0].read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "frozen split lock"):
            evaluate.load_inputs(*paths, lock_path=lock)

    def test_rejects_missing_extra_duplicate_mismatched_and_nonfinite_values(self):
        for bad_scores, message in (
            (self.scores[:1], "missing"),
            (self.scores + [dict(self.scores[0], clip_id="d" * 64)], "unexpected"),
            (self.scores + self.scores[:1], "duplicate"),
            ([dict(self.scores[0], sha256="c" * 64), self.scores[1]], "SHA-256"),
            ([dict(self.scores[0], value="NaN"), self.scores[1]], "finite"),
            ([dict(self.scores[0], value="inf"), self.scores[1]], "finite"),
        ):
            with self.subTest(message=message):
                paths = write_inputs(self.base, self.labels, bad_scores, self.baseline)
                with self.assertRaisesRegex(ValueError, message):
                    evaluate.load_inputs(*paths)

    def test_rejects_bad_archive_hash_and_paths(self):
        for bad_archive, message in (
            ([dict(self.baseline[0], sha256="f" * 64), self.baseline[1]], "SHA-256"),
            (self.baseline + [dict(self.baseline[0], relative_path="fan/test/normal_id_00_00000000.wav")],
             "unexpected"),
        ):
            with self.subTest(message=message):
                paths = write_inputs(self.base, self.labels, self.scores, bad_archive)
                with self.assertRaisesRegex(ValueError, message):
                    evaluate.load_inputs(*paths)

    def test_rejects_wrong_filename_label_and_single_class_group(self):
        bad_labels = [dict(self.labels[0], label=1), self.labels[1]]
        paths = write_inputs(self.base, bad_labels, self.scores, self.baseline)
        with self.assertRaisesRegex(ValueError, "filename"):
            evaluate.load_inputs(*paths)

        paths = write_inputs(self.base, self.labels[:1])
        with self.assertRaisesRegex(ValueError, "both classes"):
            evaluate.load_inputs(*paths)


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        labels = []
        for machine, ids in (
            ("ToyCar", ("01", "02", "03", "04")),
            ("ToyConveyor", ("01", "02", "03")),
            ("fan", ("00", "02", "04", "06")),
            ("pump", ("00", "02", "04", "06")),
            ("slider", ("00", "02", "04", "06")),
            ("valve", ("00", "02", "04", "06")),
        ):
            for mid in ids:
                for label in (0, 1):
                    labels.append(label_row(machine, f"id_{mid}", label, 0))
        pilot_types = {"ToyConveyor", "pump", "valve"}
        pilot_labels = [row for row in labels if row["machine_type"] in pilot_types]
        for target, machine, mid in ((5244 - len(pilot_labels), "pump", "id_00"),
                                     (5624 - (len(labels) - len(pilot_labels)), "fan", "id_00")):
            labels.extend(label_row(machine, mid, i % 2, i) for i in range(1, target + 1))
        cls.labels = labels
        cls.pilot = [row for row in labels if row["machine_type"] in pilot_types]

    def test_cli_full_and_pilot_compare_the_exact_requested_cohort(self):
        for pilot, expected_types, expected_ids, expected_clips in ((True, 3, 11, 5244), (False, 6, 23, 10868)):
            with self.subTest(pilot=pilot), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                model_rows = [
                    {"clip_id": row["clip_id"], "sha256": row["sha256"], "perfect": row["label"]}
                    for row in (self.pilot if pilot else self.labels)
                ]
                labels, scores, baseline = write_inputs(directory, self.labels, model_rows)
                out = directory / "results"
                cmd = [
                    sys.executable, "-m", "anomaly_detection.evaluate", "--labels", str(labels),
                    "--scores", str(scores), "--baseline", str(baseline), "--out", str(out),
                    "--bootstrap", "2",
                ]
                if pilot:
                    cmd += ["--pilot"]
                run = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                summary = json.loads((out / "summary.json").read_text())
                self.assertEqual(summary["coverage"],
                                 {"clips": expected_clips, "machine_types": expected_types, "machine_ids": expected_ids})
                self.assertEqual(len(summary["per_id"]), 2 * expected_ids)
                self.assertEqual(len(summary["per_type"]), 2 * expected_types)
                self.assertTrue(all(row["auc"] == 1 for row in summary["aggregate"] if row["method"] == "perfect"))
                self.assertEqual(
                    {file.name for file in out.iterdir()},
                    {"summary.json", "per_id.csv", "per_type.csv", "aggregate.csv", "comparison.csv", "roc.csv"},
                )


if __name__ == "__main__":
    unittest.main()
