import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from anomaly_detection.artifact import write_export


CFG = json.loads((Path(__file__).resolve().parents[1] / "config/pilot.json").read_text())


def export(root, split, clips, *, checkpoint="a" * 64):
    rows = []
    for clip_number, machine_id, errors, wav_number in clips:
        clip = {
            "clip_id": f"{clip_number:064x}",
            "machine_type": "pump",
            "machine_id": machine_id,
            "split": split,
            "sha256": f"{wav_number:064x}",
        }
        rows.append((clip, 42 + 16 * np.arange(len(errors)), errors))
    path = root / split
    write_export(path, rows, CFG, {
        "split": split, "checkpoint_sha256": checkpoint, "lock_sha256": "b" * 64,
    })
    return path


class PoolingTests(unittest.TestCase):
    def test_adjacency_changes_scan_but_preserves_marginal_pooling(self):
        from anomaly_detection.scoring import pool, scan_maxima

        burst = [4, 4, 4, 4, 0, 0, 0, 0]
        spread = [4, 0, 4, 0, 4, 0, 4, 0]
        self.assertEqual(pool(burst), pool(spread))
        scores = pool(burst)
        self.assertEqual(scores["mean"], 2)
        self.assertEqual(scores["max"], 4)
        self.assertEqual(scores["top10"], 4)
        self.assertAlmostEqual(scores["gwrp"], 4 / (1 + 0.9 ** 4))
        self.assertEqual(scan_maxima(burst), {1: 4, 2: 4, 4: 4, 8: 2})
        self.assertEqual(scan_maxima(spread), {1: 4, 2: 2, 4: 2, 8: 2})

    def test_short_sequence_omits_unavailable_durations(self):
        from anomaly_detection.scoring import scan_maxima

        self.assertEqual(scan_maxima([8, 0, 1]), {1: 8, 2: 4})

    def test_clip_keyed_shuffle_preserves_values_and_is_repeatable(self):
        from anomaly_detection.scoring import shuffle_errors

        original = np.arange(16)
        a = shuffle_errors(original, "1" * 64)
        b = shuffle_errors(original, "2" * 64)
        np.testing.assert_array_equal(a, shuffle_errors(original, "1" * 64))
        np.testing.assert_array_equal(np.sort(a), original)
        self.assertFalse(np.array_equal(a, original))
        self.assertFalse(np.array_equal(a, b))


class CalibrationTests(unittest.TestCase):
    def test_c1_duration_and_c2_clip_calibration_are_distinct_and_monotone(self):
        from anomaly_detection.scoring import fit_calibration, score_export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [(1, "id_00", [1] * 8, 101)])
            c2 = export(root, "calibration_c2", [(2, "id_00", [2] * 8, 102)])
            validation = export(root, "validation", [
                (3, "id_00", [3] * 8, 103), (4, "id_00", [4] * 8, 104),
            ])
            calibration = fit_calibration(c1, c2)
            low, high = score_export(validation, calibration)
            self.assertEqual(low["multi_raw"], 3.0)
            self.assertEqual(low["multi_c1"], 2_000_000.0)
            self.assertEqual(low["multi_c2"], 1_000_000_000_000.0)
            self.assertEqual(high["multi_c2"], 2_000_000_000_000.0)
            self.assertEqual(high["multi_empirical"], low["multi_empirical"])
            self.assertEqual(low["single_scan"], 3.0)
            self.assertEqual(high["mean_c2"], 2_000_000.0)

    def test_id_calibration_uses_logical_identity(self):
        from anomaly_detection.scoring import fit_calibration, score_export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [
                (1, "id_00", [1] * 8, 101), (2, "id_02", [9] * 8, 102),
            ])
            c2 = export(root, "calibration_c2", [
                (3, "id_00", [1] * 8, 103), (4, "id_02", [9] * 8, 104),
            ])
            validation = export(root, "validation", [
                (5, "id_00", [5] * 8, 105), (6, "id_02", [5] * 8, 106),
            ])
            low_id, high_id = score_export(validation, fit_calibration(c1, c2))
            self.assertGreater(low_id["multi_c2"], 0)
            self.assertLess(high_id["multi_c2"], 0)
            self.assertEqual(low_id["multi_pooled_c2"], high_id["multi_pooled_c2"])

    def test_calibration_rejects_duplicate_wav_across_banks(self):
        from anomaly_detection.scoring import fit_calibration

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [(1, "id_00", [1] * 8, 101)])
            c2 = export(root, "calibration_c2", [(2, "id_00", [2] * 8, 101)])
            with self.assertRaisesRegex(ValueError, "overlap"):
                fit_calibration(c1, c2)

    def test_score_rejects_unknown_id_and_mismatched_checkpoint(self):
        from anomaly_detection.scoring import fit_calibration, score_export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [(1, "id_00", [1] * 8, 101)])
            c2 = export(root, "calibration_c2", [(2, "id_00", [2] * 8, 102)])
            calibration = fit_calibration(c1, c2)
            unknown = export(root, "validation", [(3, "id_02", [3] * 8, 103)])
            with self.assertRaisesRegex(ValueError, "Unsupported machine"):
                score_export(unknown, calibration)
            mismatch = export(root / "other", "validation", [(4, "id_00", [3] * 8, 104)],
                              checkpoint="c" * 64)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                score_export(mismatch, calibration)

    def test_fixed_scan_rejects_clips_shorter_than_four_blocks(self):
        from anomaly_detection.scoring import fit_calibration, score_export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [(1, "id_00", [1] * 8, 101)])
            c2 = export(root, "calibration_c2", [(2, "id_00", [2] * 8, 102)])
            calibration = fit_calibration(c1, c2)
            short = export(root, "validation", [(3, "id_00", [3] * 3, 103)])
            with self.assertRaisesRegex(ValueError, "4 blocks"):
                score_export(short, calibration)

    def test_cli_writes_matrix_and_provenance(self):
        from anomaly_detection.scoring import main
        from anomaly_detection.splits import sha_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = export(root, "calibration_c1", [(1, "id_00", [1] * 8, 101)])
            c2 = export(root, "calibration_c2", [(2, "id_00", [2] * 8, 102)])
            validation = export(root, "validation", [(3, "id_00", [3] * 5, 103)])
            calibration, output = root / "calibration.json", root / "scores.csv"
            main(["calibrate", "--c1", str(c1), "--c2", str(c2), "--out", str(calibration)])
            main(["score", "--artifact", str(validation), "--calibration", str(calibration),
                  "--out", str(output)])
            with output.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["clip_id"], f"{3:064x}")
            self.assertEqual(rows[0]["sha256"], f"{103:064x}")
            self.assertEqual(float(rows[0]["multi_c1"]), 2_000_000.0)
            provenance = json.loads(output.with_suffix(".csv.json").read_text())
            self.assertEqual(provenance["algorithm"]["duration_blocks"], [1, 2, 4, 8])
            self.assertEqual(provenance["calibration_sha256"], sha_file(calibration))
            self.assertEqual(provenance["score_sha256"], sha_file(output))
            self.assertEqual(provenance["checkpoint_sha256"], "a" * 64)
            self.assertEqual(provenance["frozen_lock_sha256"], "b" * 64)


if __name__ == "__main__":
    unittest.main()
