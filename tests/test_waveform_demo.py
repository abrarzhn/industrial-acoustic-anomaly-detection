import unittest
import numpy as np
from advanced_research.acoustics import describe
from scripts.waveform_demo import features, run, waveform


class WaveformTests(unittest.TestCase):
    def test_short_input_rejected(self):
        with self.assertRaises(ValueError):
            describe(np.zeros(1024))

    def test_smallest_supported_input_finite(self):
        self.assertTrue(np.isfinite(list(describe(np.zeros(1536)).values())).all())

    def test_generator_and_feature_extraction(self):
        x = waveform(np.random.default_rng(7), 300)
        self.assertEqual(x.shape, (16000,))
        self.assertTrue(np.isfinite(features(x)).all())

    def test_end_to_end(self):
        rows=run()
        self.assertEqual(len(rows),2)
        for row in rows:
            self.assertEqual(row["fit"],80)
            self.assertEqual(row["calibration"],60)
            self.assertGreater(row["roc_auc"],.7)
            self.assertGreater(row["synthetic_fault_flag_rate"],row["test_normal_flag_rate"])
