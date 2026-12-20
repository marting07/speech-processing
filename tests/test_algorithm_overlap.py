"""Contract probes for the IV.1 audit. No private inputs or reference models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import audit_algorithm_overlap as audit


class AlgorithmOverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.probes()

    def test_inventory_finds_renamed_bodies_but_not_different_math(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "ROOT", Path(tmp)):
            for package, name, sign in (("speech_processing", "f", "+"), ("signal_lab", "g", "-")):
                path = Path(tmp, package)
                path.mkdir()
                (path / "sample.py").write_text(
                    f'def {name}(x):\n    "{name}"\n    return x * 2\n'
                    f'def other(x):\n    return x {sign} 2\n', encoding="utf-8")
            result = audit.source_overlap()
            self.assertEqual(result["signal_lab"], {"files": 1, "functions": 2})
            self.assertEqual(result["matching_bodies"], [
                {"app": ["speech_processing/sample.py:f"], "lab": ["signal_lab/sample.py:g"]}])

    def test_same_contract_agrees_on_the_probe(self):
        for name in ("emphasis", "legacy_window", "fft", "dct", "mfcc_v1_aligned",
                     "mfcc_v2_aligned", "kalman_same_measurements"):
            with self.subTest(name=name):
                self.assertLess(self.result["max_abs"][name], 1e-9)

    def test_profiles_are_not_interchangeable_on_the_probe(self):
        for name in ("v1_vs_v2_window", "mel_weights", "mfcc_v2_change_bank_only",
                     "lpc_vs_formant", "lpc_vs_synthesis", "resample_16k_to_8k",
                     "energy_offline_vs_live"):
            with self.subTest(name=name):
                self.assertGreater(self.result["max_abs"][name], 1e-8)
        self.assertEqual(self.result["stft_frames_app_lab"], [10, 14])
        self.assertEqual(self.result["lpc_samples_app_lab"], [960, 1003])

    def test_comparison_rejects_broadcast_and_nonfinite_inputs(self):
        for bad in (np.zeros((1, 2)), np.array([0., np.nan])):
            with self.assertRaises(ValueError):
                audit.max_delta(np.zeros(2), bad)
