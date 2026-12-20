import unittest
from unittest.mock import patch
import numpy as np
from scipy.signal.windows import hamming
import speech_dsp
from extraction_config import collect_feature_records, default_extraction_config, extract_with_config


class MfccWindowVersionTests(unittest.TestCase):
    def test_windows_match_independent_legacy_and_scipy_references(self):
        config = default_extraction_config("mfcc")
        config["pre_emphasis"] = 0
        n = config["n_fft"]
        windows = []
        real_fft = np.fft.rfft

        def capture(frames, *args, **kwargs):
            windows.append(frames[0].copy())
            return real_fft(frames, *args, **kwargs)

        with patch.object(speech_dsp.np.fft, "rfft", side_effect=capture):
            legacy = extract_with_config(np.ones(n), 8000, config)
            current = extract_with_config(np.ones(n), 8000, config | {"version": 2})
        np.testing.assert_allclose(windows[0], .54 - .46 * np.cos(np.pi * np.arange(n) / n))
        np.testing.assert_allclose(windows[1], hamming(n))
        self.assertFalse(np.allclose(legacy, current))

    def test_mixing_legacy_and_current_matrices_is_rejected(self):
        legacy = {"label": "old", "mfcc": [[1.0, 2.0]]}
        current = {"label": "new", "mfcc": [[1.0, 2.0]], "extraction_version": 2}
        self.assertEqual(collect_feature_records([legacy], "mfcc")[1]["version"], 1)
        self.assertEqual(collect_feature_records([current], "mfcc")[1]["version"], 2)
        with self.assertRaisesRegex(ValueError, "Incompatible mfcc extraction settings: version"):
            collect_feature_records([legacy, current], "mfcc")
