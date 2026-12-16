"""MFCC must reject profiles with empty filters, not silent input or tied edges."""

import unittest
from unittest.mock import patch

import numpy as np

from dictionary_store import build_entry
from extraction_config import collect_feature_records, default_extraction_config, extract_with_config
from speech_dsp import compute_mel_filterbank, compute_mfcc


class MfccFilterSupportTests(unittest.TestCase):
    def test_direct_extraction_rejects_all_empty_and_partly_empty_banks_before_fft(self):
        for version in (1, 2):
            for upper in (81, 585):
                for length in (0, 50, 800):
                    with (self.subTest(version=version, upper=upper, length=length),
                          patch("speech_dsp.np.fft.rfft") as fft):
                        with self.assertRaisesRegex(ValueError, "MFCC filter 1 is empty"):
                            compute_mfcc(np.zeros(length), 8000, fmax=upper, extraction_version=version)
                        fft.assert_not_called()

    def test_dictionary_metadata_with_one_empty_filter_is_rejected(self):
        built = build_entry(
            label="seis", fs=8000, segment_seconds=(0, 0.1),
            spectrogram=np.zeros((1, 1)), feature_type="mfcc", feature_matrix=np.ones((1, 15)),
            mel_fmin_hz=80, mel_fmax_hz=585,
        )
        with self.assertRaisesRegex(ValueError, "MFCC filter 1 is empty"):
            collect_feature_records([built], "mfcc")

    def test_tied_first_edges_still_have_support_and_accept_silence(self):
        for low, high in ((0, 550), (80, 4000)):
            with self.subTest(low=low, high=high):
                bank = compute_mel_filterbank(15, 240, 8000, low, high)
                self.assertTrue(np.all(np.any(bank > 0, axis=1)))
                if low == 0:
                    self.assertGreater(bank[0, 0], 0)
                config = default_extraction_config("mfcc") | {"fmin_hz": low, "fmax_hz": high}
                features = extract_with_config(np.zeros(800), 8000, config)
                self.assertEqual(features.shape, (8, 15))
                self.assertTrue(np.all(np.isfinite(features)))
                self.assertEqual(extract_with_config(np.empty(0), 8000, config).shape, (0, 15))
