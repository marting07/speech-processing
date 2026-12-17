"""Reject isolated digital impulses without trimming synthetic speech cues."""
import unittest

import numpy as np

from speech_dsp import detect_segments


class SegmentationImpulseTests(unittest.TestCase):
    def test_impulses_and_one_ms_bursts_in_digital_silence_are_not_voice(self):
        for fs in (8000, 16000):
            for method in ("energy", "energy_zcr"):
                for width in (1, fs // 1000):
                    for where in (0, fs // 2, fs - width):
                        for polarity in (-1, 1):
                            with self.subTest(fs=fs, method=method, width=width, where=where,
                                              polarity=polarity):
                                audio = np.zeros(fs)
                                audio[where:where + width] = polarity * .5
                                self.assertEqual(detect_segments(audio, fs, method=method), [])

    def test_zero_zcr_does_not_activate_or_extend_segment_in_digital_silence(self):
        # The entire signal is nonnegative: all ZCR frames are zero. The packet
        # can still be detected via energy without marking the surrounding zeros.
        fs = 8000
        start, end = fs // 4, 13 * fs // 20
        audio = np.zeros(fs)
        audio[start:end] = .4 + .2 * np.sin(2 * np.pi * 220 * np.arange(end - start) / fs)
        energy = detect_segments(audio, fs, method="energy")
        self.assertEqual(len(energy), 1)
        left, right = energy[0]
        self.assertLess(0, left)
        self.assertLessEqual(left, start)
        self.assertLessEqual(end, right)
        self.assertLess(right, len(audio))
        self.assertEqual(detect_segments(audio, fs, method="energy_zcr"), energy)

    def test_voiced_packet_with_short_internal_pause_keeps_single_segment(self):
        for fs in (8000, 16000):
            audio = np.zeros(fs)
            start, end = fs // 4, 13 * fs // 20
            audio[start:end] = .4 * np.sin(2 * np.pi * 180 * np.arange(end - start) / fs)
            audio[2 * fs // 5:47 * fs // 100] = 0.0
            for method in ("energy", "energy_zcr"):
                with self.subTest(fs=fs, method=method):
                    segments = detect_segments(audio, fs, method=method)
                    self.assertEqual(len(segments), 1)
                    left, right = segments[0]
                    self.assertLess(0, left)
                    self.assertLessEqual(left, start)
                    self.assertLessEqual(end, right)
                    self.assertLess(right, len(audio))

    def test_combined_detector_keeps_quiet_fricative_onset(self):
        for fs in (8000, 16000):
            start, voiced, end = fs // 5, fs // 4, 13 * fs // 20
            audio = np.zeros(fs)
            audio[start:voiced] = .03 * np.sin(2 * np.pi * 2100 * np.arange(voiced - start) / fs)
            audio[voiced:end] = .4 * np.sin(2 * np.pi * 180 * np.arange(end - voiced) / fs)
            segments = detect_segments(audio, fs, method="energy_zcr")
            self.assertEqual(len(segments), 1)
            left, right = segments[0]
            self.assertLess(0, left)
            self.assertLessEqual(left, start)
            self.assertLessEqual(end, right)
            self.assertLess(right, len(audio))
