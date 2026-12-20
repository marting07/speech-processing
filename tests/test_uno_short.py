"""Synthetic controls for 4.4.6, independent of private audio and annotations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_uno_short import comparisons, coverage, plan, run, summarize
from signal_lab.transforms import dft, window
from signal_lab.uno_short import WIDTHS, change, measure, profile, windows


class ShortTests(unittest.TestCase):
    def test_matched_spacing_skips_uncertainty(self):
        i, p, a = windows(800, (10, 55), 60, 20)
        self.assertEqual((a, i, p), (slice(80, 240), slice(280, 440), slice(480, 640)))
        self.assertEqual(p.start-i.start, i.start-a.start)
        self.assertEqual(len(windows(800, (11, 55), 60, 20)), 2)
        self.assertFalse(windows(639, (10, 55), 60, 20))
        self.assertFalse(windows(800, (36, 55), 60, 20))
        self.assertFalse(windows(800, None, None, 10))
        with self.assertRaises(ValueError):
            windows(800, (10, 55), 54, 10)

    def test_tone_gain_dc_and_direct_dft(self):
        for width in WIDTHS:
            n = width*8
            x = np.sin(2*np.pi*np.arange(n)/32)
            p = profile(x)
            expected = abs(dft(np.pad((x-x.mean())*window("Hamming", n), (0, 256-n)))[:128])**2
            np.testing.assert_allclose(p[1], expected.reshape(16, 8).sum(axis=1)/expected.sum(),
                                       atol=1e-12)
            self.assertAlmostEqual(p[2], 1)
            delta = change(p, profile(2*x+3))
            self.assertAlmostEqual(delta["energy_db"], 6.020599913)
            self.assertAlmostEqual(delta["spectral_tv"], 0)
            self.assertAlmostEqual(delta["periodicity"], 0)

    def test_spectrum_shift_and_flat_audio(self):
        t = np.arange(160)/8000
        x = np.sin(2*np.pi*400*t)
        y = np.sin(2*np.pi*1600*t)
        result = measure(np.concatenate([x, x, y]), windows(480, (0, 40), 40, 20))
        self.assertGreater(result["pair"]["spectral_tv"], .99)
        self.assertAlmostEqual(result["control"]["spectral_tv"], 0)
        self.assertAlmostEqual(result["pair"]["energy_db"], 0)
        self.assertIsNone(profile(np.ones(80)))
        self.assertIsNone(profile(np.r_[1., -1., np.zeros(78)])[2])
        with self.assertRaises(ValueError):
            profile(np.zeros(90))

    def test_missing_labels_and_common_support(self):
        x = np.sin(2*np.pi*np.arange(800)/32)
        cases = [("uno", 1, x, (0, 40), (0, 40), (0, 40)),
                 ("uno", 2, x, (0, 25), (0, 25), (0, 25)),
                 ("uno", 3, x, None, (0, 25), None),
                 ("uno", 4, np.zeros(800), (0, 40), (0, 40), (0, 40))]
        groups = plan(cases)
        self.assertEqual(next(coverage(groups))["triples"], 3)
        rows = [r for r in summarize(comparisons(groups)) if r["sheet"] == "agreement"
                and r["mode"] == "triple" and r["metric"] == "energy_db"]
        self.assertEqual([r["clips"] for r in rows if r["scope"] == "common"], [1, 1, 1])
        self.assertEqual([r["clips"] for r in rows if r["scope"] == "available"], [2, 1, 1])

    def test_no_replacement(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
