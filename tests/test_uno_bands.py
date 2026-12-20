"""Synthetic 4.4.7 controls; no corpus or annotation files needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_uno_bands import band_rows, coverage, plan, pooled, run, summarize
from signal_lab.transforms import dft, window
from signal_lab.uno_bands import WIDTHS, contrast, measure, regions, spectrum


class BandTests(unittest.TestCase):
    def test_exact_bounds_and_half_ms_gap_center(self):
        parts = regions(800, (0, 51), (72, 92), 15)
        self.assertEqual(parts, dict(A=slice(0, 120), U=slice(288, 408),
                                     G=slice(432, 552), N=slice(576, 696)))
        self.assertNotIn("A", regions(800, (1, 51), (72, 92), 15))
        self.assertNotIn("G", regions(800, (0, 51), (61, 92), 15))
        self.assertFalse(regions(800, (0, 51), (72, 85), 15))
        self.assertFalse(regions(800, (0, 51), None, 15))
        with self.assertRaises(ValueError):
            regions(800, (0, 51), (50, 85), 10)

    def test_dft_and_gain_are_independent_of_relative_power(self):
        for w in WIDTHS:
            x = np.sin(2*np.pi*625*np.arange(8*w)/8000)
            original = spectrum(x)
            expected = dft(np.pad((x-x.mean())*window("Hamming", len(x)), (0, 256-len(x))))
            power = (abs(expected[:128])**2).reshape(16, 8).sum(axis=1)
            np.testing.assert_allclose(original[1], power, atol=1e-11)
            self.assertEqual(original[1].argmax(), 2)
            delta = contrast(original, spectrum(2*x+5))
            np.testing.assert_allclose(delta["pp"], 0, atol=1e-10)
            np.testing.assert_allclose(delta["db"], 10*np.log10(4), atol=1e-8)
            self.assertAlmostEqual(delta["pooled_db"], 10*np.log10(4))

    def test_redistribution_and_no_imputation(self):
        t = np.arange(160)/8000
        a, b = (np.sin(2*np.pi*f*t) for f in (625, 1375))
        parts = regions(480, (0, 40), (40, 60), 20)
        result = measure(np.concatenate([a, a, b]), parts)
        delta = result["UN"]
        self.assertLess(delta["pp"][2], -99)
        self.assertGreater(delta["pp"][5], 99)
        self.assertAlmostEqual(sum(delta["pp"]), 0)
        self.assertAlmostEqual(result["AU"]["tv"], 0)
        rows = list(band_rows([delta]))
        self.assertAlmostEqual(sum(r["tv_contribution"] for r in rows), delta["tv"])
        self.assertEqual(measure(np.concatenate([a, a, np.zeros(160)]), parts), {})

    def test_annotations_not_post_vowel_proxy(self):
        shared = {"u": (0, 40), "n": (51, 80)}
        b = {"u": (0, 45), "n": (51, 80)}
        groups = plan([(np.zeros(800), shared, shared, b)])
        first = next(coverage(groups))
        self.assertEqual(first["post446_partial"], 1)
        self.assertEqual(first["median_gap_ms"], 11)
        self.assertEqual(groups["agreement", 10][0][3]["N"].start, 51*8)

    def test_common_cohort_and_repeated_directions(self):
        t = np.arange(160)/8000
        x = spectrum(np.sin(2*np.pi*625*t))
        y = spectrum(np.sin(2*np.pi*1375*t))
        down, up = contrast(x, y), contrast(y, x)
        data = {("agreement", w): {1: {"UN": down}, 2: {"UN": up if w == 15 else down},
                                    3: {} if w == 20 else {"UN": down}} for w in WIDTHS}
        rows = list(pooled(data))
        self.assertEqual([r["db_down"] for r in rows[:3]], [2, 1, 2])
        self.assertEqual(rows[0]["both_down_all"], 1)
        self.assertEqual(rows[0]["clips"], 2)
        self.assertIsNone(rows[3]["median_db"])
        self.assertEqual([r["clips"] for r in summarize(data)
                          if r["comparison"] == "UN" and r["low_hz"] == 0], [3, 2, 3, 2, 2, 2])

    def test_existing_output_is_protected(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
