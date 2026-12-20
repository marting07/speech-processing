"""Independent numerical checks for the 6.1 rules and paired benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_enhancement as bench
from signal_lab import controlled_speech as speech, enhancement_panel as panel
from signal_lab import spectral_subtraction as ss


class EnhancementTests(unittest.TestCase):
    def test_mask_against_direct_dft_skips_incomplete_calibration_frames(self):
        y = np.sin(.12*np.arange(501))+.1*np.cos(.43*np.arange(501))
        noise = .3*np.cos(.2*np.arange(421))
        n = np.arange(240)
        basis = np.exp(-2j*np.pi*np.outer(n[:121], n)/240)*(.54-.46*np.cos(2*np.pi*n/239))
        # Centers 160 and 240 only: at 320 the right edge is past the signal.
        a, b = (abs(basis @ noise[start:start+240]) for start in (40, 120))
        observed = abs(basis @ y[40:280])
        for method, q in (("magnitude", 1), ("power", 2)):
            expected = np.maximum(.1, np.maximum(0, 1-(a**q+b**q)/(2*observed**q))**(1/q))
            r = ss.subtract(y, noise, method)
            np.testing.assert_allclose(r.gain[2], expected, atol=1e-8)
            self.assertTrue(np.all((.1 <= r.gain) & (r.gain <= 1)))

    def test_floor_dc_nyquist_silence_and_edges(self):
        for n in (1, 240, 321, 1601):
            x = (-1.)**np.arange(n)+.3
            x.flags.writeable = False
            for method in ss.ORDERS:
                result = ss.subtract(x, np.zeros(400), method)
                np.testing.assert_allclose(result.samples, x, atol=1e-12)
                np.testing.assert_array_equal(result.gain, 1)
                floor = ss.apply_gain(x, np.full_like(result.gain, .1))
                np.testing.assert_allclose(floor, x*.1, atol=1e-12)
                silent = ss.subtract(np.zeros(n), np.ones(400), method)
                np.testing.assert_array_equal(silent.samples, 0)
                self.assertTrue(np.isfinite(silent.gain).all())

    def test_additivity_and_stationary_pair(self):
        cases = panel.panel(0, next(speech.conditions()))
        self.assertEqual(tuple(cases), panel.PANELS)
        for (kind, level), pair in cases.items():
            noise = pair.mixture-pair.clean
            if level is not None:
                self.assertAlmostEqual(bench.db_ratio(pair.clean, noise), level)
                self.assertLess(abs(np.corrcoef(noise, pair.calibration[:len(noise)])[0, 1]), .25)
                self.assertEqual(bench.measure(pair, level, "direct")["delta"], 0.)
            for method in ss.ORDERS:
                values = bench.measure(pair, level, method)
                self.assertLess(values["additive"], 1e-12)
                if level is None:
                    self.assertLess(values["identity"], 1e-12)

    def test_reject_invalid_signals_and_masks(self):
        for bad in ([], [[1.]], [np.nan], [np.inf], [1j], [20], np.zeros(240001)):
            with self.assertRaises(ValueError):
                ss.subtract(bad, np.zeros(400))
        with self.assertRaises(ValueError):
            ss.subtract([0], np.zeros(399))
        with self.assertRaises(ValueError):
            ss.subtract([0], np.zeros(400), "unknown")
        for bad in (np.ones((1, 120)), np.zeros((1, 121)), np.full((1, 121), np.nan),
                    np.full((1, 121), 1.01), np.ones((1, 121), complex)):
            with self.assertRaises(ValueError):
                ss.apply_gain([0.], bad)

    def test_protocol_and_non_overwrite_guards(self):
        bench.verify()
        with patch.object(bench, "CONTROLS", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                bench.run(Path(folder))
