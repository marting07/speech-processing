"""6.3: check LMS timing, streaming state and synthetic separation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_lms as bench
from signal_lab import adaptive_panel as panel, controlled_speech as speech
from signal_lab.lms import LMS


class LMSTests(unittest.TestCase):
    def test_predict_before_update_with_two_delays(self):
        model = LMS()
        result = model.process([1., 0., 1.], [2., 1., 0.])
        # First update w0=.002. Second error=-.002 gives w1=-.000004.
        np.testing.assert_allclose(result.prediction, [0., .002, -.000004], atol=1e-15)
        np.testing.assert_allclose(result.samples, [1., -.002, 1.000004], atol=1e-15)
        expected = np.zeros(12)
        expected[:3] = [.001998, -.000004+.001000004, .002000008]
        np.testing.assert_allclose(model.weights, expected, atol=1e-15)

    def test_causal_irregular_chunks_and_restart(self):
        d = np.sin(.19*np.arange(1567))
        x = np.cos(.31*np.arange(1567))
        d.flags.writeable = x.flags.writeable = False
        full = LMS()
        output = full.process(d, x)
        stream = LMS()
        boundaries = (0, 1, 3, 41, 260, 1200, len(x))
        results = [stream.process(d[a:b], x[a:b]) for a, b in zip(boundaries, boundaries[1:])]
        np.testing.assert_array_equal(np.concatenate([r.samples for r in results]), output.samples)
        np.testing.assert_array_equal(stream.weights, full.weights)
        np.testing.assert_array_equal(stream.history, full.history)
        np.testing.assert_array_equal(LMS().process(d[:261], x[:261]).samples, output.samples[:261])
        np.testing.assert_allclose(output.samples+output.prediction, d, atol=1e-15)

    def test_invalid_or_overflowing_block_is_atomic(self):
        stream = LMS()
        stream.process([1.], [1.])
        before = stream.weights.copy(), stream.history.copy()
        for bad in ([], [1, 2], [1j], [np.inf], [np.nan], [[1.]], ["1"]):
            with self.assertRaises(ValueError):
                stream.process([1.], bad)
            with self.assertRaises(ValueError):
                stream.process(bad, [1.])
        with self.assertRaises(ArithmeticError):
            stream.process([1., 1e250], [1., 1e250])
        np.testing.assert_array_equal(stream.weights, before[0])
        np.testing.assert_array_equal(stream.history, before[1])

    def test_null_reference_identity_and_causal_channel(self):
        x = np.r_[1., np.zeros(14)]
        np.testing.assert_array_equal(panel.propagate(x), np.r_[0., 0., .8, -.32, .12, 0., 0., .23, np.zeros(7)])
        np.testing.assert_array_equal(LMS().process(x, np.zeros_like(x)).samples, x)
        np.testing.assert_array_equal(LMS().process(np.zeros_like(x), x).samples, 0.)

    def test_panel_is_paired_not_direct_noise_and_decomposes(self):
        cases = panel.panel(0, next(speech.conditions()))
        for kind in panel.NOISES:
            base = cases[kind, 0]
            for level in panel.LEVELS:
                pair = cases[kind, level]
                self.assertIs(base.reference, pair.reference)
                self.assertIs(base.independent, pair.independent)
                noise = pair.mixture-pair.clean
                self.assertAlmostEqual(panel.attenuation(pair.clean, noise), level)
                self.assertFalse(np.allclose(noise, pair.reference))
                self.assertAlmostEqual(np.corrcoef(noise, panel.propagate(pair.reference))[0, 1], 1.)
                self.assertLess(abs(np.corrcoef(noise, pair.independent)[0, 1]), .25)
            for arm in panel.ARMS:
                row = bench.measure(base, arm)
                self.assertEqual(row["curve"].shape, (8,))
                self.assertLess(row["additive"], 1e-12)
                self.assertEqual(row["chunk"], 0.)
            with self.assertRaises(ValueError):
                base.auxiliary("unknown")

    def test_controls_and_non_overwrite(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        with TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                bench.run(Path(root))
