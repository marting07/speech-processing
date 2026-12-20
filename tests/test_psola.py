"""Time-domain synthesis invariants and checks independent of the 4.7 sweep."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_psola as bench
from signal_lab import psola


class PsolaTests(unittest.TestCase):
    def test_identity_uses_marks_even_for_partial_tail_and_preserves_input(self):
        for n in (320, 321, 3279):
            x = np.sin(2*np.pi*178*np.arange(n)/8000)
            original = x.copy()
            x.flags.writeable = False
            result = psola.transform(x)
            self.assertGreater(len(result.analysis), 1)
            np.testing.assert_array_equal(result.analysis, result.synthesis)
            np.testing.assert_array_equal(result.analysis, result.sources)
            np.testing.assert_allclose(result.samples, original, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(x, original)
            self.assertFalse(np.shares_memory(x, result.samples))

    def test_grain_center_taper_and_no_wraparound(self):
        sums, weights = np.zeros(7), np.zeros(7)
        psola._grain(np.arange(7.), 4, 1, 4, sums, weights)
        ramp = .5 + np.sqrt(2)/4
        np.testing.assert_allclose(weights, [ramp, 1., ramp, .5, 0., 0., 0.])
        np.testing.assert_allclose(sums, [3*ramp, 4, 5*ramp, 3, 0., 0., 0.])

    def test_independent_pitch_and_duration_by_positive_crossings(self):
        for hz in (115, 205):
            x = np.sin(2*np.pi*hz*np.arange(4017)/8000)
            for p, d in bench.ROUTES:
                with self.subTest(hz=hz, pitch=p, duration=d):
                    result = psola.transform(x, pitch=p, duration=d)
                    bench.check(x, result, d)
                    y = result.samples[400:-400]
                    crossings = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
                    measured = 8000/np.mean(np.diff(crossings))
                    self.assertAlmostEqual(measured/(hz*p), 1., delta=.02)
                    if p*d > 1:
                        self.assertTrue(np.any(np.diff(result.sources) == 0))
                    if p*d < 1:
                        self.assertGreater(len(result.analysis), len(result.synthesis))

    def test_silence_constant_and_edge_impulses(self):
        for d in (.8, 1., 1.25):
            for value in (0., .4):
                x = np.full(1007, value)
                r = psola.transform(x, pitch=.8, duration=d)
                bench.check(x, r, d)
                np.testing.assert_allclose(r.samples, value, atol=1e-15)
                self.assertFalse(len(r.analysis))
            x = np.r_[1., np.zeros(819), -1.]
            r = psola.transform(x, pitch=1.25, duration=d)
            bench.check(x, r, d)
            # At 0.8 the previous center is 640, 16 samples before the
            # last one. It contributes silence, with its Hann weight.
            end = -1/(1.5+.5*np.cos(np.pi*16/80)) if d == .8 else -1.
            np.testing.assert_allclose(r.samples[[0, -1]], [1., end])
            np.testing.assert_array_equal(r.samples[80:-80], 0.)
            if d == 1:
                np.testing.assert_array_equal(r.samples, x)

    def test_unvoiced_noise_and_separate_voiced_runs(self):
        noise = np.random.default_rng(57).standard_normal(801)
        r = psola.transform(noise, pitch=1.25)
        self.assertEqual(len(r.synthesis), 0)
        np.testing.assert_allclose(r.samples, noise, atol=1e-15)
        tone = np.sin(np.arange(1600)*.12)
        x = np.r_[tone, np.zeros(1600), -tone]
        r = psola.transform(x, pitch=.8, duration=1.25)
        bench.check(x, r, 1.25)
        self.assertTrue(np.any(r.analysis < 1600) and np.any(r.analysis >= 3200))
        np.testing.assert_array_equal(r.samples[2500:3500], 0.)

    def test_determinism_and_polarity(self):
        x = np.cos(2*np.pi*181*np.arange(2601)/8000)
        a = psola.transform(x, pitch=.85, duration=1.15)
        for sign in (-1, 1):
            b = psola.transform(sign*x, pitch=.85, duration=1.15)
            np.testing.assert_array_equal(b.samples, sign*a.samples)
            np.testing.assert_array_equal(b.sources, a.sources)

    def test_invalid_input_and_parameters(self):
        for x in (np.zeros(319), np.zeros((320, 1)), np.zeros(320, complex),
                  np.full(320, np.nan), np.full(320, 17), np.zeros(240001)):
            with self.assertRaises(ValueError):
                psola.transform(x)
        for factor in (0., .799, 1.251, np.nan, True, "1", None):
            for key in ("pitch", "duration"):
                with self.assertRaises(ValueError):
                    psola.transform(np.zeros(320), **{key: factor})

    def test_benchmark_fails_closed(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                bench.run(Path(folder))
        x = np.sin(.2*np.arange(1600))
        r = psola.transform(x)
        for bad in (replace(r, samples=x[:-1]), replace(r, samples=2*x),
                    replace(r, analysis=r.analysis[::-1]), replace(r, sources=r.sources+1)):
            with self.assertRaises(ArithmeticError):
                bench.check(x, bad, 1.)
