"""Independent controls for the complex estimator, not the energy tracker."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_kalman_enhancement as bench
from signal_lab import kalman_enhancement as k, spectral_subtraction as ss


class KalmanEnhancementTests(unittest.TestCase):
    def test_scalar_first_step_and_memory_when_measurement_has_zero_weight(self):
        gain, p, error = k._riccati(np.array([[3.], [0.]]), np.array([1.]))
        self.assertAlmostEqual(gain[0, 0], .75)
        self.assertAlmostEqual(p[0, 0], .75)
        self.assertAlmostEqual(gain[1, 0], .49*.75/(1+.49*.75))
        self.assertLess(error, 1e-14)
        y = np.ones((3, 121), complex)
        g = np.zeros((3, 121))
        g[0] = 1
        estimates = k._filter_bins(y, g)
        np.testing.assert_allclose(estimates[:, 0], [1, .7, .49])
        np.testing.assert_allclose(estimates[:, -1], estimates[:, 0])
        self.assertAlmostEqual(estimates[1, 1], .7*np.exp(2j*np.pi/3))

    def test_two_frame_complex_weighted_least_squares(self):
        # Eliminate the first unknown of the 2x2 Hermitian normal equations.
        r, s0, s1 = 1.3, .9, 2.4
        y0, y1 = 1+3j, -2+.3j
        a = .7*np.exp(2j*np.pi/3)
        q = (1-.49)*s1
        b00 = 1/s0 + 1/r + abs(a)**2/q
        b11 = 1/q + 1/r
        precision = b11 - abs(a/q)**2/b00
        expected = (y1/r + (a/q)*y0/r/b00)/precision
        y = np.zeros((2, 121), complex)
        y[:, 1] = y0, y1
        gain, variance, _ = k._riccati(np.array([[s0]*121, [s1]*121]), np.full(121, r))
        self.assertAlmostEqual(k._filter_bins(y, gain)[1, 1], expected, places=13)
        self.assertAlmostEqual(variance[1, 1], 1/precision, places=13)

    def test_complete_calibration_frames_and_power_edges(self):
        x = np.cos(.13*np.arange(320))
        mix = ss._analyze(x, 1)
        noise = ss._analyze(np.sin(.21*np.arange(400)), 400)
        speech, r = k._variances(mix, noise)
        # Only centers 160 and 240 have an entire window.
        np.testing.assert_allclose(r, np.mean(abs(noise.bins[2:4, :121])**2, axis=0))
        power = abs(mix.bins[:, :121])**2
        for i, neighbor in ((0, 1), (-1, -2)):
            np.testing.assert_allclose(speech[i], np.maximum((3*power[i]+power[neighbor])/4-r, 0.))

    def test_null_calibration_identity_and_silence(self):
        for n in (1, 79, 240, 2561):
            x = np.cos(.11*np.arange(n))
            x.flags.writeable = False
            result = k.enhance(x, np.zeros(400))
            np.testing.assert_array_equal(result.gain, 1.)
            np.testing.assert_array_equal(result.variance, 0.)
            np.testing.assert_allclose(result.samples, x, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(k.enhance(np.zeros(37), np.ones(400)).samples, 0)

    def test_frozen_gain_replay_and_restart(self):
        x = np.sin(.08*np.arange(803))
        v = .3*np.cos(.31*np.arange(803))
        y = k.enhance(x+v, v[::-1])
        self.assertTrue(np.all((y.gain >= 0) & (y.gain <= 1)))
        self.assertTrue(np.all(y.variance >= 0))
        np.testing.assert_allclose(k.replay(x, y.gain)+k.replay(v, y.gain), y.samples, atol=1e-12)
        np.testing.assert_array_equal(k.enhance(x+v, v[::-1]).samples, y.samples)

    def test_reject_invalid_input_and_weights(self):
        for bad in ([], [[1]], [np.nan], [np.inf], [1j], [17], ["x"]):
            with self.assertRaises(ValueError):
                k.enhance(bad, np.zeros(400))
        with self.assertRaises(ValueError):
            k.enhance([1], np.zeros(399))
        for bad in (np.zeros((2, 121)), np.zeros((1, 120)), *(
                np.full((1, 121), v) for v in (np.nan, 1.1, -.01, 1j))):
            with self.assertRaises(ValueError):
                k.replay([1], bad)

    def test_protocol_replay_and_no_overwrite(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        name = "wiener_62.csv"
        with (bench.ROOT/"docs"/name).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        bench.check_replay(name, rows, 42)
        with self.assertRaises(ValueError):
            bench.check_replay(name, rows[:-1], 42)
        with self.assertRaises(ArithmeticError):
            bench.check_replay(name, [dict(rows[0], signals=0), *rows[1:]], 42)
        with TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                bench.run(Path(root))
