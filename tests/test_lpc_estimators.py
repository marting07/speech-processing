"""4.10: independent normal equations, invariants and benchmark controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_lpc_estimators as audit
from signal_lab import lpc_estimators as fit
from signal_lab.controlled_speech import Condition, synthesize
from signal_lab.pole_models import levinson
from signal_lab.sources import _noise


class TestLPCEstimators(unittest.TestCase):
    def setUp(self):
        self.frames = _noise(4*240, 114).reshape(4, 240)
        spec, self.floor = fit.frozen.noise_profile(self.frames)
        self.power = abs(spec)**2

    def assert_normal_lags(self, models, spectrum):
        # Direct cosine sum independent of the FFT implementation.
        grid = 2*np.pi*np.arange(512)/512
        r = spectrum @ np.cos(np.arange(13)[:, None]*grid).T/512
        r[:, 0] *= 1+1e-8
        for p in fit.ORDERS:
            for i in range(1, p+1):
                expected = (models[p]*r[:, abs(i-np.arange(p+1))]).sum(1)
                np.testing.assert_allclose(expected, 0., atol=1e-9)

    def test_levinson_and_zero_floor(self):
        actual = fit.spectral_weighting(self.power, np.zeros_like(self.floor))
        for p, a in levinson(self.frames):
            np.testing.assert_allclose(actual[p], a, atol=1e-12)
        with self.assertRaises(ValueError):
            fit.levinson(np.zeros((1, 13)))

    def test_background_uses_inactive_windows(self):
        active = np.array([False, True, True, False])
        q = self.floor.copy()
        residual = []
        for row in self.power:
            q = np.where(row <= q, .8*q+.2*row, .98*q+.02*row)
            residual.append(np.maximum(row-.95*q, .02*row))
        result = fit.adaptive_correlation(self.power, self.floor, active)
        self.assert_normal_lags(result, np.array(residual)[active])

    def test_weighted_normal_equations(self):
        indices = np.arange(512)
        def smooth(a):
            return (a[..., indices-1]+2*a+a[..., (indices+1) % 512])/4
        ratio = smooth(self.power)/(smooth(self.power)+smooth(self.floor))
        result = fit.spectral_weighting(self.power, self.floor)
        self.assert_normal_lags(result, self.power*(.05+.95*ratio**2))

    def test_ldlt_and_invalid_pivots(self):
        system = np.array([[[4., 2.], [2., 5.]], [[3., -1.], [-1., 4.]]])
        rhs = np.array([[2., 7.], [3., 8.]])
        x = fit.solve_ldlt(system, rhs)
        np.testing.assert_allclose((system @ x[:, :, None])[:, :, 0], rhs)
        with self.assertRaises(ArithmeticError):
            fit.solve_ldlt(-system, rhs)

    def test_modified_covariance_gradient(self):
        models = fit.modified_covariance(self.frames)
        reverse = fit.modified_covariance(self.frames[:, ::-1])
        for p in fit.ORDERS:
            np.testing.assert_allclose(models[p], reverse[p], atol=1e-12)
            for x, a in zip(self.frames, models[p], strict=True):
                rows = np.array([s[t-p:t+1][::-1] for s in (x, x[::-1]) for t in range(p, len(x))])
                ridge = .001*(rows[:, 1:]**2).sum()/p
                gradient = rows[:, 1:].T @ (rows @ a)+ridge*a[1:]
                np.testing.assert_allclose(gradient, 0., atol=1e-10)

    def test_iterative_burg_symmetry_and_residuals(self):
        x = self.frames.copy()
        x[:, 112] *= 200.
        expected = fit.iterative_burg(x)
        ordinary = dict(fit.frozen.burg(x))
        reverse = fit.iterative_burg(x[:, ::-1])
        scaled = fit.iterative_burg(-3*x)
        for p, a in expected.items():
            np.testing.assert_allclose(a, reverse[p], atol=1e-12)
            np.testing.assert_allclose(a, scaled[p], atol=1e-12)
            self.assertFalse(np.allclose(a, ordinary[p]))
            self.assertTrue((abs(fit.frozen.durand_kerner(a)) < 1.).all())

    def test_replay_controls_and_silence(self):
        source = synthesize(Condition("i", "burst", 1., 115, 1., 0), 12)
        backup = source.copy()
        _, models = fit.infer(source)
        _, reference, _ = fit.frozen.infer(source)
        for key in fit.CONTROLS:
            for selector in audit.SELECTORS:
                a = models[key].paths[selector]
                b = reference[key].paths[selector]
                np.testing.assert_array_equal(a.path, b.path)
                np.testing.assert_array_equal(a.final, b.final)
        np.testing.assert_array_equal(backup, source)
        _, models = fit.infer(np.zeros_like(source))
        self.assertTrue(all(not any(m.pools) for m in models.values()))

    def test_denominators_and_clean_controls(self):
        waves = list(audit.signals(97, _noise(2560, 17)))
        self.assertEqual(len(waves), 122)
        self.assertEqual(sum(k == 0 for _, _, _, k, _ in waves), 2)
        np.testing.assert_allclose(waves[2][-1]-waves[0][-1],
                                   (waves[6][-1]-waves[0][-1])/32, atol=1e-14)
        with self.assertRaises(ArithmeticError):
            audit.collect([], {})

    def test_paired_and_missing_errors(self):
        rows = []
        for control, variant in ((0, 1), (1, 0), (0, 1)):
            rows.append([[value]*len(audit.METRICS)+[2. if value else None]*3
                         for value in [control]*3+[variant]*4])
        totals, pairs = audit.aggregate(rows, "contrast", "all", "weak", 32, "D")
        self.assertEqual(totals[0]["mae_f3"], 2.)
        self.assertEqual((pairs[0]["final_joint_gain"], pairs[0]["final_joint_loss"]), (2, 1))
        self.assertTrue(audit.qualifies(pairs[0]))
        self.assertFalse(audit.qualifies(dict(pairs[0], available=0)))
        self.assertFalse(audit.qualifies(dict(pairs[0], step=0, final_f2=-1)))
        self.assertTrue(audit.qualifies(dict(pairs[0], step=2, final_joint=0)))

    def test_no_overwrite_and_manifest(self):
        audit.verify()
        with TemporaryDirectory() as dst, self.assertRaises(FileExistsError):
            audit.run(Path(dst))
