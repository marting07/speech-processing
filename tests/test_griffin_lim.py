"""5.6: independent DFT oracle, phase isolation and frozen references."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_griffin_lim as bench
from signal_lab import griffin_lim as gl, transforms as tr
from signal_lab.controlled_speech import stimuli
from signal_lab.sources import _noise


class GriffinLimTests(unittest.TestCase):
    def test_first_update_against_direct_dft_and_explicit_overlap(self):
        x = np.cos(.31*np.arange(137))
        w = .54 - .46*np.cos(2*np.pi*np.arange(240)/239)
        centers = np.array([0, 80, 160])

        def direct(y):
            padded = np.pad(y, (120, 240))
            return np.array([tr.dft(padded[i:i+240]*w) for i in centers])

        target = abs(direct(x))
        initial = direct(_noise(len(x), 560001))
        result = gl.recover(target[:, :121], len(x), iterations=1)
        for step in (0, 1):
            total = np.zeros(400)
            weights = np.zeros(400)
            for center, frame, goal in zip(centers, initial, target, strict=True):
                region = slice(center, center+240)
                total[region] += w * tr.idft(goal*frame/abs(frame)).real
                weights[region] += w*w
            expected = (total/weights)[120:120+len(x)]
            np.testing.assert_allclose(result.snapshots[step], expected, atol=1e-11, rtol=0)
            initial = direct(expected)
            error = np.sqrt(np.sum((abs(initial)-target)**2)/np.sum(target**2))
            self.assertAlmostEqual(result.errors[step], error, places=11)

    def test_magnitude_does_not_carry_sign_and_restarts_are_exact(self):
        x = np.sin(.173*np.arange(1703))
        target = gl.magnitude(x)
        self.assertEqual(target.shape, (23, 121))
        self.assertTrue(np.isrealobj(target))
        target.setflags(write=False)
        result = gl.recover(target, len(x))
        bench.check_curve(result.errors)
        self.assertEqual(tuple(result.snapshots), gl.STEPS)
        other = gl.recover(gl.magnitude(-x), len(x), iterations=4)
        np.testing.assert_array_equal(result.errors[:5], other.errors)
        np.testing.assert_array_equal(result.snapshots[4], other.snapshots[4])
        for step, y in result.snapshots.items():
            self.assertEqual(result.errors[step], gl.relative_error(target, gl.magnitude(y)))

    def test_silence_and_impulses_at_edges_partial_frames_and_nyquist(self):
        for length in (1, 79, 80, 81, 240, 241, 2563):
            x = np.zeros(length)
            silent = gl.recover(gl.magnitude(x), length, iterations=1)
            np.testing.assert_array_equal(silent.errors, [0., 0.])
            np.testing.assert_array_equal(silent.snapshots[1], x)
            x[0], x[-1] = .5, -.8
            for wave in (x, (-1.)**np.arange(length)):
                r = gl.recover(gl.magnitude(wave), length, iterations=3)
                self.assertTrue(np.all(np.diff(r.errors) <= 1e-10))
                self.assertEqual(len(r.snapshots[3]), length)
                self.assertTrue(np.isfinite(r.snapshots[3]).all())

    def test_zero_bins_self_conjugate_edges_and_full_energy_weights(self):
        bins = np.zeros((1, 240), complex)
        bins[0, :3] = [-1+2j, 1j, 0]
        bins[0, 120] = -3-4j
        target = np.ones((1, 121))
        row = gl._project(bins, target)[0]
        np.testing.assert_array_equal(row[[0, 1, 2, 120, 239]], [-1, 1j, 1, -1, -1j])
        np.testing.assert_array_equal(row[1:], row[:0:-1].conj())
        for column, factor in ((0, 1), (1, 2), (120, 1)):
            test = target.copy()
            test[0, column] = 0.
            self.assertAlmostEqual(gl.relative_error(target, test), np.sqrt(factor/240))

    def test_rejects_complex_power_errors_and_wrong_geometry(self):
        matrix = gl.magnitude(np.ones(401))
        for bad in (matrix.astype(complex), matrix[:, :-1], matrix[:-1], -matrix,
                    matrix*0+np.nan, matrix*0+np.inf, matrix*0+5000):
            with self.assertRaises(ValueError):
                gl.recover(bad, 401)
        for n, it in ((0, 1), (401., 1), (401, -1), (401, 33), (401, True)):
            with self.assertRaises(ValueError):
                gl.recover(matrix, n, iterations=it)

    def test_protocol_guards(self):
        bench.verify()
        _, _, rows = bench.evaluate(next(stimuli()))
        self.assertEqual(tuple(rows), bench.ROUTES)
        self.assertLess(rows["GL32"]["error"], rows["GL0"]["error"])
        self.assertTrue(all(r["windows"] == 21 for r in rows.values()))
        for invalid in (np.zeros(33), np.full(33, np.nan), np.arange(33), np.zeros(32)):
            with self.assertRaises(ArithmeticError):
                bench.check_curve(invalid)
        with self.assertRaises(ArithmeticError):
            bench.reconcile([])
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            bench.run(Path(folder))
