"""Mathematical controls and frozen-path checks for 4.9."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_robust_lpc as audit
from signal_lab.consensus_variants import infer as frozen
from signal_lab.controlled_speech import Condition, synthesize
from signal_lab.f3_entry import paired_mix
from signal_lab.f3_noise import noise_seed
from signal_lab.pole_models import burg, levinson
from signal_lab.robust_lpc import (BANKS, MAX_ORDER, ORDERS, SELECTORS, corrected_lpc,
                                   durand_kerner, estimators, ifft, infer, lattice,
                                   noise_profile, prepare, subtract)
from signal_lab.sources import _noise


class TestRobustLPC(unittest.TestCase):
    def setUp(self):
        self.frames = _noise(240*6, 145).reshape(6, 240)

    def test_floor_and_linear_lags(self):
        x = np.zeros_like(self.frames)
        x[:, 0] = [6., 5., 4., 3., 2., 1.]
        _, floor = noise_profile(x)
        np.testing.assert_allclose(floor, 4/(-np.log(.8)))
        spectrum, floor = noise_profile(self.frames)
        np.testing.assert_allclose(floor[1:], floor[:0:-1])
        lags = ifft(abs(spectrum)**2).real[:, :MAX_ORDER+1]
        for i in range(MAX_ORDER+1):
            expected = (self.frames[:, :240-i]*self.frames[:, i:]).sum(axis=1)
            np.testing.assert_allclose(lags[:, i], expected, atol=1e-10)

    def test_regularization_zero_and_adaptive_weighting(self):
        x = self.frames.copy()
        x[:, 40] *= 200
        raw = dict(burg(x))
        regular = lattice(x, np.zeros(len(x)))
        for p in ORDERS:
            np.testing.assert_allclose(regular[p], raw[p], atol=1e-12)
        self.assertFalse(np.allclose(lattice(x)[6], raw[6]))
        self.assertFalse(np.allclose(lattice(x, np.ones(len(x)))[6], raw[6]))
        np.testing.assert_allclose(lattice(3*x)[12], lattice(x)[12], atol=1e-12)

    def test_noise_free_autocorrelation_and_backoff(self):
        spec, _ = noise_profile(self.frames)
        lags = ifft(abs(spec)**2).real[:, :MAX_ORDER+1]
        original, strength = corrected_lpc(lags, np.zeros(MAX_ORDER+1))
        np.testing.assert_array_equal(strength, .8)
        for p, coefficients in levinson(self.frames):
            np.testing.assert_allclose(original[p], coefficients, atol=1e-12)
        _, reduced = corrected_lpc(lags, 2*lags[0])
        self.assertEqual(reduced[0], .4)
        fallback, used = corrected_lpc(lags, 1000*lags[0])
        np.testing.assert_array_equal(used, 0.)
        for p in ORDERS:
            np.testing.assert_array_equal(fallback[p], original[p])

    def test_unstable_high_order_retries_whole_family(self):
        lags = np.zeros((1, 13))
        lags[0, 0] = 1
        noise = np.zeros(13)
        noise[12] = 2.
        coeff, used = corrected_lpc(lags, noise)
        self.assertEqual(used[0], .4)
        self.assertAlmostEqual(coeff[12][0, -1], .8, places=7)
        with self.assertRaises(ValueError):
            corrected_lpc(lags*0, noise)

    def test_phase_preserved_and_floor(self):
        spec, floor = noise_profile(self.frames)
        np.testing.assert_allclose(subtract(spec, 0*floor, 240), self.frames, atol=1e-12)
        np.testing.assert_allclose(subtract(spec, np.full_like(floor, 1e9), 240),
                                   np.sqrt(.05)*self.frames, atol=1e-12)
        np.testing.assert_array_equal(subtract(spec*0, floor, 240), 0.)

    def test_silence_and_no_invented_candidates(self):
        times, banks, strength = infer(np.zeros(800))
        self.assertEqual(len(strength), 0)
        for result in banks.values():
            self.assertEqual(result.pools, [None]*len(times))
            for path in SELECTORS:
                scores = audit.score(result, path, 0, np.array([300., 1800., 2900.]))
                self.assertEqual(sum(scores.values()), 0)

    def test_stable_banks_and_frozen_trajectories(self):
        x = synthesize(Condition("i", "burst", .9, 115, 1., 0), 470121)
        waves, _ = paired_mix(x, noise_seed(121, 1))
        for wave in waves.values():
            backup = wave.copy()
            times, results, _ = infer(wave)
            old_times, old = frozen(wave)
            np.testing.assert_array_equal(times, old_times)
            self.assertEqual(tuple(results), BANKS)
            for path in SELECTORS:
                np.testing.assert_array_equal(results["Burg"].paths[path].final, old[path])
            models, _ = estimators(prepare(wave, 8000))
            for model in models.values():
                for p in ORDERS:
                    self.assertTrue((abs(durand_kerner(model[p])) < 1.).all())
            np.testing.assert_array_equal(wave, backup)

    def test_paired_denominators(self):
        rows = []
        for i, (base, new) in enumerate(((0, 1), (1, 0), (0, 1))):
            for bank, value in (("Burg", base), ("LPC-A", new)):
                rows.append(dict(config=97, frame=8, draw=i, level="weak", selector="4.5",
                                 bank=bank, **dict.fromkeys(audit.METRICS, value)))
        controls = {audit.key(r): r for r in rows if r["bank"] == "Burg"}
        table = audit.summarize(rows, controls)
        r = next(r for r in table if r["factor"] == "all" and r["bank"] == "LPC-A")
        self.assertEqual((r["gain"], r["loss"], r["net"], r["n"]), (2, 1, 1, 3))
        with self.assertRaises(ArithmeticError):
            audit.check_reference([])

    def test_frozen_chain_and_existing_directory(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
