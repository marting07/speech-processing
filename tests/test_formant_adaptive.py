"""Independent small oracles and regression guards for stage 4.6."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_formant_adaptive import decision, infer, run, step_masks, verify
from signal_lab.formant_adaptive import VARIANTS, acoustic_weights, estimate, path, track
from signal_lab.formant_tracking import best_path
from signal_lab.multiorder import Pool
from signal_lab.vocal_tract import VOWELS, synthesize


def frame(cost, shift=0.):
    hz = np.array([400., 1200., 1800., 2600.])+shift
    score = np.zeros((4, 3))
    score[2, 1] = cost
    return Pool(hz, np.full(4, 100.), np.full(4, 8),
                np.array([[0, 1, 2], [0, 2, 3]]), score, score)


class AdaptiveTests(unittest.TestCase):
    def test_spectral_and_energy_terms(self):
        # Same spectrum, factor four in power: (4-1)/(4+1) = 0.6.
        mag = np.array([[0., 1., 0.], [0., 2., 0.], [2., 0., 2.],
                        [2., 0., 2.], [0., 0., 0.], [0., 0., 0.]])
        np.testing.assert_allclose(acoustic_weights(mag), [.7, .5, 1., 0., 0.])
        np.testing.assert_allclose(acoustic_weights(mag*3), acoustic_weights(mag))
        with self.assertRaises(ValueError):
            acoustic_weights([[-1, 2]])

    def test_weighted_optimum_by_enumeration(self):
        weights = [.95, .1, 0., .7, .2]
        penalties = [1., -8., 1.5, -1., 2., -9.]
        block = [frame(cost) for cost in penalties]
        # Any change moves both upper formants above the 450 Hz cap.
        def objective(states):
            return sum(a*b for a, b in zip(states, penalties)) + sum(
                6*w for w, a, b in zip(weights, states, states[1:]) if a != b)
        chosen = tuple(path(block, weights)[:, 1]-1)
        optimum = min(map(objective, product((0, 1), repeat=len(block))))
        self.assertAlmostEqual(objective(chosen), optimum)
        np.testing.assert_equal(path(block, np.ones(5)), best_path(block))
        np.testing.assert_equal(path(block, np.zeros(5))[:, 1], 1+(np.array(penalties) < 0))
        for bad in ([1.], [-1.]*5, [1.1]*5, [np.nan]*5):
            with self.assertRaises(ValueError):
                path(block, bad)

    def test_context_includes_only_own_window(self):
        core = [frame(.5) for _ in range(5)]
        bounded = estimate(core, np.ones(4), .01)
        extended = estimate([frame(-12.)]+core+[frame(-12.)], np.ones(6), .01)
        for key in ("A", "C"):
            np.testing.assert_equal(bounded[key].measured[2], extended[key].measured[3])
            np.testing.assert_equal(bounded[key].smoothed[2], extended[key].smoothed[3])
        self.assertNotEqual(bounded["B"].measured[2, 1], extended["B"].measured[3, 1])
        # With unchanging role assignment, even RTS must not see the outer shift.
        extended = estimate([frame(2., 100.)]+core+[frame(2., 100.)], np.ones(6), .01)
        for key in ("A", "C"):
            np.testing.assert_equal(bounded[key].smoothed[2], extended[key].smoothed[3])
        self.assertNotAlmostEqual(extended["B"].smoothed[3, 0], 400.)

    def test_singleton_gap_and_weight_effect(self):
        block = [frame(1.), frame(-1.), frame(1.), None, frame(-2.)]
        out = estimate(block, np.array([.01, .01, 1., 1.]), .01)
        for key in VARIANTS:
            self.assertTrue(np.isnan(out[key].smoothed[3]).all())
            self.assertEqual(out[key].measured[4, 1], 1800.)
        self.assertEqual(out["A"].measured[1, 1], 1200.)
        for key in ("B", "C"):
            self.assertEqual(out[key].measured[1, 1], 1800.)

    def test_audio_and_coverage(self):
        x, _ = synthesize(VOWELS["u"], VOWELS["i"], seconds=.3)
        original = x.samples.copy()
        times, series = infer(x.samples)
        self.assertEqual(len(times), 28)
        self.assertEqual(len(series), 10)
        np.testing.assert_equal(original, x.samples)
        for y in series.values():
            self.assertTrue((np.diff(y[np.isfinite(y).all(1)], axis=1) >= 180).all())
        for size, count in ((20, 0), (1600, 8)):
            output = track(np.zeros(size), fs=16000)
            self.assertEqual(len(output.times), count)
            self.assertTrue(np.isnan(output.variants["C"].smoothed).all())

    def test_transition_windows(self):
        near, far = step_masks(48, 2000)
        np.testing.assert_equal(np.flatnonzero(near), [21, 22, 25, 26])
        np.testing.assert_equal(np.flatnonzero(~(near | far)), [23, 24])
        self.assertFalse((near & far).any())

    def test_no_promotion_on_tradeoff(self):
        methods = ("smoothed", *VARIANTS)
        tables = dict(
            synthetic=[dict(method=m, joint100=5+(m != "smoothed"), snr="clean") for m in methods],
            development=[dict(method=m, jumps=10+(m == "B")) for m in methods],
            nuclei=[dict(method=m, mae_hz=20.) for m in methods for _ in range(3)],
            paired=[dict(method=m, group=g, both_hit=6-(m == "C") if g == "control" else 1)
                    for m in methods for g in ("lost", "control")])
        self.assertEqual([r["candidate"] for r in decision(tables)], [1, 0, 0])

    def test_protected_inputs_and_output(self):
        verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
