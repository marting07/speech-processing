"""Synthetic checks for offline tracking, independent of MSWC."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.benchmark_formant_tracking import nuclei, run, scores
from scripts.vowel_agreement import Reading
from signal_lab.formant_tracking import best_path, smooth, track
from signal_lab.multiorder import compare
from signal_lab.vocal_tract import FS, VOWELS, synthesize


def frame(costs):
    hz = np.array([300., 900., 1400., 2600.])
    local = np.zeros((4, 3))
    local[1:3, 1] = costs
    return SimpleNamespace(hz=hz, consensus=local, triples=np.array([[0, 1, 3], [0, 2, 3]]))


class TrackingTests(unittest.TestCase):
    def test_non_greedy_path_vs_exhaustive_search(self):
        costs = [(0, 1), (6, 0), (20, 0), (2, 0)]
        def objective(states):
            return sum(c[s] for c, s in zip(costs, states)) + 3*sum(np.diff(states) != 0)
        opt = min(product(range(2), repeat=len(costs)), key=objective)
        picks = best_path([frame(c) for c in costs]+[None, frame((0, 0))])
        self.assertEqual(tuple(p[1]-1 for p in picks[:4]), opt)
        self.assertEqual(opt[0], 1)
        self.assertIsNone(picks[4])
        self.assertEqual(picks[5][1], 1)
        self.assertEqual(best_path([None, None]), [None, None])

    def test_backward_pass_vs_batch_least_squares(self):
        # Unknowns: initial position, velocity, then one acceleration per step.
        h = .01
        y = np.array([500., 520., 498., 538., 540.])
        n = len(y)
        basis = np.eye(n+1)
        pos, vel = basis[0], basis[1]
        rows = [pos]
        for accel in basis[2:]:
            pos = pos+h*vel+.5*h*h*accel
            vel = vel+h*accel
            rows.append(pos)
        design = np.array(rows)
        matrix = np.vstack([design/20., basis[1]/1000., basis[2:]/np.sqrt(4e9)])
        expected = design @ np.linalg.lstsq(matrix, np.r_[y/20., np.zeros(n)], rcond=None)[0]
        obs = y[:, None] + [0, 850, 2100]
        actual = smooth(obs, np.full_like(obs, 100.), h)
        np.testing.assert_allclose(actual, expected[:, None]+[0, 850, 2100], atol=1e-6, rtol=0)

    def test_resets_and_invalid_triplets(self):
        hz = np.array([[320, 950, 2500], [350, 980, 2490], [np.nan]*3,
                       [400, 1500, 2700], [400, 2100, 2700], [400, 405, 2700]])
        result = smooth(hz, np.full_like(hz, 120.), .01)
        self.assertTrue(np.isnan(result[[2, 5]]).all())
        np.testing.assert_array_equal(result[3:5], hz[3:5])
        with self.assertRaises(ValueError):
            smooth(hz, hz[:1], .01)

    def test_glide_and_frozen_methods(self):
        audio, ref = synthesize(VOWELS["u"], VOWELS["i"], seconds=.5)
        original = audio.samples.copy()
        result = track(audio.samples, FS)
        prior = compare(original, FS, methods=("Fusion", "Consensus"))
        np.testing.assert_equal(result.fusion, prior["Fusion"].states[:, :3])
        np.testing.assert_equal(result.local, prior["Consensus"].measured)
        np.testing.assert_equal(audio.samples, original)
        self.assertTrue(np.isin(result.orders, [0, 6, 8, 10, 12]).all())
        self.assertTrue((np.diff(result.smoothed, axis=1) >= 180).all())
        self.assertLess(np.mean(abs(result.smoothed-ref.frequencies(result.times))), 40)
        for observed, choices in zip(result.measured, result.candidates):
            self.assertTrue(np.isin(observed, choices).all())

    def test_omissions_resampling_and_metrics(self):
        silent = np.zeros(1600)
        fit = track(silent, 16000)
        self.assertEqual(len(fit.times), 8)
        self.assertTrue(np.isnan(fit.smoothed).all())
        self.assertEqual(track(silent[:50]).measured.shape, (0, 3))
        ref = Reading(0, 100, (300, 900, None))
        rows = list(nuclei([(silent, ref)]))
        self.assertEqual([r["references"] for r in rows[:3]], [1, 1, 0])
        self.assertTrue(all(r["mae_hz"] is None for r in rows))
        _, truth = synthesize(VOWELS["a"])
        row = next(scores([("hold", "clean", silent, truth)]))
        self.assertEqual((row["detected"], row["joint100"]), (0, 0))
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))

    def test_ui_overlay_offsets_and_cache(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        from signal_lab.sources import generate
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Formant tracking 4.5")
        audio, ref = synthesize(VOWELS["a"], VOWELS["i"], seconds=.5)
        page._replace(audio, .1, tract=ref)
        ui = page.formant_tracks
        fit = ui.fit
        np.testing.assert_allclose(ui.times, .1+fit.times)
        self.assertIn("Joint", page.summary.text())
        self.assertEqual(len(ui.axis.images), 1)
        ui.poles.setChecked(True)
        ui.method.setCurrentIndex(1)
        self.assertIs(ui.fit, fit)
        ui.click(SimpleNamespace(inaxes=ui.axis, button=1, xdata=ui.times[2]))
        self.assertIn("Frame 3 ", ui.readout.text())
        ui.noise.setCurrentText("20")
        self.assertIsNot(ui.fit, fit)
        page._replace(generate("Silence", seconds=.1), 0.)
        self.assertFalse(ui.target.isEnabled())
        self.assertNotIn("Joint", page.summary.text())
        page._replace(generate(seconds=.01), 0.)
        self.assertIsNone(ui.axis)
        self.assertIn("No complete frames", page.summary.text())
        page.view.setCurrentText("LPC multi-order 4.2")
        self.assertTrue(ui.isHidden())
        app.processEvents()
