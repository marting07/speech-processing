"""4.6.1: analytical controls, no corpus required."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.benchmark_formant_strategies import combine, decisions, run, verify
from signal_lab.formant_adaptive import path
from signal_lab.formant_strategies import (band_weights, estimate, selective_path,
                                           stable_blocks, track, vote)
from signal_lab.multiorder import Pool
from signal_lab.vocal_tract import VOWELS, synthesize


def frame(penalty, shift=0.):
    hz = np.array([400., 1200., 1400., 2300.])+shift
    cost = np.zeros((4, 3))
    cost[2, 1] = penalty
    return Pool(hz, np.full(4, 80.), np.full(4, 8),
                np.array([[0, 1, 2], [0, 2, 3]]), cost, cost)


class StrategyTests(unittest.TestCase):
    def test_role_specific_optimum(self):
        costs = [6., -2., 4., -2., 8.]
        block = [frame(x) for x in costs]
        w = np.array([[1., .1, 0.], [1., .4, .2], [0., 1., .8], [0., 1., 1.]])
        def total(states):
            edges = sum((200/150*row[1]+3*row[2]) for row, a, b in
                        zip(w, states, states[1:]) if a != b)
            return edges+sum(a*b for a, b in zip(states, costs))
        picked = selective_path(block, w)[:, 1]-1
        self.assertAlmostEqual(total(picked), min(map(total, product((0, 1), repeat=5))))
        np.testing.assert_equal(picked, [0, 1, 0, 0, 0])
        weights = np.array([1., .5, .2, 0.])
        np.testing.assert_equal(selective_path(block, np.repeat(weights[:, None], 3, axis=1)),
                                path(block, weights))
        for invalid in (w[:-1], w+1, w*np.nan):
            with self.assertRaises(ValueError):
                selective_path(block, invalid)

    def test_bands_preserve_roles_and_overlap(self):
        mag = np.zeros((2, 121))
        mag[:, [9, 39, 96]] = 1
        mag[1, 96] = 2
        np.testing.assert_allclose(band_weights(mag), [[1., 1., .7]])
        mag[1, 24] = 1
        weights = band_weights(mag)
        self.assertLess(weights[0, 0], 1.)
        self.assertLess(weights[0, 1], 1.)
        self.assertAlmostEqual(weights[0, 2], .7)
        np.testing.assert_allclose(weights, band_weights(mag*5))

    def test_dynamic_blocks_and_smoothing_reset(self):
        self.assertEqual(list(stable_blocks(np.array([.5, .49, .51]))),
                         [(0, 1), (1, 2), (2, 4)])
        mag = np.zeros((5, 121))
        mag[:3, 30] = 1.
        mag[3:, 60] = 1.
        panel = SimpleNamespace(times=np.arange(5)*.01, magnitude=mag, dt=.01)
        result = estimate(panel, [frame(1.)]*3+[frame(1., 100.)]*2)
        np.testing.assert_equal(result.cuts, [False, False, True, False])
        np.testing.assert_allclose(result.variants["D"].smoothed[:, 0], [400, 400, 400, 500, 500])
        gap = estimate(panel, [frame(1.), None, frame(1.), None, frame(1.)])
        self.assertFalse(gap.cuts.any())
        self.assertTrue(np.isnan(gap.weights).all())
        for variant in gap.variants.values():
            self.assertTrue(np.isnan(variant.smoothed[[1, 3]]).all())

    def test_vote_neighbours_ties_and_whole_triplets(self):
        block = [frame(c) for c in (-2., 2., -3., 10.)]
        g = np.array([p.triples[0] for p in block])
        local = np.array([p.triples[1] for p in block])
        selected, different, wins = vote(block, local, g)
        self.assertTrue(different.all())
        np.testing.assert_equal(wins, [False, True, False, False])
        np.testing.assert_equal(selected[1], local[1])
        np.testing.assert_equal(selected[[0, 2, 3]], g[[0, 2, 3]])
        self.assertFalse(vote(block, g, g)[1].any())

    def test_short_and_silent(self):
        for size, count in ((12, 0), (1600, 8)):
            result = track(np.zeros(size), 16000)
            self.assertEqual(result.weights.shape, (max(count-1, 0), 3))
            for variant in result.variants.values():
                self.assertEqual(variant.measured.shape, (count, 3))
                self.assertTrue(np.isnan(variant.smoothed).all())

    def test_synthetic_audio_is_unchanged(self):
        x, _ = synthesize(VOWELS["u"], VOWELS["i"], seconds=.3)
        saved = x.samples.copy()
        result = track(x.samples)
        np.testing.assert_equal(x.samples, saved)
        self.assertEqual(set(result.variants), {"D", "E", "F"})
        for v in result.variants.values():
            self.assertTrue((np.diff(v.smoothed, axis=1) >= 180).all())
        self.assertFalse((result.local_wins & ~result.disagree).any())

    def test_decision_requires_all_conditions(self):
        methods = ("smoothed", "A", "D", "E", "F")
        tables = dict(
            synthetic=[dict(method=m, joint100=10+int(m != "smoothed"), snr="clean") for m in methods],
            development=[dict(method=m, jumps=4+int(m == "E")) for m in methods],
            nuclei=[dict(method=m, formant=k, mae_hz=15.) for m in methods for k in (1, 2, 3)],
            paired=[dict(method=m, group=g, both_hit=6 if g == "control" else int(m != "F"))
                    for m in methods for g in ("lost", "control")])
        self.assertEqual([r["candidate"] for r in decisions(tables)], [1, 0, 0])

    def test_input_and_output_guards(self):
        verify()
        with self.assertRaises(ValueError):
            combine("development", [])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
