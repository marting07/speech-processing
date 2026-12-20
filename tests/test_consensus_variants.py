"""Isolated synthetic checks for stage 4.8."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_consensus_variants import (METHODS, Totals, collect, decisions,
                                                  individual, run, verify)
from signal_lab.consensus_variants import alternatives, flatness, infer, role_support, trajectory
from signal_lab.controlled_speech import conditions, stimuli
from signal_lab.formant_costs import components
from signal_lab.formant_tracking import track
from signal_lab.multiorder import pool


def fixture():
    spectrum = np.ones(121)
    mdl = np.array([0., 10., 30., 70.])
    frame = pool([(300., 90., 6), (800., 90., 12), (875., 45., 8),
                  (890., 60., 8), (1500., 135., 10), (2600., 90., 6)], spectrum, mdl)
    return frame, components(frame, spectrum, mdl), spectrum


class TestVariants(unittest.TestCase):
    def test_flatness_limits_and_scaling(self):
        self.assertEqual(flatness([0., 0.]), 0.)
        self.assertAlmostEqual(flatness([1., 1., 1.]), 1.)
        self.assertAlmostEqual(flatness([1., 4.]), .8)
        self.assertAlmostEqual(flatness([1., 4.]), flatness([1e-16, 4e-16]))
        self.assertLess(flatness([1., 0., 0.]), .001)
        for x in ([], [-1., 1.], [np.nan], [[1.]]):
            with self.assertRaises(ValueError):
                flatness(x)

    def test_support_is_role_specific(self):
        frame, _, _ = fixture()
        # In F2, order 8 gives max(.5, .4), order 10 gives zero. Order 6
        # cannot occupy the middle position. The same order never votes.
        self.assertAlmostEqual(role_support(frame)[1, 1], .25)
        only = replace(frame, triples=np.array([[0, 1, 5]]))
        self.assertEqual(role_support(only)[1, 1], 0.)
        self.assertEqual(role_support(only)[2, 1], .5)
        self.assertEqual(role_support(only)[2, 2], 0.)

    def test_isolated_deltas_and_combination(self):
        frame, terms, spectrum = fixture()
        before = frame.consensus.copy()
        variants = alternatives(frame, terms, spectrum)
        delta = {name: p.consensus-before for name, p in variants.items()}
        np.testing.assert_allclose(delta["A"], -.5*terms[:, :, 0])
        np.testing.assert_allclose(delta["C"], -.5*terms[:, :, 1])
        self.assertAlmostEqual(delta["B"][1, 1], -.6*.25-terms[1, 1, 4])
        np.testing.assert_allclose(delta["D"], delta["A"]+delta["B"]+delta["C"], atol=1e-12)
        for p in variants.values():
            self.assertIs(p.triples, frame.triples)
            self.assertIs(p.local, frame.local)
            self.assertIsNot(p.consensus, frame.consensus)
        np.testing.assert_array_equal(frame.consensus, before)

    def test_local_flatness_is_not_global(self):
        frame, terms, spectrum = fixture()
        spectrum[-1] = 1000.
        costs = alternatives(frame, terms, spectrum)
        self.assertAlmostEqual(costs["C"].consensus[1, 1]-frame.consensus[1, 1], .2)
        self.assertAlmostEqual(costs["A"].consensus[1, 1]-frame.consensus[1, 1], -.1)

    def test_frozen_trajectory_and_silence(self):
        audio = next(stimuli())[2]
        original = audio.copy()
        fit = track(audio)
        times, series = infer(audio)
        self.assertEqual(tuple(series), METHODS)
        np.testing.assert_array_equal(times, fit.times)
        np.testing.assert_array_equal(series["4.5"], fit.smoothed)
        for y in series.values():
            np.testing.assert_array_equal(np.isfinite(y), np.isfinite(fit.measured))
        np.testing.assert_array_equal(audio, original)
        for y in infer(np.zeros(800))[1].values():
            self.assertTrue(np.isnan(y).all())

    def test_gap_and_tie_order(self):
        frame, _, _ = fixture()
        tied = replace(frame, consensus=np.zeros_like(frame.consensus))
        y, smoothed = trajectory([tied, None, tied])
        np.testing.assert_array_equal(y[0], frame.hz[frame.triples[0]])
        self.assertTrue(np.isnan(y[1]).all())
        np.testing.assert_array_equal(y, smoothed)

    def test_frame_thresholds_and_boundaries(self):
        y = np.array([100., 450., 801., np.nan, 1800.])
        valid = np.ones(5, bool)
        baseline = np.array([False, True, True, False, True])
        counts = individual(y, np.zeros_like(y), valid, baseline)
        self.assertEqual(counts, Counter(hits=1, gains=1, losses=3, jumps=1))
        series = {name: np.repeat(y[:, None], 3, axis=1) for name in METHODS}
        groups = defaultdict(Totals)
        regions = {"transition": np.arange(5) < 2, "steady": np.arange(5) >= 2}
        collect(groups, defaultdict(Counter), Counter(), next(conditions()), "clean",
                regions, np.zeros((5, 3)), series)
        item = groups["all", "all", "voiced", "A"]
        self.assertEqual((item.clips, item.frames, item.detected, item.adjacent, item.jumps),
                         (1, 5, 4, 1, 0))

    def test_decision_rejects_marginal_losses_and_extra_jumps(self):
        groups, wins = defaultdict(Totals), Counter()
        for name in METHODS[1:]:
            groups["all", "all", "voiced", name].joint100 = 1
            wins[name, next(conditions())] = 1
        groups["all", "all", "voiced", "B"].jumps = 1
        groups["all", "all", "voiced", "C"].error2 = 1
        groups["all", "u", "voiced", "4.5"].joint100 = 1
        for name in ("A", "B", "C"):
            groups["all", "u", "voiced", name].joint100 = 1
        self.assertEqual([r["replicate"] for r in decisions(groups, wins)], [1, 0, 0, 0])

    def test_frozen_manifest_and_protected_output(self):
        verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
