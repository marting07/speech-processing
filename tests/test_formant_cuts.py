"""Regression tests for the isolated 4.8.3 smoothing comparison."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_formant_cuts as bench
from signal_lab.formant_cuts import DT, POLICIES, Trajectory, compare, recombine
from signal_lab.formant_tracking import smooth


class TestFormantCuts(unittest.TestCase):
    def setUp(self):
        self.hz = np.tile([400., 1400., 2500.], (7, 1))
        self.bw = np.full_like(self.hz, 150.)
        self.hz[:, 1] += np.arange(7)*25

    def test_exact_threshold(self):
        self.hz[2:, 2] += 350
        for result in compare(self.hz, self.bw).values():
            self.assertFalse(result.resets.any())
            np.testing.assert_array_equal(result.final, smooth(self.hz, self.bw, DT))
        self.hz[2:, 2] += .01
        results = compare(self.hz, self.bw)
        for p, mask in zip(POLICIES, ([1, 1, 1], [0, 0, 1], [1, 0, 1]), strict=True):
            np.testing.assert_array_equal(results[p].resets[1], mask)

    def test_f3_cannot_interrupt_f2_in_control(self):
        full = smooth(self.hz, self.bw, DT)
        self.hz[3:, 2] += 500
        results = compare(self.hz, self.bw)
        self.assertFalse(np.array_equal(results["shared"].final[:, 1], full[:, 1]))
        for p in ("independent", "spare_f2"):
            np.testing.assert_array_equal(results[p].final[:, 1], full[:, 1])
            np.testing.assert_array_equal(results[p].final[:, 2], self.hz[:, 2])

    def test_simultaneous_jump_still_resets_control(self):
        self.hz[3:, [0, 2]] += 400
        results = compare(self.hz, self.bw)
        np.testing.assert_array_equal(results["spare_f2"].resets[2], [1, 1, 1])
        np.testing.assert_array_equal(results["independent"].resets[2], [1, 0, 1])
        np.testing.assert_array_equal(results["spare_f2"].final, results["shared"].final)

    def test_per_channel_reference_and_immutable_input(self):
        self.hz[1:3, 0] += 370
        self.hz[3:5, 1] += 450
        self.hz[4:, 2] += 470
        self.bw[4] *= 2
        self.hz.setflags(write=False)
        self.bw.setflags(write=False)
        results = compare(self.hz, self.bw)
        expected = smooth(self.hz, self.bw, DT)
        np.testing.assert_array_equal(results["shared"].final, expected)
        for k in range(3):
            # Constant companions force frozen smooth() to cut solely on channel k.
            single = np.tile([400., 1400., 2500.], (7, 1))
            single[:, k] = self.hz[:, k]
            np.testing.assert_array_equal(results["independent"].final[:, k],
                                          smooth(single, self.bw, DT)[:, k])

    def test_missing_and_invalid_triples_split_every_channel(self):
        self.hz[1, 2] = np.nan
        self.bw[3, 0] = 0
        self.hz[5, 1] = 420
        for result in compare(self.hz, self.bw).values():
            self.assertTrue(np.isnan(result.final[1::2]).all())
            np.testing.assert_array_equal(result.final[::2], self.hz[::2])
            self.assertFalse(result.resets.any())
            self.assertFalse(result.fallback.any())
        with self.assertRaises(ValueError):
            compare(self.hz, self.bw[:2])

    def test_whole_triple_guard(self):
        raw = self.hz.copy()
        raw[0] = [200, 379, 2500]
        raw[1] = [100, 280, 3750]
        raw[2, 2] = 3751
        raw[3, 0] = 99
        raw[4, 1] = np.nan
        result = recombine(self.hz, np.ones(7, bool), raw, np.zeros((6, 3), bool))
        np.testing.assert_array_equal(result.fallback, [1, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(result.final[result.fallback], self.hz[result.fallback])
        np.testing.assert_array_equal(result.final[1], raw[1])

    def test_pair_against_own_parent_and_no_cross_region_jump(self):
        condition = next(bench.prior.conditions())
        regions = dict(transition=np.arange(7) < 3, steady=np.arange(7) >= 3)
        base, changed = self.hz.copy(), self.hz.copy()
        base[0, 1] += 101
        changed[0, 1] += 100
        base[3:, 2] += 400
        changed[3:, 2] += 400
        def path(y):
            return Trajectory(y, np.zeros(7, bool), abs(np.diff(y, axis=0)) > 350)
        paths = {"D": dict(shared=path(base), independent=path(changed)),
                 "4.5": dict(shared=path(changed), independent=path(base))}
        g, c, w = defaultdict(bench.prior.Totals), defaultdict(Counter), Counter()
        bench.collect(g, c, w, condition, "10", regions, self.hz, paths)
        for name, diff in (("D", 1), ("4.5", -1)):
            key = name, "independent", "all", "all", "voiced"
            self.assertEqual((g[key].frames, g[key].adjacent, g[key].jumps), (7, 5, 0))
            self.assertEqual(c[key+("F3",)]["resets"], 0)
            self.assertEqual(w[name, "independent", condition], diff)

    def test_frozen_panel_and_exclusive_output(self):
        bench.verify()
        times, series, paths = bench.infer(next(bench.prior.stimuli())[2])
        self.assertEqual(len(times), 30)
        for name in bench.PATHS:
            np.testing.assert_array_equal(paths[name]["shared"].final, series[name])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(Path(tmp))
