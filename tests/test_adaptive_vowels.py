"""Audio-only stage 4.4 controls; no reader sheets or private corpus required."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_adaptive_vowels import checked, objectives, run, summarize
from signal_lab.adaptive_vowels import (BASES, METHODS, choose, compression,
                                         consensus, locate, temporal)
from signal_lab.uno_adaptive import Candidate
from signal_lab.vowel_regression import candidates


class AdaptiveVowelTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(4000)/8000
        self.x = np.sin(2*np.pi*200*t)*(1+20*t)

    def test_bounds_abstention_and_input(self):
        for x in (self.x[:559], np.zeros(8000), np.array([])):
            self.assertEqual(locate(x), dict.fromkeys(METHODS))
        for x in (self.x[:, None], [np.nan]):
            with self.assertRaises(ValueError):
                locate(x)
        self.assertTrue(all(c.center == 35 for c in locate(self.x[:560]).values()))
        original = self.x.copy()
        grid, frozen = candidates(self.x)
        out = locate(self.x)
        np.testing.assert_array_equal(original, self.x)
        for m in BASES:
            self.assertEqual(out[m], frozen[m])
        for c in out.values():
            self.assertIn(c.center, grid)
            self.assertEqual(c.end-c.start, 70)
        self.assertIn(out["C"].center, {out[m].center for m in BASES})
        with self.assertRaises(ValueError):
            checked(self.x, dict.fromkeys(BASES))

    def test_temporal_exponent_and_first_max(self):
        def entry(level, priority):
            return {"factors": {"B": (level, 1., priority, level*priority),
                                "B2": (1., 1., priority, priority)}}
        grid = {135: entry(2., .5), 35: entry(1., 1.)}
        self.assertAlmostEqual(temporal(grid)[135], math.sqrt(.5))
        grid[35] = entry(2., 1.)
        self.assertAlmostEqual(temporal(grid)[135], .5)
        self.assertEqual(choose({135: 1., 35: 1.}).center, 35)

    def test_compression_matches_scalar_energy_and_periodicity(self):
        grid, _ = candidates(self.x)
        quality = sum(r["p"]*(1-r["change"]) for r in grid.values())/len(grid)
        power = 1-.75*quality
        for center, score in compression(grid, self.x).items():
            values = []
            for start in range((center-35)*8, (center-35)*8+400, 80):
                frame = self.x[start:start+240].copy()
                frame -= frame.mean()
                energy = float(frame @ frame)/240
                p = max(float(frame[:-k] @ frame[k:]) /
                        math.sqrt(float(frame[:-k] @ frame[:-k])*float(frame[k:] @ frame[k:]))
                        for k in range(16, 101))
                values.append(energy**power*p)
            expected = sum(values)/5 * 2**(-(center-min(grid))/100)
            self.assertAlmostEqual(score, expected, places=10)

    def test_margins_not_majority_or_raw_score(self):
        grid = {35: {"factors": {"B": (10.,), "B2": (900.,), "B3": (90.,)}},
                45: {"factors": {"B": (1.,), "B2": (1000.,), "B3": (100.,)}}}
        winners = {"B": Candidate(0, 70, 10.), "B2": Candidate(10, 80, 1000.),
                   "B3": Candidate(10, 80, 100.)}
        scores = consensus(grid, winners)
        self.assertAlmostEqual(scores[35], 20*math.log10(.9)/3)
        self.assertAlmostEqual(scores[45], -10/3)
        self.assertEqual(choose(scores).center, 35)

    def test_paired_omissions_and_no_annotation(self):
        before = Candidate(0, 70, 1.)
        after = Candidate(10, 80, 1.)
        both = dict.fromkeys(METHODS, before)
        both["E"] = after
        cases = [("u", both, (35, 45), None, None),
                 ("u", both, (45, 55), None, None),
                 ("u", dict.fromkeys(METHODS), (30, 50), None, None),
                 ("u", both, None, None, None)]
        r = next(r for r in summarize("uno", cases) if r["method"] == "E")
        self.assertEqual((r["refs"], r["hits"], r["paired"], r["missing"]), (3, 1, 2, 1))
        self.assertEqual((r["gained"], r["lost"], r["late"]), (1, 1, 1))

    def test_no_replacement_or_changed_target_groups(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
        with self.assertRaises(ValueError):
            objectives({"uno": [], "five": []})
