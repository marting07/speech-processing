"""Synthetic controls for 4.4.1; no development data required."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_vowel_e import audit, coverage, run, target
from signal_lab.adaptive_vowels import METHODS, locate
from signal_lab.uno_adaptive import Candidate
from signal_lab.vowel_e_trace import contrast, quality_terms, trace


class TraceTests(unittest.TestCase):
    def test_quality_uses_joint_terms(self):
        terms = quality_terms({35: dict(p=1., change=.4), 45: dict(p=.5, change=.2)})
        self.assertAlmostEqual(terms["deficit"], .25)
        self.assertAlmostEqual(terms["change"], .25)
        self.assertAlmostEqual(terms["q"], .5)
        self.assertAlmostEqual(terms["alpha"], .625)

    def test_score_parity_and_invalid_decision(self):
        t = np.arange(3200)/8000
        x = (1+10*t)*np.sin(2*np.pi*200*t)
        original = x.copy()
        e = locate(x)["E"]
        grid, terms = trace(x, e)
        self.assertGreater(len(grid), 2)
        self.assertAlmostEqual(terms["alpha"], 1-.75*terms["q"])
        for c, row in grid.items():
            level, p, priority, score = row["factors"]["E"]
            self.assertAlmostEqual(level*p*priority, score)
            self.assertLessEqual(score, e.score)
            self.assertEqual(score == e.score, c == e.center)
        np.testing.assert_array_equal(original, x)
        with self.assertRaises(ValueError):
            trace(x, replace(e, score=0))
        self.assertEqual(trace(np.zeros(8000), None), ({}, {}))

    def test_pair_half_open_ties_and_fixed_direction(self):
        def entry(a, b):
            factors = {m: (v, 1., 1., v) for m, v in
                       (("B", a), ("B2", b), ("B3", b), ("E", b))}
            return dict(factors=factors, p=1., change=0.)
        grid = {55: entry(1, 10), 45: entry(10, 1), 35: entry(2, 10)}
        row = contrast(grid, (45, 55))
        self.assertEqual((row["outside_ms"], row["inside_rank"]), (35, 3))
        self.assertEqual((row["E_total_db"], row["E_priority_db"]), (10., 0.))
        self.assertLess(row["B_total_db"], 0.)
        row = contrast(grid, (35, 55))
        self.assertEqual((row["inside_ms"], row["outside_ms"]), (35, 55))
        self.assertEqual((row["boundary_ms"], row["E_total_db"]), (0, 0.))
        for bounds in ((0, 100), (0, 30)):
            with self.assertRaises(ValueError):
                contrast(grid, bounds)

    def test_objectives_ignore_e_and_missing_references(self):
        inside, outside = Candidate(0, 70, 1.), Candidate(10, 80, 1.)
        ref = (35, 45)
        for e in (inside, outside):
            d = dict(B=outside, B2=inside, B3=inside, E=e)
            self.assertTrue(target("uno", d, ref))
            self.assertFalse(target("uno", d, None))
            self.assertFalse(target("vida", d, ref))
            d.update(B=inside, B2=outside, B3=outside)
            self.assertTrue(target("vida", d, ref))
            self.assertTrue(target("tres", d, ref))
            self.assertFalse(target("uno", d, ref))

    def test_overlap_does_not_replace_center_metric(self):
        window = Candidate(0, 70, 1.)
        self.assertIsNone(coverage(window, None))
        self.assertEqual(coverage(None, (30, 35)), "missing")
        self.assertEqual(coverage(window, (35, 40)), "hit")
        self.assertEqual(coverage(window, (30, 35)), "full")
        self.assertEqual(coverage(window, (38, 73)), "partial")
        self.assertEqual(coverage(window, (70, 90)), "disjoint")

    def test_reject_changed_centers_and_existing_folder(self):
        case = ("uno", 1, "uno", np.zeros(8000), None, None, None, {})
        changed = dict.fromkeys(METHODS, "")
        changed.update(panel="uno", index="1", E="35")
        with self.assertRaisesRegex(ValueError, "centers"):
            audit([case], [changed])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
