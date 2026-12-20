"""Synthetic checks for the 4.4.2 post-selection diagnostic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_vowel_disjoint import details, run
from signal_lab.uno_b_trace import Trace
from signal_lab.vowel_disjoint import compare_support, overlap_ms


def example(scores, active=None, periodic=None, half=None):
    n = len(scores)
    ones = np.ones(n)
    yes = np.ones(n, dtype=bool)
    search = Trace(35+10*np.arange(n), yes if half is None else np.array(half, bool),
                   yes if active is None else np.array(active, bool),
                   yes if periodic is None else np.array(periodic, bool),
                   ones, ones, ones, np.ones((n, 5)))
    grid = {int(c): {"factors": {"E": (s, 1., 1., s)}}
            for c, s, ok in zip(search.centers, scores, search.eligible) if ok}
    return search, grid


class DisjointTests(unittest.TestCase):
    def test_touching_edges_and_separate_rivals(self):
        self.assertEqual(overlap_ms(35, (70, 80)), 0)
        self.assertEqual(overlap_ms(115, (70, 80)), 0)
        self.assertEqual(overlap_ms(105, (70, 80)), 10)
        search, grid = example([10, 8, 7, 6, 1, 5])
        center, overlap = compare_support(search, grid, 35, (70, 80))
        self.assertEqual((center["shift_ms"], center["rank"]), (-40, 6))
        self.assertAlmostEqual(center["total_db"], 10.)
        self.assertEqual((overlap["shift_ms"], overlap["rank"]), (-10, 2))
        self.assertEqual(overlap["decreases"], 0)

    def test_exclusions_are_not_ranking_failures(self):
        for masks, reason in ((dict(half=[1, 0, 0, 0, 0]), "midpoint"),
                              (dict(active=[1, 1, 1, 1, 0]), "energy"),
                              (dict(periodic=[1, 1, 1, 1, 0]), "periodicity"),
                              (dict(periodic=[1, 1, 1, 1, 0], active=[1, 1, 1, 1, 0]), "both")):
            search, grid = example([5, 4, 3, 2, 1], **masks)
            center, overlap = compare_support(search, grid, 35, (75, 85))
            self.assertEqual(center["reason"], reason)
            self.assertNotIn("total_db", center)
            if reason != "midpoint":
                self.assertEqual(overlap["reason"], "ranking")
        center, overlap = compare_support(search, grid, 35, (71, 74))
        self.assertEqual(center["reason"], "grid")
        self.assertEqual(overlap["reason"], "ranking")

    def test_dip_and_hole(self):
        for missing in (False, True):
            search, grid = example([10, 1, 2, 4, 12], active=[1, not missing, 1, 1, 1])
            center, _ = compare_support(search, grid, 75, (35, 40))
            self.assertEqual(center["contiguous"], not missing)
            self.assertEqual(center["decreases"], None if missing else 1)
            self.assertEqual(center["dip_db"], None if missing else 10.)

    def test_separate_gate_passes_do_not_create_a_candidate(self):
        search, grid = example([8, 5, 4, 3, 2, 1], active=[1, 1, 1, 1, 0, 1],
                               periodic=[1, 1, 1, 1, 1, 0])
        center, _ = compare_support(search, grid, 35, (75, 90))
        self.assertEqual(center["reason"], "separate_gate_passes")
        self.assertEqual(center["eligible"], 0)

    def test_ties_mismatched_grid_and_non_disjoint(self):
        search, grid = example([10, 2, 3, 4, 10])
        center, _ = compare_support(search, grid, 35, (75, 80))
        self.assertEqual((center["total_db"], center["rank"]), (0., 2))
        for winner, ref in ((75, (35, 40)), (35, (35, 40)), (35, (40, 40))):
            with self.assertRaises(ValueError):
                list(compare_support(search, grid, winner, ref))
        grid.pop(45)
        with self.assertRaises(ValueError):
            list(compare_support(search, grid, 35, (75, 80)))

    def test_tone_and_output_guard(self):
        t = np.arange(4000)/8000
        x = np.sin(2*np.pi*200*t)
        case = ("five", 1, "test", x, (110, 130), (110, 135), (105, 130), {})
        (center, overlap), path = details(case)
        self.assertEqual(center["reason"], "ranking")
        self.assertEqual(center["direction"], "early")
        self.assertIsNone(center["n_ms"])
        self.assertLess(overlap["rank"], center["rank"])
        self.assertEqual(path[0]["relative_ms"], 0)
        self.assertEqual(path[0]["total_db"], 0.)
        rival = next(r for r in path if r["relative_ms"] == -center["shift_ms"])
        self.assertTrue(rival["inside"])
        self.assertAlmostEqual(rival["total_db"], -center["total_db"])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
