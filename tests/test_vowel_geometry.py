"""Synthetic trajectory and annotation controls for 4.4.3."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_vowel_geometry import evaluate, label, run, sensitivity, summarize
from signal_lab.adaptive_vowels import METHODS
from signal_lab.uno_adaptive import Candidate
from signal_lab.vowel_geometry import geometry


def curve(*values):
    return geometry({35+10*i: v for i, v in enumerate(values)})


class GeometryTests(unittest.TestCase):
    def test_simple_rise_and_fall(self):
        stats, points = curve(1, 10, 100, 1)
        self.assertEqual((stats["shape"], stats["peaks"], stats["edge_peaks"]), ("rise", 1, 0))
        self.assertEqual((stats["entry_db"], stats["exit_db"]), (10, -20))
        self.assertEqual([p["relative_db"] for p in points], [-20, -10, 0, -20])
        self.assertIsNone(stats["previous_ms"])
        self.assertIsNone(stats["depth_db"])

    def test_valleys_use_lower_peak_and_nearest_prior(self):
        stats, path = curve(90, 1, 10, 1, 100, 1, 10)
        self.assertEqual((stats["shape"], stats["previous_ms"]), ("valley", 55))
        self.assertFalse(stats["previous_edge"])
        self.assertEqual((stats["margin_db"], stats["depth_db"]), (10, 10))
        self.assertEqual((stats["separation_ms"], stats["valleys"]), (20, 3))
        self.assertEqual([p["preceding_valley_db"] for p in path if p["peak"]],
                         [None, 10, 10, 10])

    def test_tied_peaks_and_plateaus(self):
        stats, path = curve(1, 5, 5, 1, 5, 5)
        self.assertEqual(stats["winner_ms"], 45)
        self.assertEqual(stats["exit_db"], 0)
        self.assertEqual([p["center_ms"] for p in path if p["peak"]], [45, 75])
        self.assertEqual(stats["edge_peaks"], 1)
        stats, _ = curve(2, 2, 2)
        self.assertEqual((stats["shape"], stats["peaks"], stats["winner_edge"]),
                         ("start", 1, True))

    def test_gaps_are_not_valleys(self):
        stats, path = geometry({75: 10, 35: 9, 45: 1, 105: 2})
        self.assertEqual((stats["runs"], stats["peaks"], stats["valleys"]), (3, 3, 0))
        self.assertEqual(stats["shape"], "start")
        for field in ("entry_db", "exit_db", "previous_ms", "depth_db"):
            self.assertIsNone(stats[field])
        self.assertIsNone(path[2]["slope_db"])

    def test_invalid_scores_and_missing_window(self):
        self.assertEqual(geometry({}), ({}, []))
        for grid in ({35: 0}, {35: -1}, {35: np.nan}, {35: np.inf}, {36: 1}):
            with self.assertRaises(ValueError):
                geometry(grid)
        case = ("uno", 1, "test", np.zeros(8000), (20, 40), None, (20, 40), {})
        frozen = dict(panel="uno", index="1", **dict.fromkeys(METHODS, ""))
        rows, path = evaluate([case], [frozen])
        self.assertEqual(path, [])
        self.assertEqual([r["result"] for r in rows], ["missing", "no_ref", "missing"])
        with self.assertRaises(ValueError):
            evaluate([case], [{**frozen, "E": "35"}])

    def test_annotation_only_changes_outcome(self):
        stats, _ = curve(10, 1, 100)
        original = stats.copy()
        e = Candidate(20, 90, 100)
        bounds = [(35, 55), (55, 75), (35, 75), (0, 10), None]
        rows = [dict(panel="uno", sheet="consensus", **stats, **label(e, stats, b))
                for b in bounds]
        self.assertEqual(stats, original)
        results = {r["group"]: r for r in summarize(rows) if r["panel"] == "uno"
                   and r["sheet"] == "consensus"}
        for group in ("hit", "miss"):
            r = results[group]
            self.assertEqual((r["n"], r["valley"], r["prior_hit"]), (2, 2, 1))
            self.assertEqual((r["no_ref"], r["entry_db_n"], r["exit_db_n"]), (1, 2, 0))
        self.assertEqual(results["disjoint"]["n"], 1)
        check = next(sensitivity(rows))
        self.assertEqual((check["all_gains"], check["all_losses"]), (1, 1))
        self.assertEqual(check["prior_internal_n"], 0)
        self.assertEqual(check["entry_db_within_hit_range"], 2)
        self.assertIsNone(check["exit_db_within_hit_range"])

    def test_private_outputs_are_never_replaced(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
