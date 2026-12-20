"""Synthetic controls for 4.3.5, without accessing private audio or labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.audit_uno_b_errors import run, summarize
from signal_lab.uno_adaptive import Candidate, localize
from signal_lab.uno_b_trace import Trace, gate, inspect, margin, reconstruct


def two_windows():
    return Trace(np.array([35, 45]), np.ones(2, bool), np.ones(2, bool),
                 np.ones(2, bool), np.array([1., 2.]), np.array([.8, 1.6]),
                 np.exp2(np.array([0., -.1])), np.full((2, 5), .8))


class UnoTraceTests(unittest.TestCase):
    def test_parity_and_frozen_score(self):
        t = np.arange(8000)/8000
        x = np.sin(2*np.pi*200*t)*(1+t)
        for audio in (x, x*(t > .5), np.zeros_like(t)):
            before = audio.copy()
            c = localize(audio)["early"]
            trace = reconstruct(audio, c)
            self.assertEqual(trace.best(True) is None, c is None)
            np.testing.assert_array_equal(before, audio)
        c = localize(x)["early"]
        for bad in (None, Candidate(c.start, c.end, c.score*1.01)):
            with self.assertRaises(ValueError):
                reconstruct(x, bad)

    def test_separate_constraints(self):
        t = two_windows()
        both = np.ones(2, bool)
        self.assertEqual(gate(t, ~both), "grid")
        t.first_half[:] = False
        self.assertEqual(gate(t, both), "midpoint")
        t.first_half[:] = True
        t.active[:] = False
        self.assertEqual(gate(t, both), "energy")
        t.periodic[:] = False
        self.assertEqual(gate(t, both), "both")
        t.active[0] = t.periodic[1] = True
        self.assertEqual(gate(t, both), "disjoint")
        self.assertEqual(gate(t, np.array([True, False])), "periodicity")

    def test_energy_margin_and_half_open_end(self):
        t = two_windows()
        r = inspect(t, {"u": (30, 45), "n": (45, 60)}, [(25, 45), (30, 47)])
        self.assertEqual((r["direction"], r["reason"]), ("late", "ranking"))
        self.assertEqual((r["rival_rank"], r["in_n"], r["outside_both"]), (2, True, False))
        self.assertAlmostEqual(r["periodicity_db"], 0)
        self.assertAlmostEqual(r["energy_db"], 10*np.log10(2))
        self.assertAlmostEqual(r["priority_db"], -np.log10(2))
        self.assertAlmostEqual(r["total_db"], 9*np.log10(2))
        counts = summarize([r])["ranking"]["pair_flips_if_equal"]
        self.assertEqual(counts, {"energy_db": 1, "periodicity_db": 0, "priority_db": 0})

    def test_weighted_periodicity_not_unweighted(self):
        x = np.sin(2*np.pi*np.arange(8000)/40)
        x[:200] *= .5
        t = reconstruct(x, localize(x)["early"])
        idx = np.flatnonzero(t.eligible)
        i, j = idx[0], idx[-1]
        energies = np.lib.stride_tricks.sliding_window_view(x, 240)[::80].var(axis=1)
        def weighted(k):
            return np.average(t.frame_periodicity[k], weights=energies[k:k+5])
        self.assertAlmostEqual(margin(t, i, j)["periodicity_db"],
                               10*np.log10(weighted(i)/weighted(j)))

    def test_no_rival_and_no_inferred_region(self):
        t = two_windows()
        t.periodic[0] = False
        t.frame_periodicity[0, 0] = .1
        r = inspect(t, {"u": (31, 41)}, [(31, 41)]*2)
        self.assertEqual((r["fewest_weak_frames"], r["weak_first"]), (1, True))
        self.assertNotIn("total_db", r)
        self.assertNotIn("in_n", r)
        self.assertEqual(summarize([r])["misses"]["nasal_refs"], 0)

    def test_overlap_does_not_imply_nasal_center(self):
        t = two_windows()
        refs = {"u": (40, 50), "n": (60, 90)}
        row = inspect(t, refs, [(40, 50)]*2)
        self.assertFalse(row["in_n"])
        self.assertEqual(row["overlap_n_ms"], 20)
        self.assertEqual(summarize([row])["short_hits"]["touches_n"], 1)

    def test_fail_before_scoring_replaced_closure(self):
        with TemporaryDirectory() as tmp, patch("scripts.audit_uno_b_errors.inputs") as inputs:
            root = Path(tmp)
            (root/"lock.json").write_text("{}")
            with self.assertRaises(ValueError):
                run(root, root, root/"output")
            inputs.assert_not_called()
            self.assertFalse((root/"output").exists())
