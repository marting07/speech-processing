"""4.3.9 synthetic checks, independent of private clips and annotations."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.audit_vowel_regressions import run
from signal_lab.uno_adaptive import Candidate
from signal_lab.vowel_regression import candidates, diagnose, margin, transition


class RegressionTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(8000)/8000
        self.audio = np.sin(2*np.pi*200*t)*(1+5*t)

    def test_transition_uses_complete_frames(self):
        short = transition(self.audio, (100, 129))
        self.assertIsNone(short["onset_change"])
        one = transition(self.audio, (100, 130))
        self.assertIsNotNone(one["inner_p"])
        self.assertIsNone(one["inner_change"])
        two = transition(self.audio, (100, 140))
        self.assertIsNotNone(two["inner_change"])
        self.assertIsNone(transition(self.audio, (10, 70))["pre_p"])
        with self.assertRaises(ValueError):
            transition(self.audio, (900, 1001))

    def test_transition_does_not_read_across_edges(self):
        x = self.audio.copy()
        x[:70*8] = 0
        x[150*8:] = 0
        self.assertEqual(transition(self.audio, (100, 150)), transition(x, (100, 150)))
        x[70*8:100*8] = np.sin(2*np.pi*1800*np.arange(240)/8000)
        r = transition(x, (100, 150))
        self.assertGreater(r["onset_change"], .9)
        self.assertLess(r["inner_change"], .01)

    def test_reconstruction_and_factorization(self):
        x = self.audio.copy()
        grid, decisions = candidates(x)
        np.testing.assert_array_equal(self.audio, x)
        b = decisions["B"]
        for method in ("B2", "B3"):
            c = decisions[method]
            self.assertLess(c.center, b.center)
            ratio = margin(grid, method, c.center, b.center)
            self.assertAlmostEqual(ratio["priority_db"],
                                   (b.center-c.center)/100*10*math.log10(2))
            self.assertGreater(ratio["total_db"], 0)
            self.assertLess(margin(grid, "B", c.center, b.center)["total_db"], 0)
        self.assertFalse(candidates(np.zeros(8000))[0])

    def test_fixed_pair_and_interior_need_not_be_same(self):
        def entry(b, compressed, priority):
            return dict(p=.8, change=.2, factors={
                "B": (b, 1., priority, b*priority),
                "B2": (compressed, 1., priority, compressed*priority)})
        grid = {35: entry(1., 1., 1.), 55: entry(1.25, 1.13, .88),
                75: entry(1.5, 1.2, .8)}
        old, new = Candidate(40, 110, 1.2), Candidate(0, 70, 1.)
        r = diagnose(grid, old, new, "B2", (55, 80), [(55, 80), (35, 80)])
        self.assertEqual(r["category"], "lost")
        self.assertFalse(r["outside_both"])
        self.assertFalse(r["inside_is_b"])
        self.assertTrue(r["priority_tips_interior"])
        self.assertTrue(r["energy_tips_pair"])
        self.assertLess(r["interior_total_db"], r["after_total_db"])
        self.assertEqual((r["pre_ms"], r["overlap_ms"]), (55, 15))
        self.assertEqual(r["eligible_inside"], 2)

    def test_reject_tampered_prediction_before_scoring(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"freeze.json").write_text('{"panel":"frozen"}')
            with patch("scripts.audit_vowel_regressions.read_panel", return_value={"x": {}}), \
                    patch("scripts.audit_vowel_regressions.digest") as digest, \
                    patch("scripts.audit_vowel_regressions.panel",
                          return_value=([("x", "vida", self.audio)], "frozen")), \
                    patch("scripts.audit_vowel_regressions.readings") as read:
                from scripts.audit_vowel_regressions import LOCK
                digest.return_value = LOCK
                with self.assertRaisesRegex(ValueError, "Changed frozen decision"):
                    run(root, root, root/"new")
                read.assert_not_called()
            self.assertFalse((root/"new").exists())
