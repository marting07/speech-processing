"""Synthetic temporal controls; no corpus, private annotations, or LPC fits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.audit_uno_timing import diagnose, inputs, run, summary
from scripts.vowel_agreement import Reading
from signal_lab.uno_timing import alignment, onset, replay, transitions
from signal_lab.vowel_space import nucleus


class UnoTimingTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8000)/8000
        self.tone = np.sin(2*np.pi*200*self.t)
        self.active = (self.t >= .35) & (self.t < .65)

    def test_replay_and_no_mutation(self):
        for x in (self.tone, self.tone*self.active, np.zeros(8000),
                  self.tone*(self.t < .05), self.tone*np.linspace(.01, 1, 8000)):
            original = x.copy()
            search = replay(x)
            bounds = nucleus(x, "first")
            self.assertEqual(search.selected, sum(bounds)/16 if bounds else None)
            np.testing.assert_array_equal(original, x)
        with patch("signal_lab.uno_timing.nucleus", return_value=None):
            with self.assertRaises(RuntimeError):
                replay(self.tone)

    def test_energy_ranking_and_exact_factorization(self):
        x = self.tone * self.active * np.where(self.t < .43, .5, 1.)
        s = replay(x)
        r = alignment(s, 375, 425)
        self.assertEqual(r["loss_reason"], "ranking")
        self.assertGreater(r["energy_advantage_db"], 0)
        self.assertAlmostEqual(r["energy_advantage_db"] + r["periodicity_advantage_db"],
                               -10*np.log10(r["relative_score"]))
        self.assertEqual(alignment(s, s.selected-50, s.selected)["loss_reason"], "ranking")
        self.assertEqual(alignment(s, s.selected, s.selected+50)["loss_reason"], "inside")
        self.assertEqual(alignment(s, 800, 860)["loss_reason"], "no_candidate")

    def test_absence_is_not_an_automatic_miss(self):
        r = diagnose(np.zeros(8000), None, None)
        self.assertEqual(r["max_voiced_run"], 0)
        stats = summary([r])
        self.assertEqual(stats["consensus"], {})
        self.assertEqual(stats["windows"], 0)
        self.assertEqual(stats["no_window"], {"short_run": 1})
        self.assertEqual(stats["onsets"], 0)

    def test_early_activity_and_quiet_lead(self):
        self.assertTrue(onset(self.tone)["edge_active"])
        quiet = onset(self.tone*self.active)
        self.assertFalse(quiet["edge_active"])
        self.assertTrue(quiet["quiet_lead"])
        self.assertLessEqual(quiet["rise_ms"], 5)
        ramp = np.clip((self.t-.35)/.08, 0, 1)
        self.assertGreater(onset(self.tone*ramp)["rise_ms"], 5)
        impulse = np.zeros(8000)
        impulse[500] = 1
        self.assertIsNone(onset(impulse)["onset_ms"])

    def test_spectral_dip_not_a_gap_or_constant_tone(self):
        high = .5*np.sin(2*np.pi*1200*self.t)
        flanks = abs(self.t-.5) > .025
        x = (self.tone + high)*self.active
        self.assertIsNone(transitions(x).valley)
        self.assertIsNone(transitions(x*flanks).valley)
        dip = transitions((self.tone + high*flanks)*self.active)
        self.assertLessEqual(abs(dip.valley-500), 10)
        self.assertGreaterEqual(dip.depth, 6)

    def test_readers_cannot_change_window(self):
        x = self.tone*self.active
        a = Reading(350, 410, (None, None, None))
        b = Reading(390, 450, (None, None, None))
        rows = [diagnose(x, *pair) for pair in [(a, b), (a, a), (None, a), (None, None)]]
        self.assertEqual([r["status"] for r in rows], ["discordant", "agreed", "single", "neither"])
        self.assertEqual(len({r["center_ms"] for r in rows}), 1)
        self.assertEqual(sum(summary(rows)["consensus"].values()), 1)

    def test_fail_closed_and_do_not_replace_output(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"lock.json").write_text("{}")
            with patch("scripts.audit_uno_timing.cohort", return_value=[]), \
                    patch("scripts.audit_uno_timing.review", return_value=({}, {}, {"x": 1})):
                with self.assertRaises(ValueError):
                    inputs(folder)
            with patch("scripts.audit_uno_timing.inputs", return_value=([], {}, {})):
                with self.assertRaises(FileExistsError):
                    run(folder, folder, False)
