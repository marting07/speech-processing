"""Synthetic diagnostics for stage 4.7.1."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_origins import record, run, tables, verify
from signal_lab.controlled_speech import FS, stimuli
from signal_lab.formant_origins import Evidence, diagnose, evidence, replay

TRUTH = np.array([300., 1000., 2600.])
MISS = np.array([300., 1500., 2900.])
GAP = np.full(3, np.nan)


def make_frame(triples):
    hz = np.asarray(triples)
    values = np.unique(hz)
    return Evidence(True, values, values, values, hz)


def pole(freq, bw):
    return np.exp(np.pi*(-bw+2j*freq)/FS)


class TestOrigins(unittest.TestCase):
    def test_partial_and_filtered_candidates(self):
        def classify(z, spectrum):
            frame = evidence([np.array([z, z.conjugate()])], spectrum, None)
            return diagnose(frame, TRUTH, GAP, GAP, GAP)["F2"].reason
        full = np.ones(121)
        self.assertEqual(classify(pole(1000, -10), full), "no_pole")
        self.assertEqual(classify(pole(1200, 100), full), "no_pole")
        self.assertEqual(classify(pole(1000, 700), full), "range_bw")
        self.assertEqual(classify(pole(1000, 100), np.eye(1, 121)[0]), "support")
        self.assertEqual(classify(pole(1000, 100), full), "no_triple")

    def test_gate_distinct_from_absent_pole(self):
        fit, frames = replay(np.zeros(800))
        self.assertFalse(frames[0].periodic)
        result = diagnose(frames[0], TRUTH, fit.local[0], fit.measured[0], fit.smoothed[0])
        self.assertEqual(result["F3"].reason, "nonperiodic")
        self.assertFalse(result["joint"].final)

    def test_blocked_position_and_smoothed_rescue(self):
        other = np.array([1000., 1300., 2700.])
        frame = make_frame([other])
        self.assertEqual(diagnose(frame, TRUTH, other, other, other)["F2"].reason, "blocked")
        rescued = diagnose(frame, TRUTH, other, other, TRUTH)["F2"]
        self.assertFalse(rescued.feasible)
        self.assertEqual(rescued.reason, "hit")
        self.assertEqual(record(rescued, rescued)["smooth_gains"], 1)

    def test_joint_requires_same_triple(self):
        frame = make_frame([[300, 1090, 2000], [300, 700, 1160]])
        target = np.array([300, 1000, 1250])
        a, b = frame.triples
        result = diagnose(frame, target, a, b, b)
        self.assertTrue(result["F2"].feasible and result["F3"].feasible)
        self.assertFalse(result["joint"].feasible)
        with self.assertRaises(ValueError):
            diagnose(frame, target, a, target, b)

    def test_attribution_and_inclusive_threshold(self):
        edge = TRUTH+100
        frame = make_frame([edge, MISS])
        for local, dp, final, reason in (
                (MISS, MISS, MISS, "local_and_dp"),
                (edge, MISS, MISS, "dp_loss"),
                (MISS, edge, MISS, "smooth_loss"),
                (edge, edge, edge, "hit")):
            out = diagnose(frame, TRUTH, local, dp, final)
            for role in ("F2", "F3"):
                self.assertEqual(out[role].reason, reason)

    def test_paired_conservation_and_omissions(self):
        frame = make_frame([TRUTH, MISS])
        good = diagnose(frame, TRUTH, MISS, TRUTH, TRUTH)["F3"]
        bad = diagnose(frame, TRUTH, TRUTH, MISS, MISS)["F3"]
        gap = diagnose(evidence([np.array([0j])], np.ones(121), None),
                       TRUTH, GAP, GAP, GAP)["F3"]
        counts = Counter()
        for _ in range(72):
            for x, clean in ((good, good), (bad, bad), (gap, good), (good, bad)):
                counts.update(record(x, clean))
        groups = {("10", "u", "transition", "F3"): counts}
        rows = tables(groups)
        self.assertEqual(rows["stages"][0]["detected"], 216)
        self.assertEqual(rows["stages"][0]["mae_hz"], 100.)
        self.assertEqual(rows["failures"][0]["failed"], 144)
        for name in ("new", "recovered", "persistent", "no_pole"):
            self.assertEqual(rows["paired"][0][name], 72)
        counts["dp_loss"] += 1
        with self.assertRaises(ArithmeticError):
            tables(groups)

    def test_frozen_replay_and_no_overwrite(self):
        verify()
        _, _, audio = next(stimuli())
        saved = audio.copy()
        fit, frames = replay(audio)
        np.testing.assert_array_equal(audio, saved)
        self.assertEqual(len(frames), 30)
        for frame, measured in zip(frames, fit.measured, strict=True):
            if len(frame.triples):
                self.assertTrue((frame.triples == measured).all(axis=1).any())
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
