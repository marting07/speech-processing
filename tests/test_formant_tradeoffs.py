"""Controls for stage 4.8.1, independent of the full synthetic panel."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.audit_formant_tradeoffs import (collect, prior, run, summarize_errors,
                                              summarize_events, verify)
from signal_lab.formant_tradeoffs import Trace, diagnose, error_counts, reconstruct

REF = np.array([400., 1000., 2400.])


def trace(error, dp=None, pick=(0, 1, 2)):
    indices = np.array([pick])
    return Trace(indices, indices, np.full((1, 3), 12),
                 np.array([REF+(error if dp is None else dp)]), np.array([REF+error]))


class TestTradeoffs(unittest.TestCase):
    def test_joint_change_with_same_observation(self):
        a = trace([0, 101, 120], [0, 100, 100])
        b = trace([0, -100, 100], [0, 100, 100])
        row = diagnose(a, b, None, 0, REF)
        self.assertEqual((row["event"], row["dp_event"]), ("gain", "kept"))
        self.assertEqual(row["dp_changed"], "none")
        self.assertEqual(row["base_failed"], "F2+F3")
        self.assertEqual(row["d_failed"], "none")

    def test_conflict_requires_same_triple(self):
        a = trace([0, 500, 0], pick=(0, 3, 2))
        b = trace([0, 0, 500], pick=(0, 1, 4))
        for feasible in (False, True):
            triples = [(0, 3, 2), (0, 1, 4)]
            if feasible:
                triples.append((0, 1, 2))
            pool = SimpleNamespace(hz=np.r_[REF, 1500, 2900], triples=np.array(triples))
            row = diagnose(a, b, pool, 0, REF)
            self.assertEqual(row["event"], "miss")
            self.assertEqual((row["F2_state"], row["F3_state"]), ("gain", "loss"))
            self.assertEqual((row["f23_conflict"], row["f23_feasible"]), (1, int(feasible)))
            self.assertEqual(row["dp_changed"], "F2+F3")

    def test_continuous_improvement_not_a_hit(self):
        row = diagnose(trace([0, 700, 80]), trace([0, 105, 90]), None, 0, REF)
        self.assertEqual(row["F2_state"], "miss")
        self.assertEqual(error_counts(row, "F2")["reduced_hz"], 595.)
        self.assertEqual(error_counts(row, "F3")["worse"], 1)
        self.assertEqual(error_counts(row, "F1")["unchanged"], 1)

    def test_mae_denominator_and_unscored_omissions(self):
        rows = [dict(config=1, **diagnose(trace([0, x, 0]), trace([0, y, 0]), None, 0, REF))
                for x, y in ((300, 200), (101, 100), (90, 110), (95, 80))]
        rows.append(dict(event="omitted"))
        counts = prior.Totals(frames=5, detected=4, gains=1, losses=1, joint100=2)
        totals = summarize_events(rows, counts, {})
        self.assertEqual((totals["gain_F2"], totals["loss_F2"], totals["omitted"]), (1, 1, 1))
        result = list(summarize_errors(rows, counts, {}, "F2", Counter(hits=2),
                                       Counter(gains=1, losses=1), -96))
        self.assertEqual(sum(row["mae_contribution"] for row in result), -24.)
        self.assertEqual(result[-1]["mean_delta"], -100.)

    def test_event_reversal_and_no_missing_prediction_imputation(self):
        row = diagnose(trace([0, 0, 0], [0, 0, 110]),
                       trace([0, 0, 110], [0, 0, 0]), None, 0, REF)
        self.assertEqual((row["event"], row["dp_event"]), ("loss", "gain"))
        with self.assertRaises(ValueError):
            diagnose(trace([0, np.nan, 0]), trace([0, 0, 0]), None, 0, REF)

    def test_exact_parity_and_empty_frames(self):
        audio = next(prior.stimuli())[2]
        times, series = prior.infer(audio)
        reconstruct(audio, times, series)
        series["D"] = np.zeros_like(series["D"])
        with self.assertRaises(ArithmeticError):
            reconstruct(audio, times, series)
        cuts, details = defaultdict(list), []
        collect(cuts, details, 1, "i", "10",
                dict(transition=np.array([True]), steady=np.array([False])),
                REF[None, :], None, None, [None])
        self.assertFalse(details)
        self.assertEqual(cuts["all", "all", "voiced"][0]["event"], "omitted")

    def test_freeze_and_existing_path(self):
        verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
