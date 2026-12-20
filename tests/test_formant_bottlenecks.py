"""Stage 4.8.6 controls independent of the full benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_formant_bottlenecks as audit
from scripts.audit_formant_limits import split_limits
from signal_lab.formant_bottlenecks import available, score, supply
from signal_lab.formant_origins import Evidence
from signal_lab.multiorder import pool

REF = np.array([400., 1400., 2500.])
MISS = REF + [0., 200., 0.]


def bank_of(*triples):
    hz = np.unique(triples)
    return supply(Evidence(True, hz, hz, hz, np.stack(triples)), REF)


class TestFormantBottlenecks(unittest.TestCase):
    def test_separate_bandwidth_limits_and_frequency_range(self):
        target = np.array([100., 1400., 3750.])
        row = split_limits(target, np.array([10., 100., 600.]), target)
        self.assertEqual(row["in_range"], 1)
        row = split_limits(target, np.array([9., 100., 601.]), target)
        self.assertEqual(row["missing_min_only"], "F1")
        self.assertEqual(row["missing_max_only"], "F3")
        self.assertEqual(row["missing_in_range"], "F1+F3")
        row = split_limits(target+[-1., 0., 1.], np.full(3, 100.), target)
        self.assertEqual(row["missing_frequency"], "F1+F3")

    def test_inclusive_ordered_unique_frequency_matching(self):
        result, missing = available(np.array([2600., 300., 1500.]), REF)
        self.assertTrue(all(result.values()))
        self.assertEqual(missing, "none")
        result, missing = available(np.array([500., 500., 1800.]), np.array([400., 600., 1800.]))
        self.assertEqual(missing, "none")
        self.assertFalse(result["joint"])
        self.assertTrue(result["F23"])

    def test_individual_support_does_not_imply_one_triple(self):
        ref = np.array([400., 1000., 1270.])
        hz = np.array([400., 750., 1100., 1170., 1900., 2600.])
        p = pool([(v, 120., 8) for v in hz], np.ones(121), np.zeros(4))
        bank = supply(Evidence(True, hz, hz, hz, p.hz[p.triples]), ref)
        self.assertTrue(bank.admitted["joint"])
        self.assertTrue(bank.feasible["F2"] and bank.feasible["F3"])
        self.assertFalse(bank.feasible["F23"])
        self.assertFalse(bank.feasible["joint"])
        y = np.tile([400., 1100., 1900.], (3, 1))
        self.assertEqual(score(bank, y, ref)["joint"]["fail_blocked"], 1)

    def test_gap_reasons_are_exclusive(self):
        empty = np.empty(0)
        for periodic, levels, expected in (
                (False, (empty, empty, empty), "nonperiodic"),
                (True, (REF[:2], REF[:2], REF[:2]), "no_pole"),
                (True, (REF, REF[:2], REF[:2]), "range_bw"),
                (True, (REF, REF, REF[:2]), "support"),
                (True, (REF, REF, REF), "no_triple")):
            bank = supply(Evidence(periodic, *levels, np.empty((0, 3))), REF)
            record = score(bank, np.full((3, 3), np.nan), REF)["joint"]
            self.assertEqual(record["fail_"+expected], 1)
            audit.check_counts(record)

    def test_dp_can_rescue_or_break_local_choice(self):
        bank = bank_of(REF, MISS)
        rescue = score(bank, np.stack([MISS, REF, REF]), REF)["joint"]
        loss = score(bank, np.stack([REF, MISS, MISS]), REF)["joint"]
        self.assertEqual((rescue["local_misses"], rescue["dp_gains"], rescue["final"]), (1, 1, 1))
        self.assertEqual((loss["dp_losses"], loss["fail_dp_loss"]), (1, 1))
        audit.check_counts(rescue+loss)

    def test_smoother_can_hit_without_correct_triple(self):
        record = score(bank_of(MISS), np.stack([MISS, MISS, REF]), REF)["joint"]
        self.assertEqual((record["feasible"], record["final_without_triple"]), (0, 1))
        self.assertEqual(record["smooth_gains"], 1)
        audit.check_counts(record)
        with self.assertRaises(ArithmeticError):
            score(bank_of(MISS), np.stack([REF, MISS, MISS]), REF)

    def test_recovered_then_lost_at_smoother_counts_once(self):
        record = score(bank_of(REF, MISS), np.stack([MISS, REF, MISS]), REF)["joint"]
        self.assertEqual(record["fail_smooth_loss"], 1)
        self.assertEqual(record["dp_gains"], 1)
        self.assertEqual(record["fail_local_and_dp"], 0)
        audit.check_counts(record)
        record["dp_losses"] += 1
        with self.assertRaises(ArithmeticError):
            audit.check_counts(record)

    def test_f23_does_not_require_correct_f1(self):
        bad = REF+[150., 0., 0.]
        bank = bank_of(bad)
        records = score(bank, np.tile(bad, (3, 1)), REF)
        self.assertEqual(records["F23"]["final"], 1)
        self.assertEqual(records["joint"]["fail_no_pole"], 1)
        with self.assertRaises(ValueError):
            supply(Evidence(True, REF, REF, REF, REF[None]), REF[::-1])

    def test_no_output_overwrite_and_frozen_chain(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))

    def test_synthetic_audio_reconstructs_original_shared_paths(self):
        times, series, frames, paths = audit.infer(next(audit.prior.stimuli())[2])
        self.assertEqual(len(frames), len(times))
        for name in ("4.5", "D"):
            np.testing.assert_array_equal(paths[name][:, 2], series[name])
