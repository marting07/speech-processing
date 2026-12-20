"""Checks for the common-sample audit, without speech or private readings."""
import unittest

from scripts.check_vowel_mae import METHODS, audit, sensitivity
from scripts.score_vowel_readings import summarize
from scripts.vowel_agreement import Reading


class AuditTests(unittest.TestCase):
    def test_leave_one_out_ties_and_small_samples(self):
        def wins(*vectors):
            return list(sensitivity([dict(zip(METHODS, v)) for v in vectors]).values())

        self.assertEqual(wins(), [0, 0, 0])
        self.assertEqual(wins((1, 2, 3)), [0, 0, 0])
        self.assertEqual(wins((1, 1, 3), (4, 4, 5)), [0, 0, 0])
        self.assertEqual(wins((10, 5, 10), (2, 2, 3), (10, 20, 5)), [0, 1, 2])

    def test_matched_count_and_mae(self):
        a = Reading(0, 80, (300, 850, None))
        b = Reading(0, 80, (400, 950, None))
        ref = Reading(0, 80, (350, 900, None))
        points = dict.fromkeys(METHODS, (400, 1000, 2300))
        records = [(v, a, b, ref, True, points) for v in "aeiou"]
        records.append(("u", a, b, ref, True, {**points, 8: None}))
        rows = {(r["vowel"], r["formant"], str(r["method"])): r
                for r in summarize(records) if r["sample"] == "common"}
        self.assertEqual(len(list(audit(records, rows))), 54)
        row = rows["u", "F1", "8"]
        self.assertEqual((row["references"], row["measured"], row["mae_hz"]), (2, 1, 50))
        for key, bad in (("measured", 2), ("mae_hz", 0)):
            original = row[key]
            row[key] = bad
            with self.assertRaises(ValueError):
                list(audit(records, rows))
            row[key] = original
