"""Synthetic controls for the 4.4.5 /u/ boundary audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_uno_boundary import coverage, inspect, run, summarize
from signal_lab.uno_boundary import classify, contrasts, position
from signal_lab.vowel_slopes import TERMS


def values(db):
    return dict.fromkeys(TERMS, db)


class BoundaryTests(unittest.TestCase):
    def test_half_open_end_and_entry(self):
        self.assertIsNone(position(55, None))
        self.assertEqual(position(45, (45, 65)), "other")
        self.assertEqual(position(55, (45, 65)), "inside")
        self.assertEqual(position(65, (45, 65)), "cross")
        self.assertEqual(position(75, (45, 65)), "other")

    def test_intersection_does_not_imply_shared_exit(self):
        a, b = (45, 65), (45, 74)
        ends = [55, 65, 75]
        groups = classify(ends, a, (a, b))
        self.assertEqual(groups["inside"], [55])
        self.assertEqual(groups["discordant"], [65, 75])
        self.assertFalse(groups["cross"])
        self.assertEqual(classify(ends, a)["cross"], [65])
        self.assertEqual(classify(ends, b)["cross"], [75])
        self.assertFalse(classify(ends, None, (a, b))["inside"])

    def test_containment_is_stricter_than_center_membership(self):
        self.assertEqual(classify([55], (10, 90))["contained"], [55])
        self.assertFalse(classify([55], (11, 90))["contained"])
        self.assertFalse(classify([55], (10, 89))["contained"])

    def test_non_adjacent_control_only(self):
        steps = {55: values(1), 65: values(3), 95: values(5)}
        labels = classify(steps, (45, 94))
        pairs = list(contrasts(labels, steps))
        self.assertEqual(len(pairs), len(TERMS))
        self.assertTrue(all(p["mode"] == "all_inside" and p["delta"] == 3 for p in pairs))

    def test_clip_weighting_missing_marks_and_nasal(self):
        ref = (45, 75)
        rows = inspect([
            ("uno", 1, {55: values(0), 65: values(2), 75: values(4)}, ref, ref, ref, (75, 100)),
            ("uno", 2, {65: values(2), 75: values(1)}, ref, ref, ref, None),
            ("uno", 3, {}, ref, ref, ref, None),
            ("uno", 4, {65: values(3)}, None, ref, None, None),
        ])
        total = coverage(rows)[0]
        self.assertEqual((total["marked"], total["marked_no_steps"]), (3, 1))
        self.assertEqual((total["adjacent"], total["nasal_known"], total["ends_in_n"]), (2, 1, 1))
        a, b = [r for r in summarize(rows) if r["sheet"] == "agreement" and r["term"] == TERMS[0]]
        self.assertEqual((a["clips"], a["mean_delta"], a["lower"], a["higher"]), (2, .5, 1, 1))
        self.assertEqual((b["clips"], b["mean_delta"]), (2, 1))

    def test_empty_comparison_and_existing_output(self):
        rows = inspect([("five", 1, {}, None, None, None, None)])
        self.assertIsNone(next(summarize(rows))["mean_delta"])
        self.assertIsNone(coverage(rows)[0]["nasal_known"])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))

    def test_control_compares_changes_and_requires_two_adjacent_inside_steps(self):
        ref = (45, 85)
        steps = {55: values(8), 65: values(5), 75: values(2), 85: values(1)}
        gap = {t: row for t, row in steps.items() if t != 65}
        rows = inspect([("uno", i, s, ref, ref, ref, None)
                        for i, s in enumerate((steps, gap))])
        self.assertEqual(next(summarize(rows))["clips"], 2)
        check = next(summarize(rows, control=True))
        self.assertEqual(check["clips"], 1)
        self.assertEqual((check["interior"], check["crossing"], check["mean_delta"]),
                         (-3, -1, 2))
        self.assertEqual((check["negative_inside"], check["higher"]), (1, 1))
