"""Independent checks on artificial intervals, without corpus access."""
import unittest

from scripts.audit_vowels_438 import check
from scripts.score_vowels_437 import evaluate


class AuditVowelsTests(unittest.TestCase):
    def setUp(self):
        self.rows = {
            1: dict(vowel="i", B=55, B2=45, B3=55),
            2: dict(vowel="e", B=None, B2=None, B3=None),
            3: dict(vowel="u", B=55, B2=35, B3=35),
            4: dict(vowel="o", B=45, B2=45, B3=45),
            5: dict(vowel="a", B=35, B2=45, B3=45),
        }
        self.marks = {
            "reader_a": {1: (40, 60), 2: (20, 50), 3: (50, 70), 4: None, 5: None},
            "reader_b": {1: (45, 55), 2: (30, 50), 3: (35, 52), 4: (40, 80), 5: None},
            "consensus": {1: (45, 55), 2: (30, 50), 3: None, 4: None, 5: None},
        }
        self.index = {(r["sheet"], r["group"], r["method"]): r
                      for r in evaluate(self.rows, self.marks)}

    def test_counts_and_empty_groups(self):
        all_cases = check(self.rows, self.marks, self.index)[0]
        self.assertEqual((all_cases["both"], all_cases["discordant"], all_cases["single"],
                          all_cases["neither"], all_cases["consensus"]), (3, 1, 1, 1, 2))
        r = self.index["consensus", "all", "B2"]
        self.assertEqual((r["gained"], r["missing"], r["b2_only"]), (1, 1, 1))

    def test_reject_wrong_counts_and_medians(self):
        r = self.index["consensus", "all", "B2"]
        for key in ("refs", "lost", "median_iou", "median_abs_ms"):
            original = r[key]
            r[key] = 999
            with self.assertRaises(ValueError):
                check(self.rows, self.marks, self.index)
            r[key] = original

    def test_reject_off_by_one_intersection(self):
        self.marks["consensus"][1] = (45, 56)
        with self.assertRaises(ValueError):
            check(self.rows, self.marks, self.index)
