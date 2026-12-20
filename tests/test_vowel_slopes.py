"""4.4.4 synthetic controls without private data."""
from math import log10
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_vowel_slopes import compare, run, tables
from signal_lab.vowel_slopes import PRIORITY_STEP, TERMS, decompose


def grid(values):
    rows = {}
    for i, pair in enumerate(values):
        if pair is not None:
            level, periodicity = pair
            priority = 2**(-i/10)
            score = level*periodicity*priority
            rows[35+10*i] = {"factors": {"E": (level, periodicity, priority, score)}}
    return rows


def sample(result, length, value):
    return dict(panel="uno", sheet="consensus", result=result, length=length,
                exact=dict.fromkeys(TERMS, value), last=dict.fromkeys(TERMS, value+1))


class SlopeTests(unittest.TestCase):
    def test_factor_signs_and_endpoints(self):
        _, _, steps, rise = decompose(grid([(1, .5), (3, 1), (10, .5), (1, .5)]))
        self.assertEqual(rise["length"], 2)
        self.assertEqual(len(steps), 3)
        self.assertAlmostEqual(rise["exact"]["energy_db"], 5)
        self.assertAlmostEqual(rise["exact"]["periodicity_db"], 0)
        self.assertAlmostEqual(rise["last"]["periodicity_db"], -10*log10(2))
        self.assertAlmostEqual(rise["exact"]["total_db"], 5+PRIORITY_STEP)
        self.assertLess(steps[65]["total_db"], 0)

    def test_gaps_and_non_rises(self):
        _, _, steps, rise = decompose(grid([(1, 1), None, (2, 1), (4, 1)]))
        self.assertEqual(list(steps), [65])
        self.assertEqual(rise["length"], 1)
        for values in ([], [(1, 1)], [(3, 1), (1, 1), (8, 1)]):
            self.assertIsNone(decompose(grid(values))[-1])

    def test_invalid_priority_is_rejected_even_if_product_matches(self):
        g = grid([(1, 1), (2, 1)])
        g[45]["factors"]["E"] = (2, 1, 1, 2)
        with self.assertRaisesRegex(ValueError, "priority"):
            decompose(g)

    def test_exact_standardization_and_last_step(self):
        rows = [sample("hit", 1, 1), sample("hit", 1, 3), sample("late", 1, 2),
                sample("hit", 2, 8), sample("late", 2, 9), sample("late", 2, 10),
                sample("late", 3, 100)]
        strata, exact = compare(rows, "exact")
        self.assertEqual(len(strata), 3)
        self.assertIsNone(strata[-1]["hit_total_db"])
        self.assertEqual((exact["matched_hits"], exact["matched_late"]), (3, 3))
        self.assertEqual(exact["hit_energy_db"], 6)
        self.assertEqual(exact["delta_energy_db"], 1)
        self.assertEqual(exact["within_energy_db"], 1)
        _, last = compare(rows, "last")
        self.assertEqual(last["matched_late"], 4)
        self.assertEqual(last["hit_energy_db"], 5)

    def test_never_match_across_panels_sheets_or_lengths(self):
        hit, late = sample("hit", 1, 5), sample("late", 2, 8)
        _, summary = tables([hit, late, {**hit, "panel": "five", "length": 2},
                             {**hit, "sheet": "reader_a", "length": 2}])
        for row in summary:
            if row["mode"] == "exact":
                self.assertEqual(row["matched_late"], 0)
                self.assertIsNone(row["delta_total_db"])

    def test_no_replacement(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp), Path(tmp))
