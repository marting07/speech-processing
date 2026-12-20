"""4.8.12: missing anchors, topology and correspondence denominator controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import audit_f3_pairs as audit
from signal_lab.f3_pairs import closest_complex, cohort, compare, reciprocal
from signal_lab.formant_motion import Pole


def pole(hz, radius=.95, width=100.):
    return Pole(hz, width, radius, 10 <= width <= 600)


def bank(poles, count, periodic=True):
    return SimpleNamespace(periodic=[periodic], pairs=[{6: count}], rows=[{6: poles}])


class TestF3Pairs(unittest.TestCase):
    def test_empty_ties_and_reverse_mismatch(self):
        src = pole(3000.)
        for others, dest, reason in (
                ([], [], "empty"),
                ([], [pole(2850.), pole(3150.)], "forward_tie"),
                ([pole(2600.)], [pole(2800.)], "reverse_tie"),
                ([pole(2650.)], [pole(2800.)], "other_root")):
            self.assertEqual(reciprocal([src, *others], dest, src), (reason, None))
        self.assertEqual(reciprocal([], [src], None), ("no_anchor", None))

    def test_topology_is_not_an_individual_match(self):
        a = bank([pole(500.), pole(1500.), pole(3000.)], 3)
        b = bank([pole(600.), pole(3150.)], 2)
        r = compare(a, b, 0, 6, 3000.)
        self.assertEqual((r["topology"], r["match"], r["agree"]), ("fewer", "paired", 1))
        self.assertAlmostEqual(r["delta_deg"], 6.75)
        b = bank([pole(550.), pole(1550.), pole(1700.)], 3)
        r = compare(a, b, 0, 6, 3000.)
        self.assertEqual((r["topology"], r["match"], r["delta_hz"]), ("same", "other_root", ""))

    def test_anchor_and_reference_are_not_the_same(self):
        a = bank([pole(3100.)], 1)
        b = bank([pole(3101., .75, 700.)], 1)
        r = compare(a, b, 0, 6, 3000.)
        self.assertEqual((r["outside"], r["wide"], r["abs_hz"]), (1, 1, 1))
        self.assertEqual(audit.metrics([r])["moved_gt100"], 0)
        missing = compare(a, b, 0, 6, 2800.)
        self.assertEqual((missing["match"], missing["wide"]), ("no_anchor", ""))
        self.assertEqual(audit.metrics([missing])["median_abs_hz"], "")

    def test_metric_sensitivity(self):
        src = pole(3000.)
        a, b = pole(3101., .45, 2000.), pole(3200.)
        self.assertIs(closest_complex([a, b], src), b)
        self.assertIsNone(closest_complex([a, a], src))
        r = compare(bank([src], 1), bank([a, b], 2), 0, 6, 3000.)
        self.assertEqual((r["dest_hz"], r["complex_hz"], r["agree"]), (3101., 3200., 0))
        self.assertEqual(audit.metrics([r])["different"], 1)

    def test_incomparable_is_not_a_loss(self):
        clean = bank([pole(3000.)], 1)
        for noisy in (bank(None, None, False), bank(None, None)):
            with self.assertRaises(ArithmeticError):
                compare(clean, noisy, 0, 6, 3000.)

    def test_gap_and_wide_excluded(self):
        for group, stage, expected in (("gap", "absent", None), ("missing", "wide", None),
                                       ("available", "available", "control"),
                                       ("missing", "absent", "absent")):
            self.assertEqual(cohort(dict(group=group, stage_union=stage)), expected)

    def test_one_observation_four_orders(self):
        rows = [dict(order=p, topology="fewer" if p < 10 else "same",
                     match="paired" if p != 12 else "other_root", agree=int(p == 10))
                for p in audit.ORDERS]
        self.assertEqual(audit.aggregate(rows), dict(fewer=2, matched=3, agree=1,
                                                    paired_no_drop=1, agree_no_drop=1))
        with self.assertRaises(ArithmeticError):
            audit.aggregate(rows[:3]+rows[:1])

    def test_frozen_chain_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
