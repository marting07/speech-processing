"""4.9.6 controls on geometric pairing and frozen observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_roots as audit
from signal_lab.f3_roots import compare, status, union
from signal_lab.formant_motion import Pole
from signal_lab.pole_models import ORDERS
from signal_lab.vocal_tract import FS


def pole(hz, bw=80., admitted=None):
    if admitted is None:
        admitted = 10 <= bw <= 600 and 100 <= hz <= 3750
    return Pole(hz, bw, float(np.exp(-np.pi*bw/FS)), admitted)


def pair(left, right):
    return compare(left, right, 3000., True, True)


class TestF3Roots(unittest.TestCase):
    def test_identity_and_boundaries(self):
        clean = (pole(2900., 600.),)
        r = pair(clean, clean)
        self.assertEqual(r["event"], "retained")
        self.assertEqual((r["delta_hz"], r["delta_bw"], r["delta_radius"]), (0., 0., 0.))
        self.assertEqual(pair(clean, (pole(3100., 600.01),))["event"], "wide")
        self.assertEqual(pair(clean, (pole(3100.01),))["event"], "shift")
        self.assertEqual(pair(clean, (pole(3000., 9.),))["event"], "rejected")

    def test_multiple_changes(self):
        r = pair((pole(2970.),), (pole(3200., 700.),))
        self.assertEqual((r["event"], r["delta_hz"], r["delta_bw"]), ("shift", 230., 620.))
        self.assertLess(r["delta_radius"], 0)
        result = audit.movement([r])
        self.assertEqual((result["paired"], result["shift_and_wide"]), (1, 1))

    def test_different_root_keeps_supply(self):
        r = pair((pole(2950.),), (pole(2970., 700.), pole(3050.)))
        self.assertEqual((r["event"], r["noisy"], r["replacement"]), ("wide", "accepted", 1))
        totals = audit.summary([r])
        self.assertEqual((totals["kept"], totals["lost"]), (1, 0))

    def test_ambiguity_and_unmatched(self):
        clean = (pole(3000.),)
        tie = (pole(2950.), pole(3050.))
        self.assertEqual(pair(tie, clean)["event"], "source_tie")
        self.assertEqual(pair(clean, tie)["event"], "ambiguous")
        r = pair((pole(3000.), pole(3150.)), (pole(3140.),))
        self.assertEqual(r["event"], "ambiguous")
        self.assertIsNone(r["delta_hz"])
        self.assertEqual(pair(clean, ())["event"], "empty")
        self.assertEqual(pair(clean, None)["event"], "unresolved")
        self.assertEqual(compare(clean, None, 3000., True, False)["event"], "gate")

    def test_clean_absence_and_gain(self):
        r = pair((pole(2600.),), (pole(3020.),))
        self.assertEqual((r["clean"], r["event"]), ("absent", "no_anchor"))
        self.assertEqual(audit.summary([r])["gained"], 1)
        self.assertEqual(status((pole(3020., admitted=False),), 3000., True), "support")
        self.assertEqual(status((pole(3010., 650.), pole(3030., 7.)), 3000., True), "mixed")

    def test_union_never_counts_orders_twice(self):
        data = dict.fromkeys(ORDERS)
        self.assertEqual(union(data, 3000., False), "gate")
        data[8] = (pole(3000., 700.),)
        self.assertEqual(union(data, 3000., True), "unresolved")
        data[10] = data[12] = (pole(3000.),)
        self.assertEqual(union(data, 3000., True), "accepted")
        with self.assertRaises(ValueError):
            union(data, 3000., False)
        with self.assertRaises(ValueError):
            union({}, 3000., True)

    def test_archives_and_exclusive_output(self):
        audit.verify()
        with TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
            audit.run(Path(directory))
