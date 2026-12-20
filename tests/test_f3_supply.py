"""Controls for the 4.8.11 order and union denominators."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_supply as audit
from signal_lab.f3_supply import ORDERS, diagnose, describe
from signal_lab.formant_motion import Pole
from signal_lab.multiorder import pool


def pole(f, b=120., admitted=True):
    return Pole(f, b, np.exp(-np.pi*b/8000), admitted)


def classify(groups, target=3000.):
    groups = {p: groups.get(p, ()) for p in ORDERS}
    kept = [(z.hz, z.bw, p) for p in ORDERS for z in groups[p] or () if z.admitted]
    return diagnose(groups, True, pool(kept, np.ones(121), np.zeros(4)), target)


class TestF3Supply(unittest.TestCase):
    def test_periodicity_solver_and_no_triple_are_distinct(self):
        empty = dict.fromkeys(ORDERS)
        for valid, stage in ((False, "gate"), (True, "unresolved")):
            self.assertEqual(diagnose(empty, valid, None, 3000.)["stage_union"], stage)
        self.assertEqual(classify({})["stage_union"], "absent")
        self.assertEqual(classify({6: [pole(3000.)]})["stage_union"], "no_triple")
        with self.assertRaises(ValueError):
            classify({}, np.nan)

    def test_last_survivor_sets_union_barrier(self):
        groups = {6: [pole(2899.)], 8: [pole(3000., 900., False)],
                  10: [pole(2999., 610., False)], 12: None}
        r = classify(groups)
        self.assertEqual((r["stage_union"], r["width_union"]), ("wide", 610.))
        self.assertEqual((r["stage_6"], r["distance_6"]), ("absent", 101.))
        self.assertEqual(r["stage_12"], "unresolved")
        groups[12] = [pole(3020., 9., False)]
        r = classify(groups)
        self.assertEqual((r["stage_12"], r["stage_union"]), ("narrow", "mixed"))
        groups[12] = [pole(3020., 600., False)]
        self.assertEqual(classify(groups)["stage_union"], "support")

    def test_bounds_and_mixed_order_third_slot(self):
        for f, b in ((3750., 10.), (3750., 600.)):
            groups = {6: [pole(100.)], 8: [pole(f-180)], 12: [pole(f, b)]}
            r = classify(groups, f+100.)
            self.assertEqual((r["stage_12"], r["stage_union"], r["n_orders"]),
                             ("available", "available", 1))
        self.assertEqual(classify({8: [pole(3751., 30., False)]}, 3700.)["stage_union"],
                         "frequency")

    def test_admitted_but_blocked_in_lower_slot(self):
        groups = {6: [pole(300.)], 8: [pole(2821.)], 10: [pole(3000.)], 12: [pole(3300.)]}
        r = classify(groups)
        self.assertEqual((r["stage_union"], r["stage_10"]), ("blocked", "blocked"))
        groups[8] = [pole(2820.)]
        groups[12] = [pole(3100.)]
        r = classify(groups)
        self.assertEqual(r["n_orders"], 2)
        self.assertEqual(audit.counts([r], "union")["exclusive"], 0)

    def test_support_floor_and_stability(self):
        z = .9*np.exp(2j*np.pi*3000/8000)
        roots = np.array([z, z.conjugate(), 2*z, .5])
        spectrum = np.zeros(121)
        spectrum[0] = 1.
        spectrum[90] = 10**(-45/20)
        self.assertEqual(len(describe(roots, spectrum)), 1)
        self.assertTrue(describe(roots, spectrum)[0].admitted)
        spectrum[90] *= .999
        self.assertEqual(classify({6: describe(roots, spectrum)})["stage_union"], "support")

    def test_gap_excluded_from_recurrence_and_width_median(self):
        rows = []
        for draw, group, groups in ((1, "gap", {}), (2, "missing", {6: [pole(3000., 700., False)]}),
                                    (3, "available", {6: [pole(3000.)]})):
            if group != "gap":
                groups[8] = [pole(300.), pole(1500.), pole(3500.)]
            rows.append(dict(config=97, draw=draw, frame=8, group=group,
                             base_final=0, d_final=0, **classify(groups)))
        result = audit.summarize(rows)
        r = result["recurrence"][0]
        self.assertEqual((r["n"], r["wide"], r["gaps"], r["covered"]), (1, 1, 1, 1))
        wide = next(b for b in result["barriers"] if b["order"] == "union" and b["stage"] == "wide")
        self.assertEqual(wide["median_min_bw"], 700.)
        with self.assertRaises(ArithmeticError):
            audit.check_panel(rows)

    def test_prior_chain_and_output_guard(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
