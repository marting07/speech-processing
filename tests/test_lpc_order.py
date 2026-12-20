"""Invariants for the read-only, paired order stability audit."""
import csv
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.audit_lpc_order import (ROOT, challenge, order_events, outcomes, paired_frames,
                                     pole_evidence, repeat_agreement, summarize)
from signal_lab.pole_models import ORDERS, prepare
from signal_lab.robust_formants import analyze
from signal_lab.vocal_tract import FS


class OrderAuditTests(unittest.TestCase):
    def test_no_switch_across_gaps_or_clips(self):
        orders = np.array([0, 8, 8, 10, 8, 0, 12, 12, 12, 0])
        pairs, switch, age, runs = order_events(orders)
        np.testing.assert_array_equal(np.flatnonzero(pairs), [2, 3, 4, 7, 8])
        np.testing.assert_array_equal(np.flatnonzero(switch), [3, 4])
        np.testing.assert_array_equal(age, [0, 1, 2, 1, 1, 0, 1, 2, 3, 0])
        self.assertEqual(runs, [2, 1, 1, 3])
        self.assertEqual(order_events(np.zeros(0, int))[-1], [])
        self.assertEqual(order_events(np.array([8]))[-1], [1])
        case = next(challenge())
        row = next(summarize([case,case]))
        self.assertEqual(row["pairs"], 94)
        self.assertEqual(row["runs"], 2)

    def test_agreement_excludes_missing_and_self_comparisons(self):
        paths = np.array([[8,8,0], [8,10,8], [8,10,0]])
        self.assertEqual(repeat_agreement(paths), (4,6))
        self.assertEqual(repeat_agreement(paths[:1]), (0,0))

    def test_disjoint_failures_and_inclusive_tolerance(self):
        truth = np.tile([400., 1500., 2800.], (7,1))
        measured = truth.copy()
        measured[:,2] += [np.nan, 101, 110, -115, 100, -140, -100]
        measured[0] = np.nan
        final = measured.copy()
        final[4:6,2] = [2901.,2700.]
        near = np.array([0,0,1,1,1,0,1],bool)
        supported = np.array([0,0,0,1,1,0,1],bool)
        r = outcomes(SimpleNamespace(states=final,measured=measured),truth,near,supported)
        for i,k in enumerate(("missing","no_pole","rejected","not_chosen","spoiled","rescued")):
            np.testing.assert_array_equal(np.flatnonzero(r[k]), [i])
        np.testing.assert_array_equal(np.flatnonzero(r["f3"]), [5,6])

    def test_poles_before_and_after_bandwidth_gates(self):
        z = np.exp((-np.pi*np.array([100.,750.,-100.])+2j*np.pi*2700)/FS)
        bank = SimpleNamespace(roots={8:z[:,None]})
        panel = SimpleNamespace(magnitude=np.ones((3,121)))
        near, allowed = pole_evidence(panel,bank,SimpleNamespace(orders=[8]*3),[2700]*3)
        np.testing.assert_array_equal(near, [True, True, False])
        np.testing.assert_array_equal(allowed, [True, False, False])

    def test_against_frozen_estimator(self):
        for _, _, _, level, x, ref in challenge():
            if level != "20":
                continue
            panel = prepare(x,FS)
            truth = ref.frequencies(panel.times)
            data, orders, _, _ = paired_frames(panel,truth)
            for name, rule in (("fixed",8), ("mdl","MDL")):
                fit = analyze(x,FS,model="Burg",rule=rule,temporal=True,adaptive=True)
                errors = abs(fit.states[:,:3]-truth)
                np.testing.assert_array_equal(data[name+"_joint"], (errors <= 100).all(1))
                np.testing.assert_array_equal(data[name+"_f3"], errors[:,2] <= 100)
                if name == "mdl":
                    np.testing.assert_array_equal(fit.orders,orders)
            return
        self.fail("Missing noisy condition")

    def test_published_counts(self):
        for panel in ("challenge","replay"):
            with (ROOT/f"docs/lpc_order_{panel}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(r["subset"]=="all" for r in rows),8)
            for r in rows:
                n = int(r["frames"])
                for name in ("fixed","mdl"):
                    def count(field):
                        return int(r[name+"_"+field])
                    self.assertEqual(n, sum(count(k) for k in
                        ("missing","no_pole","rejected","not_chosen","spoiled","f3")))
                    self.assertEqual(count("f3"),count("raw")+count("rescued")-count("spoiled"))
                    self.assertEqual(count("detected"),count("f3")+count("low")+count("high"))
                    self.assertLessEqual(count("joint"),count("f3"))
                    self.assertLessEqual(count("supported"),count("near"))
                for metric in ("joint","f3"):
                    self.assertEqual(int(r["fixed_"+metric])-int(r["mdl_"+metric]),
                                     int(r[metric+"_fixed_only"])-int(r[metric+"_mdl_only"]))
                if r["subset"]=="all":
                    valid = sum(int(r[f"p{p}"]) for p in ORDERS)
                    self.assertEqual(int(r["runs"]),valid-int(r["pairs"])+int(r["switch"]))
                    self.assertLessEqual(int(r["agree"]),int(r["repeat_pairs"]))
                    if panel == "challenge":
                        self.assertEqual(n,864 if r["snr"]=="clean" else 3456)
