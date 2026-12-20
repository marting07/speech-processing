"""Numerical and accounting checks for the synthetic pole audit."""
import csv
import unittest

import numpy as np

from scripts.audit_pole_geometry import (ROOT, analyze_clip, geometry, replication,
                                         scores, temporal)
from signal_lab.pole_models import burg, fit_bank, prepare
from signal_lab.vocal_tract import FS


def pole(hz, width):
    return np.exp((2j*np.pi*hz-np.pi*width)/FS)


class PoleGeometryTests(unittest.TestCase):
    def test_known_pairs_and_gates(self):
        roots = np.array([[pole(2610,100),pole(2400,90)],
                          [pole(2410,300),pole(2900,200)],
                          [pole(2605,800),pole(3100,280)],
                          [pole(2605,-1),.7]])
        roots = np.column_stack((roots,roots.conj()))
        g = geometry(roots,np.full(4,2600),np.ones((4,121)))
        np.testing.assert_array_equal(g["near"],[True,False,True,False])
        np.testing.assert_array_equal(g["supported"],[True,False,False,False])
        np.testing.assert_array_equal(g["count"],[2,2,2,0])
        np.testing.assert_allclose(g["bandwidth"][:3],[100,300,800])
        np.testing.assert_allclose(g["offset"][:3],[10,-190,5])
        self.assertAlmostEqual(g["radius"][0],np.exp(-np.pi*100/FS))
        self.assertTrue(g["bracket"][1])
        self.assertTrue(np.isinf(g["distance"][3]))
        self.assertTrue(np.isnan(g["offset"][3]))

    def test_score_sign_and_relative_residual_energy(self):
        x = next(case[4] for case in replication() if case[3]=="20")
        panel = prepare(x,FS)
        delta, reduction = scores(panel,fit_bank(panel,"Burg"))
        frames = panel.frames[panel.periodic]
        coefficients = dict(burg(frames))
        for i, frame in enumerate(frames):
            e8,e10 = [np.convolve(frame,coefficients[p][i])[12:len(frame)] for p in (8,10)]
            ratio = (e10@e10)/(e8@e8)
            n = len(e8)
            self.assertAlmostEqual(delta[panel.periodic][i],n*np.log(ratio)+2*np.log(n))
            self.assertAlmostEqual(reduction[panel.periodic][i],100*(1-ratio))

    def test_temporal_risk_does_not_bridge_gaps(self):
        order = np.array([10,8,10,10,0,10,12,10,10])
        near = np.array([1,1,1,0,0,1,1,0,1],bool)
        risk = temporal(order,near)
        for field,i in (("from8",2),("stay10",3),("other",7)):
            np.testing.assert_array_equal(np.flatnonzero(risk[field]),[i])

    def test_silence_is_not_a_loss(self):
        _,_,_,_,x,ref = next(replication())
        result = analyze_clip(np.zeros_like(x),ref)
        self.assertFalse(result["order"].any())
        self.assertTrue(np.isnan(result["delta"]).all())
        for key in ("p8_near","p10_near","mdl_near","from8","stay10","other"):
            self.assertFalse(result[key].any())

    def test_reference_cannot_change_fits(self):
        _,_,_,_,x,ref = next(replication())
        a = analyze_clip(x,ref)
        b = analyze_clip(x, type(ref)(ref.start,(350,1600,3300),ref.bandwidths,ref.seconds))
        for key in ("order","delta","reduction","p8_miss","p10_miss","mdl_miss"):
            np.testing.assert_equal(a[key],b[key])
        self.assertFalse(np.array_equal(a["p8_near"],b["p8_near"]))

    def test_partition_and_coverage(self):
        for name in ("replay","replication"):
            with (ROOT/f"docs/lpc_geometry_{name}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            groups = {(r["group"],r["snr"]) for r in rows}
            self.assertEqual(len(groups),8)
            for key in groups:
                bucket = {r["subset"]:r for r in rows if (r["group"],r["snr"])==key}
                def n(label,field="frames"):
                    return int(bucket[label][field])
                self.assertEqual(n("all"),864 if key[1]=="clean" else 3456)
                self.assertEqual(n("chosen10"),sum(n("chosen10_"+k) for k in
                    ("lost","gained","both","neither")))
                self.assertEqual(n("chosen10"),sum(n("chosen10_margin_"+k) for k in
                    ("le2","2to10","gt10")))
                for label in bucket:
                    self.assertEqual(n(label,"p8_near")-n(label,"p10_near"),
                                     n(label,"lost")-n(label,"gained"))
                    self.assertEqual(n(label,"p8_hit")-n(label,"p10_hit"),
                                     n(label,"p8_only_hit")-n(label,"p10_only_hit"))
                    for p in ("p8","p10"):
                        self.assertLessEqual(n(label,p+"_supported"),n(label,p+"_near"))
                        self.assertLessEqual(n(label,p+"_near"),n(label,p+"_with_pair"))
                for mode in ("from8","stay10","other"):
                    self.assertEqual(n("risk_"+mode)-n("risk_"+mode,"p10_near"),n("drop_"+mode))
