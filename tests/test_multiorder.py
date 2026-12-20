"""Numerical, acoustic and isolation checks for the stage 4.2 experiment."""
import csv
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np

from scripts.benchmark_pitch import mix
from signal_lab.lpc_selection import compare as original
from signal_lab.multiorder import (METHODS, MIN_GAP, Predictor, choose, compare, follow, pool,
                                   support)
from signal_lab.robust_formants import adaptive_filter
from signal_lab.vocal_tract import FS, VOWELS, synthesize


def synthetic():
    audio,_ = synthesize(VOWELS["a"],VOWELS["i"],seconds=.32)
    return mix(audio.samples,34217,20)


class MultiorderTests(unittest.TestCase):
    def test_only_partial_orders(self):
        poles = [(2600,160,8),(1300,100,10),(510,60,6)]
        frame = pool(poles,np.ones(121),np.zeros(4))
        for method in METHODS:
            idx = choose(frame,method)
            np.testing.assert_equal(frame.order[idx],[6,10,8])
            np.testing.assert_equal(frame.bw[idx],[60,100,160])
        self.assertIsNone(choose(frame,"Single order"))

    def test_repeated_resonances_and_missing_evidence(self):
        for poles in ([],[(500,80,8),(510,70,12),(2700,120,10)],
                      [(500,80,8),(1600,60,12),(1600,140,6)]):
            self.assertIsNone(pool(poles,np.ones(121),np.zeros(4)))
        for n in (0,1,239,560):
            for fit in compare(np.zeros(n),FS).values():
                self.assertFalse(fit.orders.any())
                self.assertTrue(np.isnan(fit.states).all())
        with self.assertRaises(ValueError):
            compare(np.ones(400),FS,methods=("invalid",))

    def test_consensus_votes_each_order_once(self):
        freq = np.array([500,500,510,520,575,880])
        votes = support(freq,np.array([6,6,8,8,10,12]))
        self.assertAlmostEqual(votes[0],1-10/150+.5)
        self.assertEqual(votes[-1],0)
        poles = [(500,70,6),(1350,100,8),(2250,60,6),
                 (2780,140,8),(2800,120,10),(2810,155,12)]
        frame = pool(poles,np.ones(121),np.zeros(4))
        self.assertEqual(frame.hz[choose(frame,"Independent")][-1],2250)
        self.assertGreater(frame.hz[choose(frame,"Consensus")][-1],2700)

    def test_prediction_affects_only_fusion(self):
        poles = [(500,80,8),(1300,100,8),(2250,90,8),(2780,140,8)]
        frame = pool(poles,np.ones(121),np.zeros(4))
        predicted = np.array([500,1300,2760])
        for name in ("Independent","Consensus"):
            np.testing.assert_equal(choose(frame,name),choose(frame,name,predicted))
        self.assertEqual(frame.hz[choose(frame,"Fusion")][-1],2250)
        self.assertEqual(frame.hz[choose(frame,"Fusion",predicted)][-1],2780)

    def test_recursive_predictor_matches_frozen_kalman(self):
        t = np.arange(80)
        f = np.array([500.,1400.,2800.]) + np.sin(t[:,None]/7)*[60,120,180]
        f[41:,1] += 400
        bw = np.array([70.,100.,150.]) + 20*np.sin(t[:,None])
        expected, variance = adaptive_filter(f,bw,.01)
        p = Predictor(.01)
        for i in range(len(t)):
            state, r = p.update(f[i],bw[i])
            np.testing.assert_allclose(state,expected[i],atol=1e-7)
            np.testing.assert_allclose(r,variance[i],atol=1e-7)
            np.testing.assert_allclose(p.prediction,state[:3]+.01*state[3:])

    def test_preexisting_controls_causality_and_bounds(self):
        x = synthetic()
        before = x.copy()
        results = compare(x,FS)
        old = original(x,FS,methods=("Hybrid","Feasible MDL",8))
        for name,r in old.items():
            np.testing.assert_equal(r.states,results[name].states)
        prefix = compare(x[:1440],FS,methods=METHODS)
        for name in METHODS:
            r = results[name]
            n = len(prefix[name].times)
            np.testing.assert_equal(r.orders[:n],prefix[name].orders)
            np.testing.assert_allclose(r.states[:n],prefix[name].states)
            self.assertEqual(r.orders.shape,r.measured.shape)
            seen = np.isfinite(r.measured).all(1)
            self.assertTrue(seen.any())
            self.assertTrue(np.all(np.diff(r.measured[seen],axis=1)>=MIN_GAP))
            self.assertTrue(np.all(np.diff(r.states[seen,:3],axis=1)>=MIN_GAP))
            np.testing.assert_equal((r.orders>0).all(1),seen)
        np.testing.assert_equal(x,before)

    def test_truth_only_after_fitting(self):
        from scripts import benchmark_multiorder as bench
        events = []

        def predict(x,fs):
            result = compare(x,fs)
            events.append("fit")
            return result

        class FakeReference:
            def frequencies(self,times):
                events.append("score")
                return np.zeros((len(times),3))

        with patch.object(bench,"compare",predict):
            rows = list(bench.summarize([("static","ignored",0,"clean",synthetic(),FakeReference())]))
        self.assertEqual(events,["fit","score"])
        self.assertEqual(len(rows),7)
        self.assertTrue(all(r["joint"]==0 for r in rows))

    def test_temporal_reset_after_missing_frame(self):
        a = pool([(500,80,8),(1300,100,8),(2780,140,8)],np.ones(121),np.zeros(4))
        b = pool([(500,80,8),(1300,100,8),(2250,90,8),(2780,140,8)],np.ones(121),np.zeros(4))
        r = follow(SimpleNamespace(times=np.arange(4)*.01,dt=.01),[a,b,None,b],"Fusion")
        np.testing.assert_equal(r.measured[:,2],[2780,2780,np.nan,2250])
        np.testing.assert_equal(r.orders[2],np.zeros(3))
        np.testing.assert_equal(r.states[3,3:],np.zeros(3))

    def test_published_counts(self):
        for panel in ("dev","fresh"):
            path = Path(__file__).resolve().parents[1]/f"docs/multiorder_{panel}.csv"
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),63)
            bases = {(r["group"],r["snr"]):r for r in rows if r["method"]=="Hybrid"}
            for row in rows:
                base = bases[row["group"],row["snr"]]
                self.assertEqual(row["frames"],base["frames"])
                self.assertLessEqual(int(row["mixed"]),int(row["detected"]))
                self.assertLessEqual(int(row["switches"]),int(row["pairs"]))
                if row["method"] not in METHODS:
                    self.assertEqual(int(row["mixed"]),0)
                for f in ("f1","f2","f3"):
                    self.assertEqual(sum(int(row[f+"_p"+p]) for p in ("6","8","10","12")),
                                     int(row["detected"]))
                if row["group"]=="control":
                    self.assertEqual(row["joint"],"")
                    continue
                for k in ("joint","f1","f2","f3"):
                    self.assertLessEqual(int(row["joint"]),int(row[k]))
                    self.assertLessEqual(int(row[k]),int(row["detected"]))
                    self.assertEqual(int(row[k])-int(base[k]),
                                     int(row[k+"_gain"])-int(row[k+"_loss"]))


class ViewTests(unittest.TestCase):
    def test_order_map_reference_removal_and_mode_switch(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        from signal_lab.sources import generate
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("LPC selectors")
        page.selectors.method.setCurrentText("Geometry")
        page.view.setCurrentText("LPC multi-order 4.2")
        page.formants.duration.setValue(300)
        page.formants.end.setCurrentText("i")
        page.formants.make()
        original = page.result.signal.copy()
        ui = page.multiorder
        ui.noise.setCurrentText("20")
        for method in METHODS:
            ui.method.setCurrentText(method)
            self.assertIn("Joint",page.summary.text())
            self.assertEqual(len(page.figure.axes),2)
            orders = ui.fits[method].orders
            image = page.figure.axes[1].images[0].get_array()
            np.testing.assert_equal(image,orders.T//2-2)
        y = ui.fits["Fusion"].states.copy()
        page.tract = None
        ui.key = None
        page.draw()
        self.assertIn("No reference",page.summary.text())
        np.testing.assert_equal(ui.fits["Fusion"].states,y)
        np.testing.assert_equal(page.result.signal,original)
        page._replace(generate("Silence",seconds=.25),0.)
        self.assertFalse(ui.fits["Fusion"].orders.any())
        page._replace(generate(seconds=.01),0.)
        self.assertIn("earlier",page.summary.text())
        page.view.setCurrentText("LPC selectors")
        self.assertTrue(ui.isHidden())
        self.assertEqual(page.selectors.method.currentText(),"Geometry")
        app.processEvents()
