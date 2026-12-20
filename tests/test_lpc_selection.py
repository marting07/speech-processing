"""Independent selector checks, including frozen controls and causal histories."""
import csv
import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np

from scripts.benchmark_pitch import mix
from signal_lab.lpc_selection import (CONTROLS, METHODS, SELECTORS, compare, geometry_costs,
                                     hybrid_orders, spectral_scores, spectral_weights)
from signal_lab.pole_models import ORDERS, burg, information_scores, prepare
from signal_lab.robust_formants import analyze
from signal_lab.vocal_tract import FS, VOWELS, synthesize


class SelectorTests(unittest.TestCase):
    def setUp(self):
        audio,_ = synthesize(VOWELS["u"],VOWELS["i"],seconds=.25)
        self.x = mix(audio.samples,95173,20)

    def test_uniform_spectral_weights_recover_mdl(self):
        for length in (20,30,40):
            frames = prepare(self.x,FS,length).frames
            coeff = dict(burg(frames))
            n = frames.shape[1]-max(ORDERS)
            scores = spectral_scores(frames,coeff,np.ones((len(frames),n//2+1)))
            np.testing.assert_allclose(scores,information_scores(frames,coeff)["MDL"],atol=1e-8)

    def test_spectral_peaks_follow_input_and_not_amplitude(self):
        t = np.arange(240)/FS
        tones = np.sin(2*np.pi*np.array([500,1900])[:,None]*t)
        weights = spectral_weights(tones,228)
        np.testing.assert_allclose(weights,spectral_weights(.03*tones,228),atol=1e-10)
        self.assertTrue((weights>=1).all() and (weights<=7).all())
        self.assertGreater(weights[0,14],weights[0,54])
        self.assertGreater(weights[1,54],weights[1,14])

    def test_matching_is_order_local(self):
        f = np.tile([500.,1400.,2800.],(1,4,1))
        w = np.full_like(f,100.)
        f[0,2,2] += 450
        roots = {p: np.exp((2j*np.pi*f[:,i]-np.pi*w[:,i])/FS) for i,p in enumerate(ORDERS)}
        cost = geometry_costs(f,w,roots)[0]
        self.assertLess(cost[0],cost[1])
        self.assertGreater(cost[2],cost[1])
        f[0,2] = np.nan
        incomplete = geometry_costs(f,w,roots)[0]
        self.assertTrue(np.isinf(incomplete[2]))
        self.assertEqual(incomplete[1],cost[1])

    def test_hybrid_gap_and_prefix(self):
        costs = np.array([[0.,1.],[1.,0.],[np.inf,np.inf],[1.,0.]])
        f = np.tile([[500.,1500.,2700.],[700.,1800.,3200.]],(4,1,1))
        orders = hybrid_orders(costs,f,(8,10))
        np.testing.assert_equal(orders,[8,8,0,10])
        np.testing.assert_equal(orders[:2],hybrid_orders(costs[:2],f[:2],(8,10)))

    def test_frozen_references_and_no_lookahead(self):
        original = self.x.copy()
        fits = compare(self.x,FS,methods=METHODS+CONTROLS)
        for rule in ("MDL",8,10):
            expected = analyze(self.x,FS,rule=rule)
            np.testing.assert_equal(fits[rule].states,expected.states)
            np.testing.assert_equal(fits[rule].orders,expected.orders)
        prefix = compare(self.x[:1200],FS)
        for rule in SELECTORS:
            n = len(prefix[rule].times)
            np.testing.assert_equal(fits[rule].orders[:n],prefix[rule].orders)
            np.testing.assert_allclose(fits[rule].states[:n],prefix[rule].states)
            self.assertTrue(set(fits[rule].orders).issubset({0,*ORDERS}))
        np.testing.assert_equal(self.x,original)

    def test_no_evidence(self):
        for n in (0,1,239,480):
            for r in compare(np.zeros(n),FS).values():
                self.assertFalse(r.orders.any())
                self.assertTrue(np.isnan(r.measured).all())
        with self.assertRaises(ValueError):
            compare(self.x,FS,methods=("oracle",))

    def test_benchmark_reference_is_post_hoc(self):
        from scripts import benchmark_lpc_selectors as bench
        events = []

        def predictor(x,fs,*,methods):
            result = compare(x,fs,methods=methods)
            events.append("predicted")
            return result

        class Reference:
            def frequencies(self,times):
                events.append("scored")
                return np.zeros((len(times),3))

        with patch.object(bench,"compare",predictor):
            rows = list(bench.summarize([("glide","ignored",0,"clean",self.x,Reference())]))
        self.assertEqual(events,["predicted","scored"])
        self.assertEqual(len(rows),len(METHODS+CONTROLS))
        self.assertTrue(all(r["joint"]==0 for r in rows))

    def test_control_and_selector_coverage(self):
        fits = compare(self.x,FS,methods=SELECTORS+CONTROLS)
        for r in fits.values():
            np.testing.assert_equal(r.orders>0,np.isfinite(r.measured).all(1))
            np.testing.assert_equal(r.orders>0,fits["Feasible MDL"].orders>0)

    def test_paired_results(self):
        root = Path(__file__).resolve().parents[1]
        for panel in ("dev","fresh"):
            with (root/f"docs/lpc_selectors_{panel}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),72)
            for group,snr in {(r["group"],r["snr"]) for r in rows}:
                bucket = {r["method"]:r for r in rows if (r["group"],r["snr"])==(group,snr)}
                self.assertEqual(set(bucket),set(map(str,METHODS+CONTROLS)))
                base = bucket["MDL"]
                for name,r in bucket.items():
                    self.assertEqual(r["frames"],base["frames"])
                    self.assertLessEqual(int(r["switches"]),int(r["pairs"]))
                    if name in SELECTORS+CONTROLS:
                        self.assertEqual(r["detected"],bucket["Feasible MDL"]["detected"])
                        self.assertEqual(sum(int(r[f"p{p}"]) for p in ORDERS),int(r["detected"]))
                    if group=="control":
                        self.assertEqual(r["joint"],"")
                        continue
                    self.assertLessEqual(int(r["joint"]),int(r["f3"]))
                    self.assertLessEqual(int(r["f3"]),int(r["detected"]))
                    for key in ("f3","joint"):
                        self.assertEqual(int(r[key])-int(base[key]),
                                         int(r[key+"_gain"])-int(r[key+"_loss"]))


class SelectorViewTests(unittest.TestCase):
    def test_target_removal_and_audio_isolation(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        from signal_lab.sources import generate
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Formants 4.1")
        page.robust.order.setCurrentText("AIC")
        page.view.setCurrentText("LPC selectors")
        page.formants.duration.setValue(300)
        page.formants.end.setCurrentText("i")
        page.formants.make()
        x = page.result.signal.copy()
        page.selectors.noise.setCurrentText("20")
        for method in SELECTORS:
            page.selectors.method.setCurrentText(method)
            self.assertIn(method,page.summary.text())
        self.assertIn("Joint",page.summary.text())
        def tracks():
            return [ax.lines[-1].get_ydata().copy() for ax in page.figure.axes]
        before = tracks()
        page.tract = None
        page.draw()
        self.assertIn("No reference",page.summary.text())
        np.testing.assert_equal(before,tracks())
        np.testing.assert_equal(page.result.signal,x)
        page._replace(generate(seconds=.01),0)
        self.assertIn("earlier",page.summary.text())
        page.view.setCurrentText("Formants 4.1")
        self.assertTrue(page.selectors.isHidden())
        self.assertEqual(page.robust.order.currentText(),"AIC")
        app.processEvents()
