"""Stage 4.1: numerical controls, paired comparisons and UI isolation."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np

from signal_lab.formants import analyze_formants, lpc
from signal_lab.pole_models import ORDERS, burg, information_scores, levinson, prepare
from signal_lab.robust_formants import adaptive_filter, analyze, associate
from signal_lab.sources import generate
from signal_lab.vocal_tract import FS, VOWELS, synthesize


class PredictorTests(unittest.TestCase):
    def setUp(self):
        x = synthesize(VOWELS["a"], VOWELS["i"], seconds=.14)[0].samples
        self.frames = prepare(x, FS).frames

    def test_burg_direct_prediction_errors(self):
        # Direct sums from the previous polynomial, not a lattice implementation.
        x = self.frames[1]
        for weighted in (False, True):
            fits = dict(burg(self.frames, weighted))
            a = np.ones(1)
            for p in range(1, 13):
                f = np.array([x[i:i+p][::-1] @ a for i in range(1, len(x)-p+1)])
                b = np.array([x[i:i+p] @ a for i in range(len(x)-p)])
                e = f*f + b*b
                w = .75 + .25/(1+e/(2*e.mean())) if weighted else 1.
                k = -2*sum(w*f*b)/sum(w*e)
                a = np.r_[a,0] + k*np.r_[0,a[::-1]]
                if p in ORDERS:
                    np.testing.assert_allclose(fits[p][1], a, atol=1e-9)
                    self.assertTrue(all(max(abs(np.roots(row))) < 1 for row in fits[p]))
        self.assertFalse(np.allclose(fits[8], dict(burg(self.frames))[8]))

    def test_nested_levinson_and_equal_support(self):
        fits = dict(levinson(self.frames))
        scores = information_scores(self.frames, fits)
        for column, p in enumerate(ORDERS):
            for i, x in enumerate(self.frames):
                a = lpc(x,p)[0]
                np.testing.assert_allclose(fits[p][i], a, atol=1e-9)
                residual = np.convolve(x,a)[max(ORDERS):len(x)]
                n = len(residual)
                loss = n*np.log(residual @ residual/n)
                self.assertAlmostEqual(scores["AIC"][i,column], loss+2*p, places=6)
                self.assertAlmostEqual(scores["MDL"][i,column], loss+p*np.log(n), places=6)

    def test_stage4_parity(self):
        x = generate("Harmonics", fs=16000, seconds=.31, snr_db=20).samples
        for order in ORDERS:
            old = analyze_formants(x,16000,25,8,order)
            new = analyze(x,16000,25,8,model="Levinson",rule=order,
                          temporal=False,adaptive=False)
            for name in ("times","states","bandwidth","measured"):
                np.testing.assert_allclose(getattr(old,name),getattr(new,name),atol=1e-5,rtol=0)

    def test_no_evidence_and_bad_settings(self):
        for n in (0,1,239,240,640):
            result = analyze(np.zeros(n),FS)
            self.assertEqual(len(result.times), max(0,(n-240)//80+1))
            self.assertTrue(np.isnan(result.states).all())
            self.assertFalse(result.orders.any())
        for args in (dict(rule=7),dict(model="Other"),dict(frame_ms=5),dict(hop_ms=20)):
            with self.assertRaises(ValueError):
                analyze(np.zeros(350),FS,**args)


class TrackingTests(unittest.TestCase):
    def test_spurious_narrow_pole(self):
        poles = [(400,70),(1200,100),(1500,20),(2500,110)]
        previous = np.array([400,1200,2500])
        np.testing.assert_equal(associate(poles)[0],[400,1500,2500])
        np.testing.assert_equal(associate(poles,previous)[0],previous)
        self.assertIsNone(associate([(500,50),(520,50),(2100,70)]))

    def test_innovation_causality_and_resets(self):
        values = np.tile([500.,1400.,2800.],(8,1))
        values[1,1] += 100
        values[3] = np.nan
        values[6:,2] -= 500
        width = np.tile([30.,100.,600.],(8,1))
        states, r = adaptive_filter(values,width,.01)
        np.testing.assert_equal(r[[0,1,4,6]],np.tile([100.,400.,14400.],(4,1)))
        self.assertAlmostEqual(r[2,1],900.)
        self.assertTrue(np.isnan(states[3]).all() and np.isnan(r[3]).all())
        np.testing.assert_equal(states[[4,6],:3],values[[4,6]])
        np.testing.assert_equal(states[[4,6],3:],np.zeros((2,3)))
        np.testing.assert_equal(states[:3],adaptive_filter(values[:3],width[:3],.01)[0])
        with self.assertRaises(ValueError):
            adaptive_filter(values,width[:-1],.01)

    def test_frozen_default_and_prefix(self):
        x, ref = synthesize(VOWELS["u"],VOWELS["e"],seconds=.36)
        fit = analyze(x.samples,FS)
        short = analyze(x.samples[:1600],FS,model="Burg",rule="MDL",temporal=True,adaptive=True)
        self.assertTrue((abs(fit.states[:,:3]-ref.frequencies(fit.times))<=100).all())
        for name in ("states","variance","orders","measured"):
            np.testing.assert_allclose(getattr(fit,name)[:len(short.times)],getattr(short,name))

    def test_paired_scoring_including_missing(self):
        from scripts.benchmark_robust_formants import summarize
        x, ref = synthesize(VOWELS["e"],seconds=.12)
        rows = list(summarize([("static","e",120,"clean",x.samples,ref),
                               ("static","e",120,"clean",np.zeros_like(x.samples),ref)]))
        self.assertEqual(len(rows),45)
        for r in rows:
            self.assertEqual(r["frames"],20)
            self.assertLessEqual(r["detected"],10)
            self.assertEqual(r["correct"],r["baseline_correct"]+r["gains"]-r["losses"])
            self.assertEqual(r["accuracy"],5*r["correct"])


class ViewTests(unittest.TestCase):
    def test_preview_snr(self):
        from signal_lab.robust_formant_view import analysis_mix
        x = generate("Harmonics",seconds=.3).samples
        for level in ("30","20","10"):
            y = analysis_mix(x,level)
            error = y-x
            self.assertAlmostEqual(10*np.log10((x@x)/(error@error)),float(level))
            np.testing.assert_equal(y,analysis_mix(x,level))
        self.assertIs(x,analysis_mix(x,"Off"))
        self.assertTrue(np.isfinite(analysis_mix(np.zeros(80),"20")).all())

    def test_comparison_and_original_view_are_separate(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Formants")
        page.formants.order.setCurrentText("10")
        page.formants.end.setCurrentText("i")
        page.formants.duration.setValue(500)
        page.formants.make()
        page.offset.setValue(.1)
        page.refresh()
        original = page.audio.samples.copy()
        signal = page.result.signal.copy()
        page.view.setCurrentText("Formants 4.1")
        self.assertTrue(page.formants.order.isHidden())
        self.assertEqual(page.robust.order.currentText(),"MDL")
        self.assertIn("100 Hz",page.summary.text())
        self.assertAlmostEqual(page.figure.axes[0].lines[0].get_xdata()[0],.1+119.5/FS)
        page.robust.noise.setCurrentText("20")
        page.robust.model.setCurrentText("Weighted")
        page.robust.match.setCurrentText("Bands")
        page.robust.order.setCurrentText("AIC")
        for i,n in enumerate((1,2,1)):
            page.robust.plot_type.setCurrentIndex(i)
            self.assertEqual(len(page.figure.axes),n)
        np.testing.assert_equal(page.audio.samples,original)
        np.testing.assert_equal(page.result.signal,signal)
        page._replace(generate(seconds=.2),0)
        self.assertIn("No reference",page.summary.text())
        page._replace(generate(seconds=.01),0)
        self.assertIn("earlier",page.summary.text())
        page.view.setCurrentText("Formants")
        self.assertEqual(page.formants.order.currentText(),"10")
        self.assertFalse(page.formants.order.isHidden())
        self.assertTrue(page.robust.isHidden())
        app.processEvents()
