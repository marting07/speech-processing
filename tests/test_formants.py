"""Independent known-pole oracles, numerical tests and isolated formant UI."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np

from signal_lab.formants import (analyze_formants, analysis_audio, durand_kerner, lpc,
                                 resonances, smooth)
from signal_lab.sources import generate
from signal_lab.vocal_tract import FS, VOWELS, WIDTHS, synthesize


class SourceTests(unittest.TestCase):
    def test_known_source(self):
        a,tract = synthesize(VOWELS["u"],VOWELS["e"],seconds=.6,peak=.45)
        self.assertEqual(len(a.samples),4800)
        self.assertFalse(a.samples.flags.writeable)
        self.assertAlmostEqual(max(abs(a.samples)),.45)
        self.assertEqual(a.samples[0],0)
        self.assertEqual(a.samples[-1],0)
        points = tract.frequencies([0,.3,.6])
        np.testing.assert_allclose(points[[0,2]],[VOWELS["u"],VOWELS["e"]])
        np.testing.assert_allclose(points[1],np.mean(points[[0,2]],axis=0))
        np.testing.assert_array_equal(a.samples,synthesize(VOWELS["u"],VOWELS["e"],
                                      seconds=.6,peak=.45)[0].samples)

    def test_invalid_tract(self):
        for bad in ((150,180,2400),(780,600,2300),(600,1800,4000),(330,490),[np.nan,900,2700]):
            with self.assertRaises(ValueError):
                synthesize(bad)
        for kwargs in (dict(widths=[1,70,100]),dict(f0=0),dict(seconds=10)):
            with self.assertRaises(ValueError):
                synthesize(VOWELS["a"],**kwargs)


class FormantTests(unittest.TestCase):
    def test_exact_poles_and_bandwidth(self):
        # NumPy polynomial construction is only used in tests.
        polys = []
        for f in VOWELS.values():
            poles = np.exp((-np.pi*np.array(WIDTHS)+2j*np.pi*np.array(f))/FS)
            polys.append(np.poly(np.r_[poles,poles.conj()]).real)
        roots = durand_kerner(2*np.array(polys))
        for found,expected in zip(roots,VOWELS.values()):
            hz,bw = resonances(found)
            np.testing.assert_allclose(hz,expected,atol=1e-6)
            np.testing.assert_allclose(bw,WIDTHS,atol=1e-6)
        self.assertTrue(np.isnan(durand_kerner(polys,iterations=1)).all())

    def test_rejected_poles(self):
        self.assertTrue(np.isnan(resonances(np.array([1.1j,-1.1j,1.,0.,.5]))).all())
        for bad in ([[0,1]],[[1,np.nan]],[[1]]):
            with self.assertRaises(ValueError):
                durand_kerner(bad)

    def test_levinson_independent_equations(self):
        x = generate("Harmonics",seconds=.03,snr_db=25).samples
        a,rms = lpc(x,12)
        r = np.correlate(x,x,"full")[len(x)-1:len(x)+12]
        r[0] *= 1+1e-8
        idx = np.arange(12)
        expected = np.linalg.solve(r[abs(idx[:,None]-idx)],-r[1:])
        np.testing.assert_allclose(a[1:],expected,atol=1e-10)
        self.assertAlmostEqual(rms**2,(r@a)/len(x))
        with self.assertRaises(ValueError):
            lpc(np.zeros(50),8)

    def test_anti_alias_and_alignment(self):
        for fs in (8000,16000,22050,44100,48000):
            t = np.arange(fs//5)/fs
            x = np.sin(2*np.pi*1900*t)
            y = analysis_audio(x,fs)
            self.assertEqual(len(y),1600)
            close = np.sin(2*np.pi*1900*np.arange(1600)/8000)
            np.testing.assert_allclose(y[100:-100],close[100:-100],atol=.002)
            if fs>8000:
                reject = analysis_audio(np.sin(2*np.pi*6000*t),fs)
                self.assertLess(abs(reject[100:-100]).max(),.001)

    def test_full_pipeline_without_reference(self):
        for target in VOWELS.values():
            x = synthesize(target,f0=145,seconds=.32)[0].samples
            a = analyze_formants(x,8000,order=8)
            self.assertEqual(a.measured.shape,(30,3))
            np.testing.assert_allclose(a.times,(np.arange(30)*80+119.5)/8000)
            self.assertLess(np.max(np.abs(a.measured-target)),100)
            self.assertTrue((a.bandwidth>0).all())
            f,y,env = a.spectrum(11)
            self.assertEqual(f[-1],4000)
            self.assertAlmostEqual(env.max(),0.)
            self.assertAlmostEqual(y.max(),0.)

    def test_unusable_inputs(self):
        for n in (0,1,239,240,680):
            fit = analyze_formants(np.zeros(n),8000)
            self.assertTrue(np.isnan(fit.states).all())
            if n>=240:
                self.assertIsNone(fit.spectrum(0)[2])
        for kind in ("White noise","Sine"):
            x = generate(kind,seconds=.5).samples
            fit = analyze_formants(x,8000,order=8)
            self.assertTrue(np.isnan(fit.measured).all())
        for bad in ([np.inf],np.zeros((2,2))):
            with self.assertRaises(ValueError):
                analyze_formants(bad,8000)

    def test_six_states_gap_reset_and_causality(self):
        t = np.arange(70)*.01
        speed = np.array([80.,-200.,300.])
        path = np.array([500.,1800.,2700.])+t[:,None]*speed
        states = smooth(path,.01)
        np.testing.assert_allclose(states[-1,3:],speed,atol=1e-6)
        np.testing.assert_array_equal(states[:20],smooth(path[:20],.01))
        path[23] = np.nan
        path[40:,1] -= 500
        states = smooth(path,.01)
        self.assertTrue(np.isnan(states[23]).all())
        np.testing.assert_array_equal(states[[24,40],3:],np.zeros((2,3)))
        np.testing.assert_array_equal(states[[24,40],:3],path[[24,40]])


class VowelViewTests(unittest.TestCase):
    def test_interaction_offset_and_reference_removal(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Formants")
        panel = page.formants
        panel.end.setCurrentText("i")
        panel.duration.setValue(2500)
        panel.make()
        self.assertEqual(page.reference.start,120)
        page.offset.setValue(1.)
        page.refresh()
        self.assertEqual(page.tract.end,VOWELS["i"])
        for i in range(panel.panel.count()):
            panel.panel.setCurrentIndex(i)
            panel.frame.setValue(2)
            self.assertEqual(len(page.figure.axes),1)
        panel.panel.setCurrentText("Vowel triangle")
        panel.click(SimpleNamespace(inaxes=panel.map_axes,button=1,xdata=1470,ydata=680))
        self.assertEqual(page.tract.start,(680,1470,2600))
        self.assertEqual(page.offset.value(),0)
        with patch("signal_lab.page.q.QFileDialog.getOpenFileName",return_value=("demo.wav","")), \
             patch("signal_lab.page.load_wav",return_value=generate(seconds=.01)):
            page.open_file()
        self.assertIsNone(page.tract)
        self.assertIsNone(page.reference)
        self.assertIn("earlier",page.summary.text())
        page.view.setCurrentText("Pitch comparison")
        self.assertTrue(panel.isHidden())
        self.assertTrue(page.window_type.isEnabled())
        app.processEvents()
