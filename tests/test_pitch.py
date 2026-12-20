"""Synthetic-only checks of the pitch kernels, benchmark and isolated lab view."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np

from signal_lab import pitch
from signal_lab.sources import generate
from scripts.benchmark_pitch import metrics, mix, signals, trials


class PitchTests(unittest.TestCase):
    def test_normalized_autocorrelation_and_cepstrum(self):
        x = generate("Harmonics", frequency=173, seconds=.03).samples
        x = x-x.mean()
        ac, cep = pitch._curves(x[None,:],101)
        direct = []
        for lag in range(102):
            a,b = x[:len(x)-lag],x[lag:]
            direct.append((a@b)/np.sqrt((a@a)*(b@b)))
        np.testing.assert_allclose(ac[0],direct,atol=1e-12)
        # FFT library only as an independent test oracle.
        m = np.abs(np.fft.fft(x*np.hanning(len(x)),512))
        floor = max(.15*m.max(),2.5*np.median(m))
        c = np.fft.ifft(np.log(np.maximum(m,floor)/floor)).real
        np.testing.assert_allclose(cep[0],c[:102]/c[0],atol=1e-12)

    def test_difference_functions_against_scalar_definitions(self):
        x = np.array([.2,1.,-1.,0.,-2.,1.,2.])
        amdf, normalized = pitch._differences(x,3)
        sums = []
        for lag in (1,2,3):
            delta = [x[j]-x[lag+j] for j in range(4)]
            sums.append(sum(d*d for d in delta))
            self.assertAlmostEqual(amdf[lag],sum(map(abs,delta))/4)
            self.assertAlmostEqual(normalized[lag],lag*sums[-1]/sum(sums))
        self.assertEqual(normalized[0],1)

    def test_yin_uses_first_qualifying_minimum(self):
        d = np.array([1.,.8,.13,.8,.04,.8])
        self.assertEqual(pitch._period(d,1,4,.15,0.,minimum=True,first=True),2)
        self.assertEqual(pitch._period(d,1,4,.15,0.,minimum=True),4)

    def test_nonintegral_period_and_multiple_rates(self):
        for fs in (8000,16000,22050,44100,48000):
            x = generate("Harmonics",fs=fs,frequency=203,seconds=.103).samples
            for ms in (20,30,40):
                tracks = pitch.track(x,fs,ms)
                self.assertTrue(np.all(abs(tracks.hz-203)<2))
                self.assertEqual(tracks.bounds[0],max(80,2*fs/round(fs*ms/1000)))

    def test_no_pitch_padding_or_dc(self):
        for x in (np.zeros(600),np.ones(600),np.ones(600)*1e-12):
            with np.errstate(all="raise"):
                result = pitch.track(x,8000)
            self.assertTrue(np.isnan(result.hz).all())
            self.assertEqual(result.hz.shape,(4,5))
            np.testing.assert_allclose(result.centers,(119.5+80*np.arange(5))/8000)
        for length in (0,1,239):
            self.assertEqual(pitch.track(np.zeros(length),8000).hz.shape,(4,0))

    def test_input_errors(self):
        for x in ([np.nan], [np.inf], np.zeros((12,2)), np.array([1j])):
            with self.assertRaises(ValueError):
                pitch.track(x,8000)
        for args in (dict(f_min=0), dict(f_max=4000), dict(f_max=85,frame_ms=20),
                     dict(hop_ms=0), dict(frame_ms=100)):
            with self.assertRaises(ValueError):
                pitch.track([0],8000,**args)

    def test_batch_boundaries_and_offset_invariance(self):
        x = generate("Chirp",seconds=.7,frequency=137,second=251).samples
        full = pitch.track(x,8000)
        partial = pitch.track(.4*x[31*80:]+.5,8000)
        np.testing.assert_allclose(full.hz[:,31:],partial.hz,atol=1e-7)
        self.assertTrue(np.all(abs(full.hz-(137+114*full.centers*8000/(len(x)-1)))<8))

    def test_missing_fundamental(self):
        name,x,truth = next(case for case in signals() if case[0]=="missing_127")
        result = pitch.track(x,8000)
        self.assertTrue(np.all(abs(result.hz-truth(result.centers)) < 3))

    def test_controlled_snr_and_shared_draws(self):
        x = generate("Harmonics",frequency=150,seconds=.1).samples
        a = mix(x,1009,0)
        b = mix(x,1009,10)
        np.testing.assert_array_equal(a,mix(x,1009,0))
        # x[0] = 0, so the first samples isolate the two scaled noise signals.
        ratio = b[0]/a[0]
        # b - ratio*a cancels noise but also removes 1/sqrt(10) of b's clean tone.
        scale = (b[1]-ratio*a[1])/(x[1]*(1-1/np.sqrt(10)))
        noise = b/scale-x
        self.assertAlmostEqual(10*np.log10((x@x)/(noise@noise)),10)
        self.assertFalse(np.array_equal(a,mix(x,2027,0)))

    def test_metric_denominators(self):
        r = metrics(np.array([100.,100.,100.,100.,0.,0.]),
                    np.array([102.,200.,50.,np.nan,100.,np.nan]))
        self.assertEqual((r["missed"],r["correct"],r["false_alarm"],r["octaves"]),(1,1,1,2))
        self.assertEqual(r["abs_hz"],152)
        self.assertEqual(r["frames"],6)

    def test_controls_are_not_given_a_fake_snr(self):
        controls = [t for t in trials(seeds=()) if t[1]=="unvoiced"]
        self.assertEqual(len(controls),1)
        name,level,seed,truth,hz = controls[0]
        self.assertEqual(name,"silence")
        self.assertTrue(np.all(truth==0))
        self.assertTrue(np.isnan(hz).all())


class PitchUI(unittest.TestCase):
    def test_no_stale_reference_on_offset_import_and_short_input(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.kind.setCurrentText("Chirp")
        page.duration.setValue(3)
        page.frequency.setValue(120)
        page.second.setValue(300)
        page.regenerate()
        page.view.setCurrentText("Pitch comparison")
        page.frequency.setValue(400)  # unapplied generator edit
        page.offset.setValue(1)
        page.refresh()
        self.assertEqual(len(page.figure.axes),4)
        line = page.figure.axes[0].lines[1]
        t = line.get_xdata()
        self.assertGreater(t[0],1.)
        np.testing.assert_allclose(line.get_ydata(),120+180*t*8000/23999)
        with patch("signal_lab.page.q.QFileDialog.getOpenFileName",return_value=("test.wav","")), \
             patch("signal_lab.page.load_wav",return_value=generate(seconds=.2)):
            page.open_file()
        self.assertIsNone(page.reference)
        self.assertEqual(len(page.figure.axes[0].lines),1)
        page._replace(generate(seconds=.01),0)
        self.assertIn("full frame",page.summary.text())
        page.view.setCurrentText("Numerical audit")
        self.assertIn("Bin spacing",page.summary.text())
        app.processEvents()
