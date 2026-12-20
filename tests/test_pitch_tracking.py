"""Stage 3.1 invariants, tested without voice recordings or live audio."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np

from scripts.benchmark_pitch_tracking import aligned
from signal_lab.pitch import track
from signal_lab.robust_pitch import (WINDOWS_MS, PitchKalman, consensus, track_robust,
                                     voiced, yin_periods)
from signal_lab.sources import generate


class RobustPitchTests(unittest.TestCase):
    def test_legacy_rows_unchanged(self):
        for fs in (8000, 22050, 44100, 48000):
            x = generate("Harmonics",fs=fs,frequency=183,seconds=.12,snr_db=5).samples
            for ms in (20,30,40):
                before = track(x,fs,ms)
                after = track_robust(x,fs,ms)
                np.testing.assert_array_equal(before.centers,after.centers)
                np.testing.assert_array_equal(before.hz,after.estimates[:4])

    def test_alignment_and_kalman_initial_conditions(self):
        x = generate("Sine",frequency=200,seconds=.56).samples
        for ms in WINDOWS_MS:
            r,t = aligned(x,ms)
            self.assertEqual(len(t),51)
            self.assertEqual(r.velocity[0],0.)
            np.testing.assert_allclose(r.estimates[-1],200,atol=1.)
            self.assertEqual(r.bounds[0],100. if ms==20 else 80.)

    def test_fallback_changes_only_near_ties(self):
        d = np.array([1.,.8,.27,.8,.21,.8])
        self.assertEqual(yin_periods(d,1,4),(4.,2.,True))
        d[2] = .37
        self.assertEqual(yin_periods(d,1,4),(4.,4.,True))
        d[2] = .14
        self.assertEqual(yin_periods(d,1,4),(2.,2.,False))
        d[2] = d[4] = .60
        self.assertTrue(np.isnan(yin_periods(d,1,4)[:2]).all())

    def test_consensus_handles_outliers_and_missing_values(self):
        result,n = consensus(np.array([200.,199.,201.,100.]))
        self.assertEqual(n,3)
        self.assertAlmostEqual(result,200)
        result,n = consensus(np.array([np.nan,100.,101.,np.nan]))
        self.assertEqual(n,2)
        self.assertAlmostEqual(result,np.sqrt(10100))
        self.assertTrue(np.isnan(consensus(np.full(4,np.nan))[0]))

    def test_rescue_needs_spectral_and_periodic_support(self):
        tone = generate("Sine",frequency=200,seconds=.03).samples
        self.assertTrue(np.isnan(voiced(200,1,np.zeros(102),8000,rescue_frame=tone)))
        ac = np.zeros(102)
        ac[40] = .15
        self.assertTrue(np.isnan(voiced(200,1,ac,8000)))
        self.assertEqual(voiced(200,1,ac,8000,rescue_frame=tone),200)
        self.assertTrue(np.isnan(voiced(200,1,ac,8000,rescue_frame=np.ones(240))))

    def test_silence_and_short_input(self):
        for ms in WINDOWS_MS:
            silent = track_robust(np.zeros(1000),8000,ms,spectral=True)
            self.assertTrue(np.isnan(silent.estimates).all())
            self.assertTrue(np.isnan(silent.velocity).all())
            self.assertEqual(track_robust([],8000,ms).estimates.shape,(8,0))
        with self.assertRaises(ValueError):
            track_robust([1.,np.nan],8000)
        with self.assertRaises(ValueError):
            track_robust([1.],8000,50)

    def test_causal_state_and_detection_mask(self):
        x = generate("Chirp",frequency=115,second=278,seconds=.8,snr_db=0).samples
        full = track_robust(x,8000,60)
        head = track_robust(x[:3200],8000,60)
        np.testing.assert_allclose(head.estimates,full.estimates[:,:len(head.centers)])
        np.testing.assert_array_equal(np.isnan(full.estimates[-1]),np.isnan(full.estimates[-2]))
        np.testing.assert_array_equal(np.isnan(full.velocity),np.isnan(full.estimates[-2]))
        self.assertTrue((full.support<=4).all())


class KalmanTests(unittest.TestCase):
    def test_ramp_velocity_symmetric_positive_covariance(self):
        tracker = PitchKalman(.01)
        for i in range(100):
            f,v = tracker.step(150+1.5*i)
            np.testing.assert_allclose(tracker.cov,tracker.cov.T,atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(tracker.cov).min(),0)
        self.assertAlmostEqual(f,298.5,places=6)
        self.assertAlmostEqual(v,150,places=6)

    def test_gaps_and_discontinuities(self):
        tracker = PitchKalman(.01)
        tracker.step(170)
        self.assertEqual(tracker.step(340),(340.,0.))
        self.assertTrue(np.isnan(tracker.step(np.nan)).all())
        self.assertIsNone(tracker.cov)
        self.assertEqual(tracker.step(183),(183.,0.))

    def test_noise_reduced_and_parameters_validated(self):
        x = 200+np.tile([4.,-4.],80)
        k = PitchKalman(.01)
        y = np.array([k.step(f)[0] for f in x])
        self.assertLess(y[10:].std(),x.std())
        for args in ((0.,1.,1.),(.01,0.,1.),(.01,1.,np.inf)):
            with self.assertRaises(ValueError):
                PitchKalman(*args)
        with self.assertRaises(ValueError):
            k.step(0.)


class TrackingUI(unittest.TestCase):
    def test_tracking_controls_independent_from_legacy(self):
        from PyQt6.QtWidgets import QApplication
        from signal_lab.page import SignalLab
        app = QApplication.instance() or QApplication([])
        page = SignalLab()
        self.addCleanup(page.close)
        page.view.setCurrentText("Pitch tracking")
        self.assertFalse(page.tracking.isHidden())
        self.assertFalse(page.tracking.rescue.isChecked())
        page.tracking.window.setCurrentText("60 ms")
        page.tracking.rescue.setChecked(True)
        page.tracking.q.setValue(2.)
        page.tracking.r.setValue(16.)
        for i in range(3):
            page.tracking.panel.setCurrentIndex(i)
            self.assertEqual(len(page.figure.axes),2)
            self.assertIn("60 ms pitch", page.summary.text())
        self.assertEqual(page.frame.value(),30)
        page._replace(generate(seconds=.02),0.)
        self.assertIn("Reduce", page.summary.text())
        page.view.setCurrentText("Pitch comparison")
        self.assertTrue(page.tracking.isHidden())
        app.processEvents()
