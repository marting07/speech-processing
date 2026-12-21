"""6.6 desktop isolation and honest displays for synthetic and session inputs."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab import kalman_enhancement as kalman, wiener
from speech_processing.app.kalman_enhancement_dialog import KalmanEnhancementDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class KalmanEnhancementDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        d = self.window.findChild(KalmanEnhancementDialog)
        if d is not None:
            d.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        next(a for a in menu.actions() if a.text() == "Kalman enhancement...").trigger()
        self.app.processEvents()
        d = self.window.findChild(KalmanEnhancementDialog)
        self.assertTrue(d.isVisible())
        return d

    def test_same_inputs_cached_comparison_and_playback(self):
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        with patch.object(kalman, "enhance", wraps=kalman.enhance) as run, \
                patch.object(wiener, "enhance", wraps=wiener.enhance) as control:
            d = self.open_dialog()
            stream.stop.assert_called_once()
            self.assertEqual(self.window.mode_stack.currentIndex(), 1)
            self.assertIsNone(self.window.session)
            self.assertEqual(d.method.currentData(), "kalman")
            self.assertEqual(d.method.count(), 4)
            self.device.assert_not_called()
            gain = d.gain
            backend = self.device.return_value
            for i in range(4):
                d.method.setCurrentIndex(i)
                key = d.method.currentData()
                self.assertEqual(d.gain, gain)
                self.assertIs(d.y, d.results[key].samples)
                self.assertIn("Voice error", d.metrics.text())
                self.assertIn("SNR change", d.metrics.text())
                axis = d.figure.axes[-1]
                if key == "kalman":
                    self.assertIn("prediction", axis.get_xlabel())
                    self.assertEqual(axis.images[0].get_clim(), (0, 1))
                    np.testing.assert_array_equal(axis.images[0].get_array(), d.results[key].gain.T)
                else:
                    self.assertIn("dB", axis.get_xlabel())
                d.output.click()
                args, kwargs = backend.play.call_args
                np.testing.assert_array_equal(args[0], gain*d.y)
                self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
            run.assert_called_once()
            control.assert_called_once()
            self.assertEqual(len(run.call_args.args), 2)
            for arg, other in zip(run.call_args.args, control.call_args.args, strict=True):
                self.assertIs(arg, other)
            d.reject()
            self.assertEqual(backend.stop.call_count, 4)

    def test_session_snapshot_no_reference_or_write(self):
        self.window.audio_data = np.r_[np.zeros(3200), np.cos(.09*np.arange(16800))]
        self.window.segments = [(72, 220)]
        session = self.window.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertIn("unknown", d.metrics.text())
        self.assertNotIn("Voice error", d.metrics.text())
        self.assertFalse(d.clean.isEnabled())
        self.assertFalse(np.shares_memory(d.x, session.samples))
        np.testing.assert_array_equal(d.x, session.samples[3200:19200])
        np.testing.assert_allclose(d.y, d.x, atol=1e-12)
        self.assertIs(self.window.session, session)
        self.assertEqual(session.segments, ((72, 220),))
        self.device.assert_not_called()

    def test_short_session_disables_playback_and_recovers(self):
        self.window.audio_data = np.zeros(3519)
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertFalse(d.output.isEnabled() or d.original.isEnabled() or d.clean.isEnabled())
        self.assertEqual(d.figure.axes, [])
        self.assertIsNone(d.y)
        d.source.setCurrentIndex(4)
        d.noise.setCurrentIndex(1)
        d.level.setCurrentIndex(2)
        self.assertTrue(d.output.isEnabled() and d.method.isEnabled())
        self.assertEqual(d.method.currentData(), "kalman")
        self.device.assert_not_called()
