"""No hardware, recording writes or implicit recognition changes in 6.1."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.app.subtraction_dialog import SubtractionDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class SubtractionDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.window.findChild(SubtractionDialog)
        if dialog is not None:
            dialog.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        menu.actions()[0].trigger()
        self.app.processEvents()
        dialog = self.window.findChild(SubtractionDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_demo_and_playback(self):
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        d = self.open_dialog()
        stream.stop.assert_called_once()
        self.assertEqual(self.window.mode_stack.currentIndex(), 1)
        self.assertIsNone(self.window.session)
        d.resize(586, 495)
        d.noise.setCurrentIndex(1)
        d.level.setCurrentIndex(2)
        self.assertEqual(d.source.count(), 5)
        self.assertIn("SNR change", d.metrics.text())
        self.assertEqual(d.figure.axes[0].get_ylim(), d.figure.axes[1].get_ylim())
        self.assertEqual(d.figure.axes[2].images[0].get_clim(), (-20, 0))
        self.device.assert_not_called()
        gain = d.gain
        backend = self.device.return_value
        for button, wave in ((d.clean, d.reference), (d.original, d.x), (d.output, d.y)):
            button.click()
            args, kwargs = backend.play.call_args
            self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
            np.testing.assert_array_equal(args[0], wave*gain)
        d.method.setCurrentIndex(0)
        self.assertEqual(backend.stop.call_count, 3)
        self.assertEqual(gain, d.gain)
        self.assertIs(d.y, d.results["magnitude"].samples)
        d.output.click()
        d.reject()
        self.assertEqual(backend.stop.call_count, 4)

    def test_session_excludes_calibration_and_never_reports_reference_scores(self):
        self.window.audio_data = np.r_[np.zeros(3200), np.sin(.11*np.arange(17281))]
        self.window.segments = [(10, 301)]
        session = self.window.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertFalse(d.clean.isEnabled())
        self.assertIn("unknown", d.metrics.text())
        self.assertTrue(all(c.isHidden() for c in d.synthetic_controls))
        self.assertFalse(np.shares_memory(d.x, session.samples))
        np.testing.assert_array_equal(d.x, session.samples[3200:19200])
        np.testing.assert_allclose(d.y, d.x, atol=1e-12)
        self.assertIs(session, self.window.session)
        self.assertEqual(session.segments, ((10, 301),))
        self.device.assert_not_called()

    def test_short_recording_clears_then_recovers(self):
        self.window.audio_data = np.zeros(3519)
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertIsNone(d.y)
        self.assertFalse(d.output.isEnabled() or d.method.isEnabled())
        self.assertEqual(d.figure.axes, [])
        d.source.setCurrentIndex(2)
        self.assertTrue(d.output.isEnabled() and d.clean.isEnabled())
        self.assertTrue(all(c.isVisible() for c in d.synthetic_controls))
        self.device.assert_not_called()
