"""6.3: offline demo must never treat a recording as a noise reference."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.app.lms_dialog import LMSDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class LMSDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.window.findChild(LMSDialog)
        if dialog is not None:
            dialog.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        next(a for a in menu.actions() if a.text().startswith("LMS")).trigger()
        self.app.processEvents()
        dialog = self.window.findChild(LMSDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_synthetic_demo_stops_capture_and_preserves_session(self):
        self.window.audio_data = np.zeros(4000)
        self.window.segments = [(120, 900)]
        session = self.window.session
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        d = self.open_dialog()
        stream.stop.assert_called_once()
        self.assertEqual(self.window.mode_stack.currentIndex(), 1)
        d.resize(586, 495)
        d.vowel.setCurrentIndex(4)
        d.noise.setCurrentIndex(1)
        d.level.setCurrentIndex(2)
        self.assertIs(session, self.window.session)
        self.assertEqual(session.segments, ((120, 900),))
        self.assertEqual(d.vowel.count(), 5)
        self.assertEqual(d.figure.axes[0].get_ylim(), d.figure.axes[1].get_ylim())
        self.assertEqual(len(d.figure.axes[-1].lines[-1].get_ydata()), 8)
        self.assertIn("Voice error", d.metrics.text())
        self.device.assert_not_called()

    def test_fixed_mixture_scale_and_mock_playback(self):
        d = self.open_dialog()
        pair, gain = d.pair, d.gain
        backend = self.device.return_value
        self.assertEqual(d.arm.currentData(), "synchronous")
        d.output.click()
        d.arm.setCurrentIndex(1)
        self.assertEqual(backend.stop.call_count, 1)
        self.assertIs(pair, d.pair)
        self.assertEqual(gain, d.gain)
        self.assertIs(d.result, d.results["independent"])
        self.assertIn("Negative control", d.info.text())
        for button, wave in ((d.clean, pair.clean), (d.mixture, pair.mixture),
                             (d.output, d.result.samples)):
            button.click()
            args, kwargs = backend.play.call_args
            self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
            np.testing.assert_array_equal(args[0], gain*wave)
            self.assertLessEqual(max(abs(args[0])), .9500001)
        d.reject()
        self.assertEqual(backend.stop.call_count, 4)
