"""5.7: preview and playback must never modify the shared source."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.app.psola_dialog import PsolaDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class PsolaDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.w = SpeechRecognitionApp()
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.w.findChild(PsolaDialog)
        if dialog is not None:
            dialog.close()
        self.w.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.w.menuBar().actions() if a.text() == "Synthesis")
        next(a for a in menu.actions() if a.text().startswith("PSOLA")).trigger()
        self.app.processEvents()
        d = self.w.findChild(PsolaDialog)
        self.assertTrue(d.isVisible())
        return d

    def test_offline_demo_stops_capture_and_keeps_active_mode(self):
        self.w._switch_to_kalman()
        stream = self.w.rt_stream = Mock()
        self.w.rt_running = True
        d = self.open_dialog()
        self.assertEqual(d.source.count(), 5)
        for index in range(5):
            d.source.setCurrentIndex(index)
            np.testing.assert_allclose(d.x, d.y, atol=1e-12)
        d.pitch.setValue(1.25)
        self.assertEqual(len(d.y), len(d.x))
        self.assertGreater(np.max(abs(d.x-d.y)), .01)
        d.duration.setValue(.8)
        self.assertEqual(len(d.y), round(len(d.x)*.8))
        top, bottom = d.figure.axes
        self.assertEqual(top.get_xlim(), bottom.get_xlim())
        self.assertEqual(top.get_ylim(), bottom.get_ylim())
        d.reset()
        np.testing.assert_allclose(d.x, d.y, atol=1e-12)
        self.device.assert_not_called()
        stream.stop.assert_called_once()
        self.assertEqual(self.w.mode_stack.currentIndex(), 1)
        self.assertIsNone(self.w.session)

    def test_bounded_copy_short_segment_and_silence(self):
        self.w.audio_data = np.zeros(17001)
        self.w.segments = [(10, 250), (300, 1283)]
        session = self.w.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertEqual(len(d.x), 16000)
        self.assertIn("First 2 s", d.info.text())
        d.source.setCurrentIndex(6)
        self.assertFalse(d.output.isEnabled() or d.original.isEnabled())
        self.assertIsNone(d.y)
        self.assertEqual(d.figure.axes, [])
        d.source.setCurrentIndex(7)
        self.assertTrue(d.output.isEnabled() and d.original.isEnabled())
        self.assertIn("No voiced marks", d.metrics.text())
        self.assertFalse(np.shares_memory(d.x, session.samples))
        np.testing.assert_array_equal(d.x, session.samples[300:1283])
        self.assertIs(session, self.w.session)
        self.device.assert_not_called()

    def test_common_gain_and_playback_lifetime(self):
        self.w.audio_data = 1.5*np.cos(.17*np.arange(843))
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        d.duration.setValue(1.25)
        backend = self.device.return_value
        self.assertLess(d.gain, 1.)
        for button, wave in ((d.original, d.x), (d.output, d.y)):
            button.click()
            args, kwargs = backend.play.call_args
            self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
            np.testing.assert_array_equal(args[0], wave*d.gain)
            self.assertLessEqual(max(abs(args[0])), .9500001)
        d.pitch.setValue(.8)
        self.assertEqual(backend.stop.call_count, 2)
        d.output.click()
        d.source.setCurrentIndex(2)
        self.assertEqual(backend.stop.call_count, 3)
        d.original.click()
        d.reject()
        self.assertEqual(backend.stop.call_count, 4)
