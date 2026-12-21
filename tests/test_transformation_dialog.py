"""Opt-in transformation, common scale and explicit session snapshots."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab import psola
from speech_processing.app.transformation_dialog import TransformationDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class TransformationDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        d = self.window.findChild(TransformationDialog)
        if d is not None:
            d.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Synthesis")
        next(a for a in menu.actions() if a.text() == "Voice transformation...").trigger()
        self.app.processEvents()
        d = self.window.findChild(TransformationDialog)
        self.assertTrue(d.isVisible())
        return d

    def test_independent_controls_and_reset(self):
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        d = self.open_dialog()
        stream.stop.assert_called_once()
        self.assertEqual(self.window.mode_stack.currentIndex(), 1)
        d.resize(586, 495)
        d.pitch.setValue(.8)
        d.duration.setValue(1.25)
        d.formants.setValue(.9)
        self.assertIn("F3", d.info.text())
        self.assertEqual(len(d.y), round(len(d.x)*1.25))
        np.testing.assert_array_equal(d.baseline, psola.transform(d.x, pitch=.8, duration=1.25).samples)
        self.assertGreater(np.max(abs(d.y-d.baseline)), .01)
        top, middle, spectrum = d.figure.axes
        self.assertEqual(top.get_ylim(), middle.get_ylim())
        self.assertEqual(top.get_xlim(), middle.get_xlim())
        self.assertEqual(len(spectrum.lines), 2)
        d.reset()
        self.assertTrue(all(c.value() == 1 for c in (d.pitch, d.duration, d.formants)))
        np.testing.assert_allclose(d.x, d.y, atol=1e-12)
        self.device.assert_not_called()

    def test_snapshot_short_segment_and_no_marks(self):
        self.window.audio_data = np.zeros(17001)
        self.window.segments = [(20, 150), (400, 1510)]
        session = self.window.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertEqual(len(d.x), 16000)
        self.assertFalse(np.shares_memory(d.x, session.samples))
        d.source.setCurrentIndex(6)
        self.assertIsNone(d.baseline)
        self.assertIsNone(d.y)
        self.assertFalse(d.original.isEnabled() or d.output.isEnabled() or d.reference.isEnabled())
        self.assertEqual(d.figure.axes, [])
        d.source.setCurrentIndex(7)
        d.formants.setValue(1.1)
        self.assertIn("duration only", d.metrics.text())
        np.testing.assert_array_equal(d.y, np.zeros(1110))
        self.assertIs(session, self.window.session)
        self.assertEqual(session.segments, ((20, 150), (400, 1510)))
        self.device.assert_not_called()

    def test_matching_playback_gain_and_stop(self):
        d = self.open_dialog()
        d.formants.setValue(1.1)
        backend = self.device.return_value
        for button, wave in ((d.original, d.x), (d.reference, d.baseline), (d.output, d.y)):
            button.click()
            args, kwargs = backend.play.call_args
            np.testing.assert_array_equal(args[0], wave*d.gain)
            self.assertLessEqual(np.max(abs(args[0])), .95000001)
            self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
        d.formants.setValue(.9)
        self.assertEqual(backend.stop.call_count, 3)
        d.reference.click()
        d.reject()
        self.assertEqual(backend.stop.call_count, 4)
