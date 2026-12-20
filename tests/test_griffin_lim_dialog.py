"""5.6 workspace isolation, iteration selection and mock playback."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab import cepstral, griffin_lim as gl
from speech_processing.app.griffin_lim_dialog import GriffinLimDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class PhaseDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.w = SpeechRecognitionApp()
        self.addCleanup(self.close_window)
        menu = next(a.menu() for a in self.w.menuBar().actions() if a.text() == "Synthesis")
        self.assertEqual(menu.actions()[0].text(), "Cepstral synthesis...")
        self.action = next(a for a in menu.actions() if a.text().startswith("Griffin-Lim"))
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))

    def close_window(self):
        self.app.processEvents()
        dialog = self.w.findChild(GriffinLimDialog)
        if dialog is not None:
            dialog.close()
        self.w.close()
        self.app.processEvents()

    def open_dialog(self):
        self.action.trigger()
        self.app.processEvents()
        dialog = self.w.findChild(GriffinLimDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_demo_is_offline_and_reuses_recovery_across_all_nine_outputs(self):
        self.w._switch_to_kalman()
        stream = self.w.rt_stream = Mock()
        self.w.rt_running = True
        with patch.object(gl, "recover", wraps=gl.recover) as recover:
            d = self.open_dialog()
            self.assertEqual(d.method.currentData(), 32)
            self.assertEqual(d.source.count(), 5)
            self.assertEqual(d.method.count(), 9)
            for i in range(9):
                d.method.setCurrentIndex(i)
                key = d.method.currentData()
                self.assertIs(d.y, d.outputs[key])
                self.assertEqual(d.figure.axes[0].get_ylim(), d.figure.axes[1].get_ylim())
                self.assertEqual(d.scores[key], gl.relative_error(gl.magnitude(d.x), gl.magnitude(d.y)))
            recover.assert_called_once()
        np.testing.assert_array_equal(d.outputs["synthetic"], cepstral.decode(cepstral.encode(d.x)))
        self.device.assert_not_called()
        stream.stop.assert_called_once()
        self.assertEqual(self.w.mode_stack.currentIndex(), 1)
        self.assertIsNone(self.w.session)

    def test_short_then_valid_segment_restores_controls_without_mutation(self):
        self.w.audio_data = np.sin(np.arange(17001)*.15)
        self.w.segments = [(20, 250), (320, 1253)]
        previous = self.w.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertEqual(len(d.x), 16000)
        self.assertIn("First 2 s", d.info.text())
        d.source.setCurrentIndex(6)
        self.assertEqual(d.figure.axes, [])
        self.assertIsNone(d.y)
        self.assertFalse(d.method.isEnabled())
        self.assertFalse(d.output.isEnabled())
        d.source.setCurrentIndex(7)
        self.assertTrue(d.method.isEnabled())
        self.assertTrue(d.metrics.isVisible())
        self.assertTrue(d.output.isEnabled())
        self.assertAlmostEqual(d.figure.axes[0].get_xlim()[0], .04)
        self.assertFalse(np.shares_memory(d.x, previous.samples))
        np.testing.assert_array_equal(d.x, previous.samples[320:1253])
        self.assertIs(self.w.session, previous)
        self.device.assert_not_called()

    def test_common_gain_and_stop_across_switches_and_close(self):
        self.w.audio_data = 1.4*np.cos(np.arange(880)*.15)
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        backend = self.device.return_value
        gain = d.gain
        self.assertLess(gain, 1)
        for i in (0, 5, 6):
            d.method.setCurrentIndex(i)
            for button, values in ((d.original, d.x), (d.output, d.y)):
                button.click()
                args, kwargs = backend.play.call_args
                self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
                np.testing.assert_array_equal(args[0], gain*values)
                self.assertLessEqual(np.max(abs(args[0])), .9500001)
        d.source.setCurrentIndex(1)
        self.assertEqual(backend.stop.call_count, 6)
        d.output.click()
        d.reject()
        self.assertEqual(backend.stop.call_count, 7)
