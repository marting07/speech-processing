"""6.2 desktop preview: no implicit capture, feedback or changes to 6.1."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab import spectral_subtraction as ss, wiener
from speech_processing.app.wiener_dialog import WienerDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class WienerDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.window.findChild(WienerDialog)
        if dialog is not None:
            dialog.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        self.assertEqual(menu.actions()[0].text(), "Spectral subtraction...")
        next(a for a in menu.actions() if a.text().startswith("Wiener")).trigger()
        self.app.processEvents()
        dialog = self.window.findChild(WienerDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_same_calibration_cached_methods_and_shared_playback(self):
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        with patch.object(wiener, "enhance", wraps=wiener.enhance) as run, \
                patch.object(ss, "subtract", wraps=ss.subtract) as subtract:
            d = self.open_dialog()
            stream.stop.assert_called_once()
            self.assertEqual(self.window.mode_stack.currentIndex(), 1)
            self.assertIsNone(self.window.session)
            self.assertEqual(d.method.currentData(), "wiener")
            self.assertEqual(d.method.count(), 3)
            self.device.assert_not_called()
            gain = d.gain
            backend = self.device.return_value
            for index in range(3):
                d.method.setCurrentIndex(index)
                self.assertIs(d.y, d.results[d.method.currentData()].samples)
                self.assertEqual(d.gain, gain)
                self.assertIn("Voice error", d.metrics.text())
                self.assertIn("SNR change", d.metrics.text())
                d.output.click()
                args, kwargs = backend.play.call_args
                self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
                np.testing.assert_array_equal(args[0], gain*d.y)
            run.assert_called_once()
            self.assertEqual(subtract.call_count, 2)
            for call in subtract.call_args_list:
                self.assertIs(run.call_args.args[0], call.args[0])
                self.assertIs(run.call_args.args[1], call.args[1])
            d.source.setCurrentIndex(2)
            self.assertEqual(backend.stop.call_count, 3)
            d.output.click()
            d.reject()
            self.assertEqual(backend.stop.call_count, 4)

    def test_copy_calibration_and_unknown_snr(self):
        self.window.audio_data = np.r_[np.zeros(3200), np.cos(.09*np.arange(16500))]
        self.window.segments = [(90, 340)]
        session = self.window.session
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertFalse(d.clean.isEnabled())
        self.assertIn("unknown", d.metrics.text())
        self.assertNotIn("Voice error", d.metrics.text())
        self.assertFalse(np.shares_memory(d.x, session.samples))
        np.testing.assert_array_equal(d.x, session.samples[3200:19200])
        np.testing.assert_allclose(d.y, d.x, atol=1e-12)
        self.assertIs(self.window.session, session)
        self.assertEqual(session.segments, ((90, 340),))
        self.device.assert_not_called()

    def test_short_session_does_not_replay_stale_audio(self):
        self.window.audio_data = np.zeros(3519)
        d = self.open_dialog()
        d.source.setCurrentIndex(5)
        self.assertFalse(d.output.isEnabled() or d.clean.isEnabled() or d.original.isEnabled())
        self.assertEqual(d.figure.axes, [])
        self.assertIsNone(d.y)
        d.source.setCurrentIndex(4)
        d.noise.setCurrentIndex(1)
        d.level.setCurrentIndex(2)
        self.assertTrue(d.output.isEnabled() and d.method.isEnabled())
        self.assertEqual(d.method.count(), 3)
        self.assertEqual(d.method.currentData(), "wiener")
        self.device.assert_not_called()
