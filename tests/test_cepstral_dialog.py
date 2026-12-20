"""Drive the 5.5 comparison with synthetic samples and simulated playback."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_processing.app.cepstral_dialog import CepstralDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class CepstralDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.w = SpeechRecognitionApp()
        self.addCleanup(self.w.close)
        self.addCleanup(self.app.processEvents)
        menu = next(a.menu() for a in self.w.menuBar().actions() if a.text() == "Synthesis")
        self.action = menu.actions()[0]
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))

    def open_dialog(self):
        self.action.trigger()
        self.app.processEvents()
        dialog = self.w.findChild(CepstralDialog)
        self.assertTrue(dialog.isVisible())
        self.addCleanup(self.close_dialog)
        self.addCleanup(self.app.processEvents)
        return dialog

    def close_dialog(self):
        dialog = self.w.findChild(CepstralDialog)
        if dialog is not None:
            dialog.close()

    def test_synthetic_sources_no_device_or_session_and_no_mode_change(self):
        self.w._switch_to_kalman()
        stream = self.w.rt_stream = Mock()
        self.w.rt_running = True
        dialog = self.open_dialog()
        stream.stop.assert_called_once()
        self.assertEqual(dialog.source.count(), 5)
        for i in range(5):
            dialog.source.setCurrentIndex(i)
            self.assertEqual(len(dialog.x), len(dialog.y))
            self.assertEqual(dialog.tracks.packet[:4], b"CEP1")
        self.assertEqual(self.w.mode_stack.count(), 5)
        self.assertEqual(self.w.mode_stack.currentIndex(), 1)
        self.assertIsNone(self.w.session)
        self.device.assert_not_called()

    def test_intervals_and_method_switch_preserve_legacy_state(self):
        self.w.audio_data = np.sin(np.arange(18001)*.12)
        self.w.segments = [(17, 201), (317, 3255)]
        session = self.w.session
        old = self.w.lpc_synth_audio = np.ones(12)
        dialog = self.open_dialog()
        dialog.source.setCurrentIndex(5)
        self.assertEqual(len(dialog.x), 16000)
        self.assertIn("First 2 s", dialog.info.text())
        dialog.source.setCurrentIndex(6)
        self.assertFalse(dialog.output.isEnabled())
        self.assertFalse(dialog.original.isEnabled())
        self.assertEqual(dialog.figure.axes, [])
        dialog.source.setCurrentIndex(7)
        self.assertTrue(dialog.original.isEnabled())
        self.assertFalse(np.shares_memory(dialog.x, session.samples))
        np.testing.assert_array_equal(dialog.x, session.samples[317:3255])
        dialog.frame.setValue(dialog.frame.maximum())
        self.assertIn("padded", dialog.position.text())
        self.assertAlmostEqual(dialog.markers[0].get_xdata()[0], (317+37*80)/8000)
        packet = dialog.tracks.packet
        for method in (1, 2):
            dialog.method.setCurrentIndex(method)
            np.testing.assert_allclose(dialog.x, dialog.y, atol=1e-8)
            self.assertIs(packet, dialog.tracks.packet)
        self.assertIs(self.w.session, session)
        self.assertIs(self.w.lpc_synth_audio, old)
        self.device.assert_not_called()

    def test_shared_playback_gain_and_stop(self):
        self.w.audio_data = 1.2*np.sin(np.arange(801)*.16)
        dialog = self.open_dialog()
        dialog.source.setCurrentIndex(5)
        device = self.device.return_value
        self.assertLess(dialog.gain, 1)
        for i in range(3):
            dialog.method.setCurrentIndex(i)
            for button, samples in ((dialog.original, dialog.x), (dialog.output, dialog.y)):
                button.click()
                args, kwargs = device.play.call_args
                np.testing.assert_array_equal(args[0], samples*dialog.gain)
                self.assertLessEqual(np.max(abs(args[0])), .9500001)
                self.assertEqual(kwargs, {"samplerate": 8000, "blocking": False})
        dialog.source.setCurrentIndex(0)
        self.assertEqual(device.stop.call_count, 6)
        dialog.output.click()
        dialog.reject()
        self.assertEqual(device.stop.call_count, 7)
