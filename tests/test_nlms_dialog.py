"""6.4: same mixture and gain for LMS, NLMS and both auxiliary channels."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab.lms import LMS
from signal_lab.nlms import NLMS
from speech_processing.app.nlms_dialog import NLMSDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class NLMSDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.window.findChild(NLMSDialog)
        if dialog is not None:
            dialog.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        self.assertTrue(any(a.text().startswith("LMS") for a in menu.actions()))
        next(a for a in menu.actions() if a.text().startswith("NLMS")).trigger()
        self.app.processEvents()
        dialog = self.window.findChild(NLMSDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_synthetic_only_same_reference_and_fresh_filters(self):
        self.window.audio_data = np.zeros(4000)
        self.window.segments = [(120, 900)]
        session = self.window.session
        self.window._switch_to_kalman()
        stream = self.window.rt_stream = Mock()
        self.window.rt_running = True
        d = self.open_dialog()
        stream.stop.assert_called_once()
        d.resize(586, 495)
        d.vowel.setCurrentIndex(4)
        d.noise.setCurrentIndex(1)
        d.level.setCurrentIndex(2)
        pair = d.pair
        for i in (0, 1, 0):
            d.arm.setCurrentIndex(i)
            self.assertIs(pair, d.pair)
            aux = pair.auxiliary(d.arm.currentData())
            for model, response in ((LMS, d.result), (NLMS, d.candidate)):
                expected = model().process(pair.mixture, aux)
                np.testing.assert_array_equal(response.samples, expected.samples)
            self.assertEqual(d.figure.axes[0].get_ylim(), d.figure.axes[1].get_ylim())
            self.assertEqual(d.metrics.text().count("Voice error"), 2)
            lines = d.figure.axes[2].lines[-2:]
            self.assertEqual([line.get_label() for line in lines], ["LMS", "NLMS"])
            self.assertTrue(all(len(line.get_ydata()) == 8 for line in lines))
        self.assertIs(session, self.window.session)
        self.assertEqual(session.segments, ((120, 900),))
        self.assertEqual(self.window.mode_stack.currentIndex(), 1)
        self.device.assert_not_called()

    def test_playback_uses_selected_arm_and_one_gain(self):
        d = self.open_dialog()
        backend = self.device.return_value
        gain = d.gain
        for i in (0, 1):
            d.arm.setCurrentIndex(i)
            self.assertEqual(gain, d.gain)
            for button, wave in ((d.clean, d.pair.clean), (d.mixture, d.pair.mixture),
                                 (d.output, d.result.samples), (d.normalized, d.candidate.samples)):
                button.click()
                args, kwargs = backend.play.call_args
                self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
                np.testing.assert_array_equal(args[0], gain*wave)
                self.assertLessEqual(max(abs(args[0])), .9500001)
        d.reject()
        self.assertEqual(backend.stop.call_count, 8)
