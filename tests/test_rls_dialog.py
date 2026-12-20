"""RLS comparison on identical synthetic inputs, without physical devices."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab.lms import LMS
from signal_lab.nlms import NLMS
from signal_lab.rls import RLS
from speech_processing.app.rls_dialog import RLSDialog
from speech_processing.app.window import QApplication, SpeechRecognitionApp


class RLSDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.device = self.enterContext(patch("speech_processing.data.audio._sounddevice"))
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.app.processEvents()
        dialog = self.window.findChild(RLSDialog)
        if dialog is not None:
            dialog.close()
        self.window.close()
        self.app.processEvents()

    def open_dialog(self):
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "Enhancement")
        self.assertTrue(any(a.text().startswith("NLMS") for a in menu.actions()))
        next(a for a in menu.actions() if a.text().startswith("RLS")).trigger()
        self.app.processEvents()
        dialog = self.window.findChild(RLSDialog)
        self.assertTrue(dialog.isVisible())
        return dialog

    def test_pair_and_session_stay_fixed_on_reference_switch(self):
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
            for index, method in enumerate((LMS, NLMS, RLS)):
                expected = method().process(pair.mixture, aux)
                np.testing.assert_array_equal(d.selected[method].samples, expected.samples)
                self.assertEqual(d.figure.axes[index].get_ylim(), d.figure.axes[0].get_ylim())
            self.assertEqual(d.metrics.text().count("Voice error"), 3)
            lines = d.figure.axes[-1].lines[-3:]
            self.assertEqual([line.get_label() for line in lines], ["LMS", "NLMS", "RLS"])
            self.assertTrue(all(len(line.get_ydata()) == 8 for line in lines))
        self.assertIs(session, self.window.session)
        self.assertEqual(session.segments, ((120, 900),))
        self.assertEqual(self.window.mode_stack.currentIndex(), 1)
        self.device.assert_not_called()

    def test_playback_buttons_and_shared_gain(self):
        d = self.open_dialog()
        backend = self.device.return_value
        gain = d.gain
        for i in (0, 1):
            d.arm.setCurrentIndex(i)
            self.assertEqual(gain, d.gain)
            for button, wave in ((d.clean, d.pair.clean), (d.mixture, d.pair.mixture),
                                 (d.play_lms, d.selected[LMS].samples),
                                 (d.play_nlms, d.selected[NLMS].samples),
                                 (d.output, d.selected[RLS].samples)):
                button.click()
                args, kwargs = backend.play.call_args
                self.assertEqual(kwargs, dict(samplerate=8000, blocking=False))
                np.testing.assert_array_equal(args[0], gain*wave)
                self.assertLessEqual(max(abs(args[0])), .9500001)
        d.reject()
        self.assertEqual(backend.stop.call_count, 10)
