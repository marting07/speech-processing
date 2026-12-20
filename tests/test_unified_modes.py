"""Exercise the shared Mode menu without recording, playback or training."""

import os
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speech_recognition_app import QApplication, SpeechRecognitionApp


class UnifiedModesTest(unittest.TestCase):
    @patch("audio_io._sounddevice")
    def test_lab_round_trips_keep_recognition_state_and_stop_live_tracking(self, device):
        self.qt_app = QApplication.instance() or QApplication([])
        window = SpeechRecognitionApp()
        self.addCleanup(window.close)
        # LIFO: let the five lazy pages finish queued draws before Qt deletes their canvases.
        self.addCleanup(self.qt_app.processEvents)
        stack = window.mode_stack
        original = ("Speech Recognition", "Kalman Speech Following",
                    "Indexed Proximity Recognition", "ANN Recognition",
                    "HMM Persisted Recognition")
        labs = {
            "LPC Vocoder": "vocoder_lab",
            "Glottal Excitation": "glottal_lab",
            "LPC Analysis and Synthesis": "lpc_lab",
            "Formant validation 4.12": "formant_results",
            "Signal Laboratory": "signal_lab",
        }
        menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Mode")
        actions = {a.text(): a for a in menu.actions()}
        self.assertEqual(stack.count(), len(original))
        samples = np.sin(2 * np.pi * 220 * np.arange(window.fs) / window.fs)
        window.audio_data = samples.copy()
        window.segments = [(80, 1600)]

        # Visit in reverse menu order to catch assumptions about lazy page indices.
        for title, attr in labs.items():
            with self.subTest(mode=title):
                self.assertIsNone(getattr(window, attr))
                actions["Kalman Speech Following"].trigger()
                window.rt_running = True
                actions[title].trigger()
                self.assertFalse(window.rt_running)
                page = getattr(window, attr)
                self.assertIsNotNone(page)
                self.assertIs(stack.currentWidget(), page)
                actions["Speech Recognition"].trigger()
                actions[title].trigger()
                self.assertIs(stack.currentWidget(), page)

        self.assertEqual(stack.count(), len(original) + len(labs))
        for index, title in reversed(list(enumerate(original))):
            actions[title].trigger()
            self.assertEqual(stack.currentIndex(), index, title)
        np.testing.assert_array_equal(window.audio_data, samples)
        self.assertEqual(window.segments, [(80, 1600)])
        device.assert_not_called()
