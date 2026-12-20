"""IV.4: compare the opt-in desktop profile with unmodified laboratory calls."""
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab import controlled_speech, formant_tracking, robust_pitch, vocoder
from signal_lab.formants import analysis_audio
from speech_processing.data.session import AudioSession
from speech_processing.voice import preview


class ProfileTests(unittest.TestCase):
    def test_reference_profiles_on_five_vowels_and_both_onsets(self):
        for vowel in "aeiou":
            for onset, hz in (("burst", 115), ("frication", 205)):
                with self.subTest(vowel=vowel, onset=onset):
                    condition = controlled_speech.Condition(vowel, onset, 1., hz, 1., 0)
                    wave = controlled_speech.synthesize(condition, 44001)
                    x = .8 * wave / np.max(abs(wave))
                    session = AudioSession.capture(9, "Synthetic", x)
                    result = preview(session)
                    pitch = robust_pitch.track_robust(x, 8000)
                    formants = formant_tracking.track(x, 8000)
                    packet = vocoder.encode(x)
                    synthesis = vocoder.decode(packet)
                    same = np.testing.assert_array_equal
                    same(result.pitch.centers, pitch.centers)
                    same(result.f0, pitch.estimates[robust_pitch.ESTIMATORS.index("Kalman")])
                    same(result.formants.times, formants.times)
                    same(result.formants.smoothed, formants.smoothed)
                    self.assertEqual(result.packet, packet)
                    same(result.parameters.hz, vocoder.unpack(packet).hz)
                    same(result.synthesis.excitation, synthesis.excitation)
                    same(result.synthesis.raw, synthesis.raw)
                    same(result.synthesis.output, synthesis.output)
                    same(session.samples, x)

    def test_working_copy_offset_no_second_conversion_or_tail_loss(self):
        source = np.sin(np.arange(6500) * .12).astype(np.float32)
        convert = Mock(wraps=analysis_audio)
        session = AudioSession.capture(4, "WAV", source, 16000, convert=convert)
        session = session.with_segments([(41, 1932)])
        result = preview(session, 0)
        convert.assert_called_once()
        self.assertEqual((result.revision, result.start, result.end, result.region_end),
                         (4, 41, 1932, 1932))
        self.assertFalse(np.shares_memory(result.samples, session.samples))
        self.assertFalse(result.samples.flags.writeable)
        np.testing.assert_array_equal(result.samples, session.samples[41:1932])
        self.assertEqual(result.packet, vocoder.encode(session.samples[41:1932]))
        self.assertEqual(len(result.synthesis.output), 1891)
        self.assertNotEqual(len(result.parameters.hz), len(result.f0))

    def test_limits_follow_vocoder_view_and_preserve_missing_estimates(self):
        session = AudioSession.capture(1, "Silence", np.zeros(17000))
        session = session.with_segments([(0, 319), (319, 639), (639, 17000)])
        with self.assertRaisesRegex(ValueError, "40 ms"):
            preview(session, 0)
        with self.assertRaises(IndexError):
            preview(session, -1)
        quiet = preview(session, 1)
        self.assertTrue(np.isnan(quiet.f0).all())
        self.assertTrue(np.isnan(quiet.formants.smoothed).all())
        np.testing.assert_array_equal(quiet.synthesis.output, np.zeros(320))
        clipped = preview(session, 2)
        self.assertEqual((clipped.start, clipped.end, clipped.region_end), (639, 16639, 17000))
        self.assertEqual(clipped.parameters.length, 16000)

    def test_adapter_runs_without_ui_devices_or_recognition(self):
        subprocess.run([sys.executable, "-B", "-c", """
import sys, numpy as np
from speech_processing.voice import preview, AudioSession
preview(AudioSession.capture(1, "Silence", np.zeros(320)))
blocked = {"PyQt6", "matplotlib", "sounddevice", "speech_processing.app",
           "speech_processing.recognition", "experiments", "scripts",
           "signal_lab.innovation_kalman", "signal_lab.consensus_variants",
           "signal_lab.robust_lpc", "signal_lab.vocoder_latent", "signal_lab.voicing_onset"}
if blocked.intersection(sys.modules):
    raise RuntimeError(sorted(blocked.intersection(sys.modules)))
"""], check=True)


class VoiceDialogTests(unittest.TestCase):
    def setUp(self):
        from speech_processing.app.window import QApplication, SpeechRecognitionApp

        self.app = QApplication.instance() or QApplication([])
        self.window = SpeechRecognitionApp()
        self.addCleanup(self.window.close)
        self.addCleanup(self.app.processEvents)
        self.assertFalse(self.window.voice_btn.isEnabled())
        self.window.audio_data = np.sin(np.arange(4103) * .13)
        self.window.segments = [(12, 141), (200, 2601)]

    def open_dialog(self):
        from speech_processing.app.voice_dialog import VoiceDialog

        self.window.voice_btn.click()
        self.app.processEvents()
        dialog = self.window.findChild(VoiceDialog)
        self.assertTrue(dialog.isVisible())
        self.addCleanup(dialog.close)
        return dialog

    @patch("speech_processing.data.audio._sounddevice")
    def test_selection_keeps_session_lab_and_legacy_synthesis_independent(self, device):
        w = self.window
        session = w.session
        previous = w.lpc_synth_audio = np.ones(5)
        dialog = self.open_dialog()
        dialog.region.setCurrentIndex(1)
        self.assertIsNone(dialog.result)
        self.assertEqual(dialog.figure.axes, [])
        self.assertFalse(dialog.output.isEnabled())
        self.assertFalse(dialog.original.isEnabled())
        self.assertIn("40 ms", dialog.interval.text())
        dialog.region.setCurrentIndex(2)
        self.assertTrue(dialog.output.isEnabled())
        axes = dialog.figure.axes
        self.assertEqual(len(axes), 4)
        self.assertEqual(axes[0].get_ylim(), axes[-1].get_ylim())
        for ax in axes:
            np.testing.assert_allclose(ax.get_xlim(), (200/8000, 2601/8000))
        np.testing.assert_array_equal(axes[1].lines[0].get_xdata(),
                                      200/8000 + dialog.result.pitch.centers)
        self.assertIs(w.session, session)
        self.assertIs(w.lpc_synth_audio, previous)
        self.assertEqual(w.mode_stack.count(), 5)
        self.assertEqual(w.workspace.region.currentIndex(), 0)
        device.assert_not_called()

    @patch("speech_processing.data.audio._sounddevice")
    def test_ab_gain_stop_on_change_and_close(self, device):
        dialog = self.open_dialog()
        backend = device.return_value
        result = dialog.result
        for button, wave in ((dialog.original, result.samples), (dialog.output, result.synthesis.output)):
            button.click()
            args, kwargs = backend.play.call_args
            np.testing.assert_array_equal(args[0], wave * dialog.gain)
            self.assertLessEqual(np.max(abs(args[0])), .9500001)
            self.assertEqual(kwargs, {"samplerate": 8000, "blocking": False})
        dialog.region.setCurrentIndex(2)
        self.assertEqual(backend.stop.call_count, 2)
        dialog.output.click()
        dialog.reject()
        self.assertEqual(backend.stop.call_count, 3)
