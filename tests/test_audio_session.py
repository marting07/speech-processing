"""IV.2: synthetic and temporary inputs only; no device, corpus or saved models."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from signal_lab.formants import analysis_audio
from signal_lab.sources import Audio, load_wav, save_wav
from speech_processing.app import window
from speech_processing.data.session import AudioSession


class SessionTests(unittest.TestCase):
    def test_source_ownership_and_independent_snapshots(self):
        samples = np.arange(401, dtype=np.float32)
        convert = Mock()
        session = AudioSession.capture(1, "Recording", samples, convert=convert)
        convert.assert_not_called()
        self.assertIs(session.samples, session.original)
        self.assertEqual(session.conversion, "identity")
        samples.fill(0)
        self.assertEqual(session.original[-1], 400)
        with self.assertRaises(ValueError):
            session.samples.setflags(write=True)
        copy, fs = session.snapshot()
        copy.fill(0)
        self.assertEqual(fs, 8000)
        self.assertEqual(session.samples[-1], 400)

    def test_boundaries_are_half_open_and_partition_the_native_grid(self):
        for rate in (8000, 16000, 22050, 44100, 48000):
            with self.subTest(rate=rate):
                x = np.arange(1003, dtype=float)
                source = AudioSession.capture(7, "WAV", x, rate, convert=analysis_audio)
                cuts = (0, 1, 17, 81, len(source.samples))
                session = source.with_segments(zip(cuts, cuts[1:]))
                self.assertEqual(source.segments, ())
                self.assertIs(session.samples, source.samples)
                self.assertEqual(session.revision, 7)
                for native, expected, fs in ((True, x, rate), (False, source.samples, 8000)):
                    parts = []
                    for i, (a, b) in enumerate(session.segments):
                        part, actual = session.snapshot(i, native=native)
                        self.assertEqual(actual, fs)
                        stamps = np.arange(len(expected))*8000
                        np.testing.assert_array_equal(part, expected[(a*fs <= stamps) & (stamps < b*fs)])
                        parts.append(part)
                    np.testing.assert_array_equal(np.concatenate(parts), expected)

    def test_preserve_frozen_resampler_tail_but_never_extend_native_audio(self):
        samples = np.sin(np.arange(8001)*.2)
        reference = analysis_audio(samples, 8001)
        session = AudioSession.capture(1, "WAV", samples, 8001, convert=analysis_audio)
        np.testing.assert_array_equal(session.samples, reference)
        whole = session.with_segments([(0, len(reference))])
        np.testing.assert_array_equal(whole.snapshot(0, native=True)[0], samples)

    def test_reject_invalid_inputs_conversion_and_intervals(self):
        for x in ([], [[1.]], [np.nan], [np.inf], [1j]):
            with self.assertRaises(ValueError):
                AudioSession.capture(1, "WAV", x)
        for rate in (0, 7999, 48001, 8000.5):
            with self.assertRaises(ValueError):
                AudioSession.capture(1, "WAV", [1.], rate)
        with self.assertRaises(ValueError):
            AudioSession.capture(1, "WAV", np.ones(800), 16000, convert=lambda x, fs: x)
        session = AudioSession.capture(1, "Recording", np.ones(80))
        for invalid in ([(-1, 1)], [(1, 1)], [(0, 81)], [(0, 40), (39, 50)], [(3.2, 5)]):
            with self.assertRaises((TypeError, ValueError)):
                session.with_segments(invalid)
        with self.assertRaises(IndexError):
            session.snapshot(-1)


class DesktopSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = window.QApplication.instance() or window.QApplication([])

    def setUp(self):
        self.w = window.SpeechRecognitionApp()
        self.addCleanup(self.close_window)
        self.ui = self.w.workspace
        self.w.resize(800, 600)
        self.w.show()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"synthetic.wav"
        self.w.dictionary_file = str(Path(self.tmp.name)/"unused.json")

    def close_window(self):
        # Finish scheduled canvas draws while the corresponding Qt objects exist.
        self.app.processEvents()
        self.w.close()
        self.app.processEvents()

    def switch(self, index):
        self.ui.activate(index)
        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(self.w.width(), 800)
        self.assertEqual(self.ui.picker.currentIndex(), index)

    def open_source(self, rate=44100):
        t = np.arange(rate//4)/rate
        save_wav(self.path, Audio(.5*np.sin(2*np.pi*192*t), rate, "test"))
        with patch.object(window.QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(self.path), "")):
            self.w.open_wav()
        self.w.segments = [(13, 1001), (1001, 1800)]
        return self.w.session

    def test_native_source_and_single_conversion_across_all_modes(self):
        self.switch(5)
        self.assertFalse(self.ui.snapshots.isVisible())
        self.switch(0)
        with patch("signal_lab.formants.analysis_audio", wraps=analysis_audio) as convert:
            session = self.open_source()
            self.assertEqual((session.revision, session.native_fs, session.fs), (1, 44100, 8000))
            self.assertEqual(session.conversion, "windowed sinc")
            np.testing.assert_array_equal(session.original, load_wav(self.path).samples)
            np.testing.assert_array_equal(self.w.audio_data, analysis_audio(session.original, 44100))
            for index in (4, 3, 1, 2, 5, 7, 8, 9, 6, 0):
                self.switch(index)
                self.assertIs(self.w.session, session)
                self.assertEqual(self.ui.snapshots.isVisible(), index in (5, 7, 8, 9))
                if index in (5, 7, 8, 9):
                    self.assertGreaterEqual(self.ui.copy_audio.width(), self.ui.copy_audio.minimumSizeHint().width())
            convert.assert_called_once()
        self.assertFalse(Path(self.w.dictionary_file).exists())

    def test_explicit_copies_survive_replacement_and_keep_lab_state_local(self):
        session = self.open_source()
        self.switch(5)
        lab = self.w.signal_lab
        initial = lab.audio
        self.ui.region.setCurrentIndex(1)
        self.ui.rate.setCurrentIndex(1)
        self.assertIs(lab.audio, initial)
        self.ui.copy_audio.click()
        snapshot = lab.audio
        expected, rate = session.snapshot(0, native=True)
        self.assertEqual(snapshot.fs, rate)
        np.testing.assert_array_equal(snapshot.samples, expected)
        self.assertFalse(np.shares_memory(snapshot.samples, session.original))
        self.assertIsNone(lab.reference)
        self.assertIsNone(lab.tract)
        self.switch(7)
        self.ui.copy_audio.click()
        self.assertEqual(self.w.lpc_lab.source.fs, rate)
        np.testing.assert_array_equal(self.w.lpc_lab.source.samples, expected)
        self.switch(8)
        self.ui.copy_audio.click()
        self.assertEqual(self.w.glottal_lab.fs, rate)
        self.assertEqual(len(self.w.glottal_lab.packet.residual), len(expected))
        self.switch(9)
        self.assertFalse(self.ui.rate.isEnabled())
        self.ui.copy_audio.click()
        np.testing.assert_array_equal(self.w.vocoder_lab.tracks[0], session.samples[13:1001])
        self.switch(5)
        self.assertTrue(self.ui.rate.currentData())
        self.switch(0)
        self.w.load_example()
        self.assertEqual(self.w.session.revision, 2)
        self.assertEqual(self.ui.region.count(), 1)
        self.switch(5)
        self.assertIs(lab.audio, snapshot)
        self.assertIn("Session 1", lab.title.text())
        self.ui.copy_audio.click()
        self.assertIn("Session 2", lab.title.text())
        np.testing.assert_array_equal(lab.audio.samples, self.w.audio_data)
        lab.regenerate()
        self.assertEqual(self.w.session.revision, 2)
        self.assertEqual(self.w.session.source, "Synthetic example")

    def test_cancel_and_conversion_failure_preserve_session_and_results(self):
        session = self.open_source(16000)
        self.w.lpc_synth_audio = output = np.ones(80)
        self.ui.region.setCurrentIndex(2)
        with patch.object(window.QtWidgets.QFileDialog, "getOpenFileName",
                          side_effect=[("", ""), (str(self.path), "")]), \
                patch("signal_lab.formants.analysis_audio", side_effect=ValueError("conversion")), \
                patch.object(window.QMessageBox, "warning") as warning:
            self.w.open_wav()
            self.w.open_wav()
            warning.assert_called_once()
        self.assertIs(self.w.session, session)
        self.assertIs(self.w.lpc_synth_audio, output)
        self.assertEqual(self.ui.region.currentIndex(), 2)
        with self.assertRaises(ValueError):
            self.w.segments = [(0, 999999)]
        self.assertIs(self.w.session, session)

    def test_recording_replaces_only_input_dependent_state(self):
        w = self.w
        w.load_example()
        w.segment_audio()
        w.lpc_synth_audio = np.ones(20)
        model, bundle, manager = object(), {}, object()
        w.ann_model, w.hmm_persist_bundle, w.prox_index_manager = model, bundle, manager
        w.ann_status_label.setText("Loaded model")
        w.hmm_p_status_label.setText("Prediction")
        w.hmm_p_status_label.setProperty("queryResult", "Prediction")
        source = np.ones(2400, dtype=np.float32)
        with patch.object(window, "is_available", return_value=True), \
                patch.object(window, "record_audio", return_value=source):
            w.record_audio()
        source.fill(0)
        self.assertEqual(w.session.revision, 2)
        self.assertEqual(w.session.source, "Recording")
        self.assertIs(w.audio_data, w.session.samples)
        self.assertFalse(w.audio_data.flags.writeable)
        np.testing.assert_array_equal(w.audio_data, np.ones(2400))
        self.assertFalse(w.segments)
        self.assertFalse(w.lpc_synth_audio.size)
        self.assertIs(w.ann_model, model)
        self.assertIs(w.hmm_persist_bundle, bundle)
        self.assertIs(w.prox_index_manager, manager)
        self.assertEqual(w.ann_status_label.text(), "Loaded model")
        self.assertNotIn("Prediction", w.hmm_p_status_label.text())
        w.segments = [(0, 400)]
        w.lpc_synth_audio = np.ones(10)
        w.clear_segments()
        self.assertFalse(w.lpc_synth_audio.size)
        self.assertEqual(w.session.revision, 2)
