"""Regression tests for PCM decoding and recording replacement."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.io.wavfile import write

import audio_io
from audio_io import AudioIOError
from dataset_tools import load_audio_for_app
import speech_recognition_app as app


class OptionalAudioBackendTests(unittest.TestCase):
    def test_headless_backend_is_unavailable_without_crashing_app(self):
        with patch.object(audio_io, "import_module", side_effect=Exception("audio server unavailable")):
            self.assertFalse(audio_io.is_available())
            with self.assertRaisesRegex(AudioIOError, "audio server unavailable"):
                audio_io.record_audio(8000, 1)

    def test_recording_uses_backend_on_demand(self):
        backend = Mock()
        backend.rec.return_value = np.array([[.25], [.5]])
        with patch.object(audio_io, "import_module", return_value=backend) as load:
            np.testing.assert_array_equal(audio_io.record_audio(8000, 1), [.25, .5])
        load.assert_called_once_with("sounddevice")
        backend.wait.assert_called_once_with()


class AudioInputContractTests(unittest.TestCase):
    def decode(self, pcm):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.wav"
            write(path, 8000, pcm)
            return load_audio_for_app(str(path), 8000)

    def test_integer_stereo_decodes_at_native_scale_before_downmix(self):
        pcm = np.array([[32767, 32767], [-32768, -32768], [16384, 0]], dtype=np.int16)
        np.testing.assert_allclose(self.decode(pcm), [32767 / 32768, -1, .25])

    def test_unsigned_pcm_silence_has_no_dc_offset(self):
        pcm = np.array([0, 128, 255], dtype=np.uint8)
        np.testing.assert_allclose(self.decode(pcm), [-1, 0, 127 / 128])

    def test_nonfinite_float_wav_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.decode(np.array([0, np.nan], dtype=np.float32))


class RecordingReplacementTests(unittest.TestCase):
    def setUp(self):
        self.ui = Mock()
        self.ui.fs = 8000
        self.ui.record_duration = 1
        self.original = np.ones(8000)
        self.ui.audio_data = self.original
        self.ui.segments = [(200, 1600)]
        self.ui.lpc_synth_audio = np.ones(800)

    def test_valid_recording_invalidates_segments_and_synthesis(self):
        with patch.object(app, "is_available", return_value=True), patch.object(
            app, "record_audio", return_value=np.zeros(8000)
        ):
            app.SpeechRecognitionApp.record_audio(self.ui)
        self.assertFalse(np.any(self.ui.audio_data))
        self.assertEqual(self.ui.segments, [])
        self.assertEqual(self.ui.lpc_synth_audio.size, 0)

    def test_failed_or_nonfinite_recording_preserves_old_audio_and_boundaries(self):
        for options in ({"side_effect": AudioIOError("input failed")}, {"return_value": np.array([np.nan])}):
            with self.subTest(options=options), patch.object(app, "is_available", return_value=True), patch.object(
                app, "record_audio", **options
            ), patch.object(app, "QMessageBox", create=True) as dialog:
                app.SpeechRecognitionApp.record_audio(self.ui)
                dialog.critical.assert_called_once()
                self.assertIs(self.ui.audio_data, self.original)
                self.assertEqual(self.ui.segments, [(200, 1600)])
