"""5.4: standalone packets, voiced/noise controls, frozen references and UI."""
import csv
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from scripts import benchmark_vocoder as bench
from signal_lab import vocoder as v
from signal_lab.controlled_speech import stimuli
from signal_lab.sources import Audio, save_wav


class VocoderTests(unittest.TestCase):
    def test_packet_only_no_reference_or_residual(self):
        x = .6*np.sin(2*np.pi*125*np.arange(8000)/8000)
        data = v.encode(x)
        self.assertIsInstance(data, bytes)
        self.assertEqual(len(data), 8+100*14*8)
        self.assertEqual(struct.unpack_from("<4sI", data), (b"LPC1", 8000))
        expected = v.decode(data)
        x.fill(0)
        with patch.object(v, "analyze", side_effect=AssertionError), patch.object(
                v, "track_robust", side_effect=AssertionError):
            result = v.decode(bytes(bytearray(data)))
        np.testing.assert_array_equal(expected.output, result.output)
        self.assertGreater(np.max(abs(result.output)), .01)
        self.assertAlmostEqual(np.median(v.unpack(data).hz), 125, delta=2)

    def test_packet_guards(self):
        data = v.encode(np.ones(121)*.1)
        for bad in (b"", b"abc", data[:-1], data+b"0", b"XXXX"+data[4:],
                    b"LPC1"+bytes(4)+data[8:], bytearray(data)):
            with self.assertRaises(ValueError):
                v.decode(bad)
        for field, value in ((0, 1.), (11, -1.), (12, 10.), (12, 501.),
                             (13, -.01), (13, np.inf), (3, np.nan)):
            bad = bytearray(data)
            struct.pack_into("<d", bad, 8+8*field, value)
            with self.assertRaises(ValueError):
                v.decode(bytes(bad))
        bad = bytearray(v.encode(np.zeros(80)))
        struct.pack_into("<d", bad, 8+8*12, 150.)
        with self.assertRaises(ValueError):
            v.decode(bytes(bad))

    def test_silence_tail_and_validation(self):
        for n in (1, 79, 80, 81, 239, 320, 321, 7999):
            data = v.encode(np.zeros(n))
            p = v.unpack(data)
            self.assertEqual(len(p.rms), (n+79)//80)
            self.assertFalse(np.any(p.hz))
            self.assertFalse(np.any(p.rms))
            np.testing.assert_array_equal(v.decode(data).output, np.zeros(n))
        for invalid in ([], [np.nan], [np.inf], [1j], [[0]], np.zeros(v.MAX_LENGTH+1)):
            with self.assertRaises(ValueError):
                v.encode(invalid)
        x = np.zeros(81)
        x[-1] = .75
        p = v.unpack(v.encode(x))
        np.testing.assert_array_equal(p.rms, [0., .75])
        self.assertEqual(p.centers[-1], 80)
        self.assertEqual(len(v.decode(v.encode(x)).output), len(x))

    def test_source_modes_and_crossfade(self):
        # An all-zero bank passes the generated source through to de-emphasis.
        def excitation(freq):
            rows = np.zeros((5, 14), dtype="<f8")
            rows[:, 13] = .3
            rows[:, 12] = freq
            return v.decode(struct.pack("<4sI", b"LPC1", 400)+rows.tobytes()).excitation

        noise = excitation(0)
        pulse = excitation(125)
        combined = excitation([0, 0, 125, 125, 125])
        self.assertFalse(np.array_equal(noise, pulse))
        w = np.clip((np.arange(400)-119.5)/80, 0, 1)
        np.testing.assert_allclose(combined, np.sqrt(w)*pulse+np.sqrt(1-w)*noise, atol=1e-12)
        np.testing.assert_allclose(pulse[64:128], pulse[128:192], atol=1e-12)

    def test_rms_and_adaptation(self):
        np.testing.assert_allclose(v.levels(np.r_[np.ones(80), 3., 4.]), [1., np.sqrt(12.5)])
        self.assertAlmostEqual(bench.level_error(np.array([.5, 0]), np.ones(160)), 20*np.log10(2))
        self.assertIsNone(bench.level_error(np.zeros(1), np.zeros(80)))
        _, _, x = next(stimuli())
        p, result, _ = bench.roundtrip(x)
        self.assertLess(bench.level_error(p.rms, result.output), bench.level_error(p.rms, result.raw))

    def test_pitch_reference_only_used_at_scoring(self):
        _, _, x = next(stimuli())
        with patch.object(v, "encode", wraps=v.encode) as encode:
            normal = bench.evaluate(x, 115)
            wrong = bench.evaluate(x, 205)
        for call in encode.call_args_list:
            self.assertEqual(len(call.args), 1)
            self.assertIs(call.args[0], x)
            self.assertFalse(call.kwargs)
        for key in ("periodic", "raw_error", "output_error", "output_detected"):
            self.assertEqual(normal[key], wrong[key])
        self.assertGreater(normal["hits"], wrong["hits"])
        self.assertEqual((normal["windows"], normal["onset_blocks"], normal["vowel_blocks"]),
                         (21, 8, 24))

    def test_inputs_do_not_mutate_and_negative_control(self):
        _, _, x = next(stimuli())
        saved = x.copy()
        a = v.encode(x)
        b = v.encode(x)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(x, saved)
        inactive = bench.evaluate(np.zeros(8000))
        self.assertEqual(inactive["targets"], 0)
        self.assertEqual(inactive["silent"], 100)
        self.assertIsNone(inactive["output_error"])

    def test_frozen_aggregates_and_new_output_only(self):
        bench.verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                bench.run(Path(tmp))
        with (bench.ROOT/"docs/vocoder_54.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 24)
        bench.reconcile(table)
        for name in ("clean", "20dB", "10dB", "dev"):
            group = [r for r in table if r["panel"] == name]
            self.assertEqual([r["vowel"] for r in group], ["all", *"aeiou"])
            total = group[0]
            self.assertLess(float(total["output_error"]), float(total["raw_error"]))
            for key, value in total.items():
                if key not in ("panel", "vowel", "raw_error", "output_error") and value:
                    self.assertEqual(int(value), sum(int(r[key]) for r in group[1:]))
            for r in group:
                self.assertLessEqual(int(r["hits"]), int(r["targets"]))
                self.assertLessEqual(int(r["hits"]), int(r["output_detected"]))
                if name == "dev":
                    self.assertEqual(r["encoded_hits"], "")
                else:
                    self.assertEqual(int(r["vowel_blocks"])+int(r["onset_blocks"]), int(r["blocks"]))
                    self.assertEqual(int(r["false_voiced"])+int(r["true_voiced"]), int(r["periodic"]))
        table[0]["windows"] = "1"
        with self.assertRaises(ArithmeticError):
            bench.reconcile(table)

    def test_menu_wav_snapshot_playback_and_return(self):
        from speech_recognition_app import QApplication, SpeechRecognitionApp
        app = QApplication.instance() or QApplication([])
        owner = SpeechRecognitionApp()
        self.addCleanup(owner.close)
        owner.show()
        self.assertIsNone(owner.vocoder_lab)
        owner._switch_to_vocoder_lab()
        view = owner.vocoder_lab
        self.assertIs(owner.mode_stack.currentWidget(), view)
        self.assertIsNone(owner.glottal_lab)
        self.assertIsNone(owner.lpc_lab)
        self.assertEqual(len(view.figure.axes), 4)
        self.assertIn("No residual", view.info.text())
        old = view.tracks
        with patch("PyQt6.QtWidgets.QMessageBox.information") as warn:
            view.use_recording()
            warn.assert_called_once()
        self.assertIs(view.tracks, old)
        x = .7*np.sin(.22*np.arange(4000))
        owner.audio_data = x.copy()
        view.use_recording()
        self.assertFalse(np.shares_memory(view.tracks[0], owner.audio_data))
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"demo.wav")
            save_wav(path, Audio(x, 16000, ""))
            with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(path, "")):
                view.open_wav()
        self.assertEqual(len(view.tracks[0]), 2000)
        self.assertEqual(view.gains[0], view.gains[-1])
        with patch("audio_io.play_audio") as play, patch("audio_io.stop_playback") as stop:
            for i, track in enumerate(view.tracks):
                view.play(i)
                data, fs = play.call_args.args
                self.assertEqual(fs, 8000)
                self.assertLessEqual(max(abs(data)), .950001)
                np.testing.assert_array_equal(data, track*view.gains[i])
            owner._switch_to_recognition()
            app.processEvents()
            self.assertEqual(stop.call_count, 4)
        np.testing.assert_array_equal(owner.audio_data, x)
        owner.close()
