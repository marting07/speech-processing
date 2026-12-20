"""5.1 and 5.2: numerical and UI controls without private audio or devices."""
import csv
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from scripts import benchmark_lpc_synthesis as bench
from signal_lab.lpc_synthesis import Excitation, analyze, measure, quantize, reconstruct
from signal_lab.sources import Audio, save_wav


class SynthesisTests(unittest.TestCase):
    def test_decoder_uses_prior_output_across_switches(self):
        packet = Excitation(np.array([1., 0, 0, 0, 0]), np.array([[-.5], [.5], [0.]]), 2, 0.)
        np.testing.assert_array_equal(reconstruct(packet), [1, .5, -.25, .125, 0])
        packet = replace(packet, reflections=np.zeros((3, 1)), emphasis=.5)
        np.testing.assert_array_equal(reconstruct(packet), [.5**i for i in range(5)])

    def test_known_order_two_normal_equations_and_residual(self):
        x = np.arange(1., 161.)/160
        packet = analyze(x, 8000, order=2, emphasis=0.)
        w = .54-.46*np.cos(2*np.pi*np.arange(240)/239)
        t = np.r_[np.zeros(80), x]*w
        r0, r1, r2 = 1.000001*(t@t), t[1:]@t[:-1], t[2:]@t[:-2]
        a1 = (r1*r2-r0*r1)/(r0*r0-r1*r1)
        a2 = (r1*r1-r0*r2)/(r0*r0-r1*r1)
        np.testing.assert_allclose(packet.reflections[0], [-r1/r0, a2], atol=1e-12)
        np.testing.assert_allclose(packet.residual[2:80], x[2:80]+a1*x[1:79]+a2*x[:78],
                                   rtol=0, atol=1e-12)

    def test_alignment_preserves_edges_and_input(self):
        for fs in (8000, 11025, 44100, 48000):
            for n in (1, 79, 80, 81, 240, 3131):
                with self.subTest(fs=fs, n=n):
                    x = np.zeros(n)
                    x[0], x[-1] = -.9, .7
                    x.flags.writeable = False
                    packet = analyze(x, fs)
                    self.assertEqual(packet.hop, round(fs*.01))
                    self.assertFalse(np.shares_memory(packet.residual, x))
                    np.testing.assert_allclose(reconstruct(packet), x, atol=1e-12, rtol=0)

    def test_silence_and_gain(self):
        m, q, success = bench.check(np.zeros(801))
        self.assertTrue(success)
        self.assertEqual((m.prediction_db, m.reconstruction_db, q), (None, None, None))
        x = np.sin(.08*np.arange(4003))
        for signal in (x, x*1e-10, np.ones(1234), np.tile([1., -1.], 601)):
            m, q, success = bench.check(signal)
            self.assertTrue(success)
            self.assertGreater(m.prediction_db, 0)
            self.assertGreater(m.reconstruction_db, q)

    def test_boundary_and_error_definitions(self):
        x = np.ones(161)
        packet = analyze(x, 8000)
        y = x.copy()
        y[80] += .25
        y[159] -= .5
        m = measure(x, packet, y)
        self.assertEqual(m.boundary_error, .5)
        self.assertAlmostEqual(m.rms_error, np.sqrt(.3125/161))
        self.assertAlmostEqual(m.reconstruction_db, 10*np.log10(161/.3125))

    def test_quantization_symmetric_without_clipping(self):
        x = np.array([2., -.3, -2., 0])
        packet = Excitation(x.copy(), np.zeros((1, 1)), 80, 0.)
        q = quantize(packet)
        np.testing.assert_array_equal(packet.residual, x)
        np.testing.assert_allclose(q.residual, x, atol=1/32767, rtol=0)
        self.assertNotEqual(q.residual[1], x[1])

    def test_invalid_inputs_and_parameters(self):
        for x in ([], [[0]], [np.nan], [np.inf], [1j]):
            with self.assertRaises(ValueError):
                analyze(x, 8000)
        for kwargs in (dict(order=0), dict(order=25), dict(emphasis=1.)):
            with self.assertRaises(ValueError):
                analyze([1.], 8000, **kwargs)
        p = analyze([1.], 8000)
        for bad in (np.ones((1, 1)), np.zeros((2, 1)), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                reconstruct(replace(p, reflections=bad))
        with self.assertRaises(ValueError):
            measure([0, 0], p, [1])

    def test_private_panel_guard_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                bench.run(root)
            (root/"freeze.json").write_text('{"panel":"sealed"}')
            with patch.object(bench.closure, "PANEL", root), patch.object(
                    bench.closure.human, "panel", return_value=([None]*100, "different")):
                with self.assertRaisesRegex(ValueError, "Changed development"):
                    list(bench.recordings())

    def test_public_aggregates(self):
        with (bench.ROOT/"docs/lpc_synthesis_52.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 24)
        for label in ("clean", "20dB", "10dB", "dev"):
            rows = [r for r in table if r["panel"] == label]
            self.assertEqual([r["vowel"] for r in rows], ["all", *"aeiou"])
            for r in rows:
                n = 20 if label == "dev" else 48
                self.assertEqual(int(r["signals"]), n*(5 if r["vowel"] == "all" else 1))
                self.assertEqual(r["signals"], r["passed"])
                self.assertLessEqual(float(r["max_abs"]), 1e-8)
                self.assertLessEqual(float(r["max_jump_error"]), 1e-8)
                self.assertGreaterEqual(float(r["min_ser_db"]), 140)
                self.assertLess(float(r["max_reflection"]), 1.)

    def test_menu_snapshot_wav_playback_and_return(self):
        from speech_recognition_app import QApplication, SpeechRecognitionApp
        app = QApplication.instance() or QApplication([])
        owner = SpeechRecognitionApp()
        self.addCleanup(owner.close)
        self.assertIsNone(owner.lpc_lab)
        owner.show()
        owner._switch_to_lpc_lab()
        view = owner.lpc_lab
        self.assertIs(owner.mode_stack.currentWidget(), view)
        self.assertEqual(len(view.figure.axes), 4)
        self.assertFalse(owner.audio_data.size)
        x = np.tile([.99, -.99, 0., .2], 6000)
        owner.audio_data = x
        view.use_recording()
        self.assertFalse(np.shares_memory(view.source.samples, x))
        view.offset.setValue(2.9)
        view.duration.setValue(50)
        view.q16.setChecked(True)
        view.apply()
        self.assertEqual(len(view.tracks[0]), 400)
        self.assertIn("16-bit", view.title.text())
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"source.wav")
            save_wav(path, Audio(x, 16000, ""))
            with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(path, "")):
                view.open_wav()
            self.assertEqual(view.source.fs, 16000)
            self.assertEqual(view.offset.value(), 0)
        with patch("audio_io.play_audio") as play, patch("audio_io.stop_playback") as stop:
            for i, track in enumerate(view.tracks):
                view.play(i)
                data, fs = play.call_args.args
                self.assertEqual(fs, 16000)
                self.assertLessEqual(max(abs(data)), .950001)
                np.testing.assert_allclose(data, track*view.gain)
            owner._switch_to_recognition()
            app.processEvents()
            self.assertEqual(stop.call_count, 3)
        self.assertIs(owner.audio_data, x)
        self.assertEqual(owner.mode_stack.currentIndex(), 0)
        owner.close()
