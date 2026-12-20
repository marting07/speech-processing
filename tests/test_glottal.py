"""Glottal sources, paired controls and offscreen comparison, no private files."""
import csv
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from scripts import benchmark_glottal as bench
from signal_lab import glottal as g
from signal_lab.controlled_speech import ONSET, stimuli
from signal_lab.lpc_synthesis import analyze, reconstruct
from signal_lab.sources import Audio, save_wav


class SourceTests(unittest.TestCase):
    def test_fractional_crossing_and_zero_phase(self):
        result = g.impulses(np.arange(7)*.4)
        np.testing.assert_allclose(result, [1, 0, .5, .5, 0, 1, 0], atol=1e-14)
        raw = g.sources(8000, 8000, 117)["Impulses"]
        # Fractional pulses may straddle two samples; count their separate runs.
        self.assertEqual(1+np.sum((raw[1:] > 0) & (raw[:-1] < 0)), 117)

    def test_linear_sweep_integrates_frequency(self):
        with patch.object(g, "impulses", wraps=g.impulses) as calls:
            g.sources(8000, 8000, 100, 200)
        phase = calls.call_args.args[0]
        self.assertAlmostEqual(phase[4000], 62.5)
        self.assertTrue(np.all(np.diff(phase) > 0))

    def test_analytic_flow_and_closure(self):
        t = np.array([0., .2, .4, .5, .6, .9, 1.])
        np.testing.assert_allclose(g.rosenberg(t), [0, .5, 1, np.sqrt(.5), 0, 0, 0])
        pulse = g.sources(800, 8000, 100)["Rosenberg"]
        self.assertGreater(pulse[16], 0)
        self.assertLess(pulse[45], 0)
        self.assertAlmostEqual(pulse[64], 0)

    def test_mixture_control_and_seed_isolation(self):
        a = g.sources(4321, 44100, 133, seed=19)
        b = g.sources(4321, 44100, 133, seed=20)
        for name, x in a.items():
            self.assertAlmostEqual(x @ x, 1)
            self.assertAlmostEqual(x.mean(), 0)
            np.testing.assert_array_equal(x, g.sources(4321, 44100, 133, seed=19)[name])
            self.assertEqual(np.array_equal(x, b[name]), name != "Mixed")
        r = a["Rosenberg"]
        for noise in (0., .2, .7, 1.):
            mixed = g.sources(4321, 44100, 133, seed=19, noise=noise)["Mixed"]
            self.assertAlmostEqual((mixed @ r)**2, 1-noise)

    def test_invalid_arguments(self):
        for n, fs, pitch in ((319, 8000, 120), (800, 4000, 120), (800, 8000, np.nan),
                             (800, 8000, 401)):
            with self.assertRaises(ValueError):
                g.sources(n, fs, pitch)
        for kwargs in (dict(end=0), dict(seed=0), dict(noise=-.01), dict(noise=np.nan)):
            with self.assertRaises(ValueError):
                g.sources(800, 8000, 120, **kwargs)

    def test_frozen_bank_prefix_and_tail(self):
        _, _, wave = next(stimuli())
        packet = analyze(wave[:-13], 8000)
        packet.reflections.flags.writeable = False
        packet.residual.flags.writeable = False
        with patch.object(g, "reconstruct", wraps=reconstruct) as decoded:
            clips = g.render(packet, 8000, 120, 150, start=ONSET)
        self.assertEqual(decoded.call_count, 4)
        for call in decoded.call_args_list:
            self.assertIs(call.args[0].reflections, packet.reflections)
        for name, v in clips.items():
            self.assertEqual(len(v.output), len(wave)-13)
            np.testing.assert_array_equal(v.output[:ONSET], clips["Residual"].output[:ONSET])
            np.testing.assert_array_equal(v.excitation[:ONSET], packet.residual[:ONSET])
            self.assertAlmostEqual(v.excitation @ v.excitation, packet.residual @ packet.residual)
            self.assertEqual(np.array_equal(v.excitation, packet.residual), name == "Residual")

    def test_silence_and_partial_hops(self):
        for fs in (8000, 11025, 48000):
            for v in g.compare(np.zeros(round(.04*fs)+3), fs, 70).values():
                self.assertFalse(np.any(v.output))
                self.assertFalse(np.any(v.excitation))
        self.assertFalse(bench.eligible(np.zeros(8000), True).any())

    def test_denominators_include_missed_frames(self):
        condition, _, wave = next(stimuli())
        from signal_lab.pitch import Tracks
        missing = Tracks(np.arange(21)*.01+.02, np.full((4, 21), np.nan), (80, 500))
        with patch.object(bench.pitch, "track", return_value=missing):
            rows = bench.evaluate(wave, 530001, condition.pitch)
        for row in rows.values():
            self.assertEqual((row["windows"], row["found"], row["hits"]), (21, 0, 0))

    def test_controls_no_overwrite_and_aggregates(self):
        bench.verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                bench.run(Path(tmp))
        with (bench.ROOT/"docs/glottal_53.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 96)
        for panel in ("clean", "20dB", "10dB", "dev"):
            for name in bench.NAMES:
                group = [r for r in rows if (r["panel"], r["source"]) == (panel, name)]
                self.assertEqual([r["vowel"] for r in group], ["all", *"aeiou"])
                self.assertEqual(int(group[0]["signals"]), 100 if panel == "dev" else 240)
                keys = ["signals", "windows", "detected", "over_full_scale", "rms_pairs"]
                if panel == "dev" and name == "Residual":
                    self.assertTrue(all(r["hits"] == "" for r in group))
                else:
                    keys.append("hits")
                for key in keys:
                    self.assertEqual(int(group[0][key]), sum(int(r[key]) for r in group[1:]))
                for r in group:
                    self.assertLessEqual(float(r["max_energy_error"]), 1e-10)
                    self.assertLessEqual(int(r["hits"] or 0), int(r["detected"]))
                    self.assertLessEqual(int(r["detected"]), int(r["windows"]))

    def test_ui_preserves_reference_zoom_and_audio(self):
        from speech_recognition_app import QApplication, SpeechRecognitionApp
        app = QApplication.instance() or QApplication([])
        owner = SpeechRecognitionApp()
        self.addCleanup(owner.close)
        owner.show()
        self.assertIsNone(owner.glottal_lab)
        owner._switch_to_glottal_lab()
        view = owner.glottal_lab
        self.assertIs(owner.mode_stack.currentWidget(), view)
        self.assertIsNone(owner.lpc_lab)
        self.assertEqual(len(view.figure.axes), 8)
        packet = view.packet
        view.f0.setValue(205)
        view.noise.setValue(0)
        view.apply()
        self.assertIs(view.packet, packet)
        np.testing.assert_array_equal(view.clips["Mixed"].output, view.clips["Rosenberg"].output)
        clips = view.clips
        view.offset.setValue(100)
        view.width.setValue(25)
        self.assertIs(clips, view.clips)
        x = np.sin(np.arange(4000)*.2)
        owner.audio_data = x.copy()
        view.use_recording()
        np.testing.assert_array_equal(owner.audio_data, x)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"control.wav")
            save_wav(path, Audio(x, 16000, ""))
            with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(path, "")):
                view.open_wav()
        self.assertEqual(view.fs, 16000)
        with patch("audio_io.play_audio") as play, patch("audio_io.stop_playback") as stop:
            for name, v in view.clips.items():
                view.selector.setCurrentText(name)
                for output, expected in enumerate((v.excitation, v.output)):
                    view.play(output)
                    data, rate = play.call_args.args
                    self.assertEqual(rate, 16000)
                    self.assertLessEqual(max(abs(data)), .950001)
                    np.testing.assert_array_equal(data, expected*view.gain)
            owner._switch_to_recognition()
            app.processEvents()
            self.assertEqual(stop.call_count, 8)
        np.testing.assert_array_equal(owner.audio_data, x)
        owner.close()
