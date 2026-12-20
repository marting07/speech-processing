"""Dependency boundaries and compatibility of the stage II migration."""
import importlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from speech_processing.tracking.kalman import LiveEnergyTracker, kalman_filter_1d

ROOT = Path(__file__).resolve().parents[1]


class ModuleBoundaryTests(unittest.TestCase):
    def test_old_names_share_one_module_and_patch_target(self):
        pairs = {
            "audio_io": "speech_processing.data.audio",
            "dataset_tools": "speech_processing.data.dataset",
            "mswc_metadata": "speech_processing.data.mswc",
            "extraction_config": "speech_processing.recognition.extraction",
            "speech_ann": "speech_processing.recognition.ann",
            "speech_hmm": "speech_processing.recognition.hmm",
            "speech_hmm_persist": "speech_processing.recognition.persisted_hmm",
            "speech_proximity": "speech_processing.recognition.proximity",
            "speech_recognition_app": "speech_processing.app.window",
            "recognition_benchmark": "experiments.recognition_benchmark",
            "experiment_splits": "experiments.splits",
        }
        for old, new in pairs.items():
            with self.subTest(old=old):
                self.assertIs(importlib.import_module(old), importlib.import_module(new))

    def test_split_exports_are_not_algorithm_copies(self):
        import speech_dsp
        import dictionary_store
        from speech_processing.data import dictionary, records
        from speech_processing.dsp import features, segmentation
        from speech_processing.recognition import dtw, templates
        from speech_processing.synthesis import lpc

        self.assertIs(speech_dsp.compute_mfcc, features.compute_mfcc)
        self.assertIs(speech_dsp.detect_segments, segmentation.detect_segments)
        self.assertIs(speech_dsp.dtw_distance, dtw.dtw_distance)
        self.assertIs(speech_dsp.synthesize_lpc_speech, lpc.synthesize_lpc_speech)
        self.assertIs(speech_dsp.kalman_filter_1d, kalman_filter_1d)
        self.assertIs(dictionary_store.load_dictionary, dictionary.load_dictionary)
        self.assertIs(dictionary_store.build_entry, records.build_entry)
        self.assertIs(dictionary_store.find_best_match_label, templates.find_best_match_label)

    def test_core_loads_without_ui_hardware_or_legacy_imports(self):
        # A fresh interpreter avoids contamination from UI tests in the same suite.
        code = """
import importlib, pkgutil, sys
import speech_processing
for component in ("data", "dsp", "recognition", "synthesis", "tracking"):
    module = importlib.import_module("speech_processing." + component)
    for item in pkgutil.iter_modules(module.__path__, module.__name__ + "."):
        importlib.import_module(item.name)
blocked = {"PyQt6", "matplotlib", "sounddevice", "experiments", "signal_lab",
           "speech_processing.app", "speech_dsp", "speech_ann", "speech_hmm",
           "dictionary_store", "extraction_config", "audio_io", "speech_recognition_app"}
unexpected = blocked.intersection(sys.modules)
if unexpected:
    raise RuntimeError(sorted(unexpected))
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_both_desktop_entry_points_reach_the_window(self):
        code = """
import runpy
from unittest.mock import patch
from speech_processing.app import window
with patch.object(window, "main") as start:
    runpy.run_module("speech_processing", run_name="__main__")
    start.assert_called_once_with()
    start.reset_mock()
    runpy.run_path("speech_recognition_app.py", run_name="__main__")
    start.assert_called_once_with()
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True,
                       env=dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg"))

    def test_both_benchmark_entry_points_keep_cli(self):
        def help_text(*args):
            return subprocess.check_output([sys.executable, "-B", *args, "--help"], cwd=ROOT)
        self.assertEqual(help_text("recognition_benchmark.py"),
                         help_text("-m", "experiments.recognition_benchmark"))


class TrackingTests(unittest.TestCase):
    def test_live_chunks_history_and_innovation_stability(self):
        x = np.random.default_rng(13).normal(size=70001).astype(np.float32)
        whole, streamed = LiveEnergyTracker(), LiveEnergyTracker()
        args = (8000, 240, 80, .97, 1e-4, 1e-2)
        self.assertFalse(streamed.process([], *args))
        self.assertFalse(streamed.process([x[:239]], *args))
        self.assertTrue(streamed.process([x[239:240]], *args))
        self.assertEqual(streamed.confidence, 0.)
        for chunk in np.array_split(x[240:], 139):
            streamed.process([chunk], *args)
        whole.process([x], *args)
        self.assertEqual(len(whole.time), 800)
        for field in ("time", "measured", "estimated", "residuals", "pending"):
            np.testing.assert_array_equal(getattr(whole, field), getattr(streamed, field))
        expected = np.clip(100*(1-np.std(streamed.residuals[-120:])), 0, 100)
        self.assertEqual(streamed.confidence, expected)
        self.assertEqual(streamed.frame_index, 1+(len(x)-240)//80)

    def test_live_and_batch_filter_use_same_update_given_same_measurements(self):
        live = LiveEnergyTracker()
        x = np.r_[np.zeros(640), np.ones(640)]
        live.process([x], 8000, 240, 80, .97, .02, .3)
        batch = kalman_filter_1d(np.asarray(live.measured), .02, .3, init_state=0.)
        np.testing.assert_array_equal(live.estimated, batch)
        self.assertEqual(live.estimated[0], 0.)
        self.assertGreater(max(live.estimated), 0.)
