"""Saving an HMM must leave the previous complete model in place on failure."""

import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from speech_hmm_persist import load_hmm_bundle, query_persisted_hmm, save_hmm_bundle, train_persisted_hmm_models
from speech_recognition_app import SpeechRecognitionApp


class HMMAtomicSaveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "hmm" / "bundle.pkl.gz"
        entries = [{"label": "bajo", "mfcc": [[0.], [0.1], [0.2]]},
                   {"label": "alto", "mfcc": [[10.], [10.1], [10.2]]}]
        self.old = train_persisted_hmm_models(entries, "mfcc", n_states=2, n_iters=2, codebook_size=2)
        self.new = train_persisted_hmm_models(entries, "mfcc", "continuous", n_states=2, n_iters=2)
        self.query = np.array([[10.], [10.1], [10.2]])

    def assert_only_target(self):
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_first_save_and_update_roundtrip_both_model_types(self):
        for bundle in (self.old, self.new):
            with self.subTest(kind=bundle["model_type"]):
                save_hmm_bundle(bundle, self.path)
                loaded = load_hmm_bundle(self.path)
                self.assertEqual(loaded["model_type"], bundle["model_type"])
                self.assertEqual(loaded["extraction_config"], bundle["extraction_config"])
                self.assertEqual(query_persisted_hmm(loaded, self.query),
                                 query_persisted_hmm(bundle, self.query))
                self.assert_only_target()

    def test_interrupted_serialization_keeps_previous_file_byte_for_byte(self):
        save_hmm_bundle(self.old, self.path)
        original = self.path.read_bytes()

        def fail_after_partial_write(_bundle, stream, **_kwargs):
            stream.write(b"partial test data")
            raise pickle.PicklingError("synthetic serialization failure")

        with patch("speech_hmm_persist.pickle.dump", side_effect=fail_after_partial_write):
            with self.assertRaisesRegex(pickle.PicklingError, "synthetic"):
                save_hmm_bundle(self.new, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(load_hmm_bundle(self.path)["model_type"], "discrete")
        self.assert_only_target()

    def test_sync_and_rename_failure_preserve_model_and_cleanup(self):
        save_hmm_bundle(self.old, self.path)
        original = self.path.read_bytes()
        for method in ("fsync", "replace"):
            with self.subTest(method=method):
                with patch(f"speech_hmm_persist.os.{method}", side_effect=OSError("synthetic disk error")):
                    with self.assertRaisesRegex(OSError, "synthetic"):
                        save_hmm_bundle(self.new, self.path)
                self.assertEqual(self.path.read_bytes(), original)
                self.assert_only_target()

    def test_failed_initial_save_leaves_no_partial_model(self):
        with patch("speech_hmm_persist.pickle.dump", side_effect=OSError("synthetic disk error")):
            with self.assertRaisesRegex(OSError, "synthetic"):
                save_hmm_bundle(self.old, self.path)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_ui_reports_save_failure_without_success_status(self):
        owner = SimpleNamespace(hmm_persist_bundle=self.old, _hmm_bundle_path=lambda: str(self.path),
                                hmm_p_status_label=Mock())
        with (patch("speech_hmm_persist.os.replace", side_effect=OSError("synthetic disk error")),
              patch("speech_recognition_app.QMessageBox.warning") as warning):
            SpeechRecognitionApp.hmm_p_save_bundle(owner)
        owner.hmm_p_status_label.setText.assert_not_called()
        self.assertEqual(warning.call_args.args[1], "Cannot save HMM")
        self.assertIn("synthetic disk error", warning.call_args.args[2])
