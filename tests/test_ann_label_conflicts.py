"""Identical feature matrices may not teach contradictory ANN labels."""
from copy import deepcopy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from speech_ann import (
    create_ann_evaluation_split, prepare_ann_dataset, resolve_ann_test_set, train_ann,
)
from speech_recognition_app import SpeechRecognitionApp


class AnnLabelConflictTests(unittest.TestCase):
    def entries(self):
        return [
            {"label": "uno", "mfcc": [[0.0], [1.0]]},
            {"label": "uno", "mfcc": [[2.0], [3.0]]},
            {"label": "dos", "mfcc": [[6.0], [7.0]]},
            {"label": "dos", "mfcc": [[8.0], [9.0]]},
        ]

    def test_conflicts_are_rejected_with_no_partial_or_complete_speaker_ids(self):
        for known in (0, 1, 4):
            with self.subTest(speaker_ids=known):
                entries = self.entries()
                # Different persisted representation and signed zero, same matrix.
                entries[2]["mfcc"] = {"frames": [{"coefficients": [-0.0]}, {"coefficients": [1.0]}]}
                for i in range(known):
                    entries[i]["speaker_id"] = f"speaker-{i}"
                with self.assertRaisesRegex(ValueError, "same feature sequence has conflicting labels"):
                    prepare_ann_dataset(entries, "mfcc")

    def test_same_label_duplicates_stay_together_and_different_frame_order_is_not_a_conflict(self):
        entries = self.entries()
        entries[2]["mfcc"] = [[1.0], [0.0]]  # Same pooling, different temporal sequence.
        entries.append(deepcopy(entries[0]))
        dataset = prepare_ann_dataset(entries, "mfcc")
        np.testing.assert_array_equal(dataset.X[0], dataset.X[2])
        self.assertNotEqual(dataset.sample_ids[0], dataset.sample_ids[2])
        self.assertEqual(dataset.sample_ids[0], dataset.sample_ids[4])
        split, _, _ = create_ann_evaluation_split(dataset, .5, seed=2)
        self.assertEqual(split.version, 1)
        self.assertFalse(set(split.train_ids) & set(split.test_ids))

    def test_saved_holdout_does_not_evaluate_a_new_conflict(self):
        entries = self.entries()
        dataset = prepare_ann_dataset(entries, "mfcc")
        split, tr, te = create_ann_evaluation_split(dataset, .5, seed=2)
        model, _ = train_ann(dataset.X[tr], dataset.y[tr], dataset.idx_to_label, "mfcc",
                             hidden_dim=3, epochs=1, extraction_config=dataset.extraction_config)
        model.evaluation_split = split
        x, y = resolve_ann_test_set(model, entries)
        np.testing.assert_array_equal(x, dataset.X[te])
        np.testing.assert_array_equal(y, dataset.y[te])
        entries[2]["mfcc"] = deepcopy(entries[0]["mfcc"])
        with self.assertRaisesRegex(ValueError, "same feature sequence has conflicting labels"):
            resolve_ann_test_set(model, entries)

    def test_desktop_stops_before_training_on_conflicting_dictionary(self):
        entries = self.entries()
        entries[2]["mfcc"] = deepcopy(entries[0]["mfcc"])
        owner = SimpleNamespace(
            _load_dictionary_for_action=lambda: entries,
            ann_feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
            _confirm_legacy_extraction=Mock(return_value=False),
        )
        with (patch("speech_recognition_app.QMessageBox.warning") as warn,
              patch("speech_recognition_app.train_ann") as train):
            SpeechRecognitionApp.ann_train_model(owner)
        train.assert_not_called()
        owner._confirm_legacy_extraction.assert_not_called()
        self.assertEqual(warn.call_args.args[1], "Invalid ANN data")
        self.assertIn("conflicting labels", warn.call_args.args[2])
