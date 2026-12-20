"""Exercise ANN UI actions without opening windows or using the real dictionary."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from speech_ann import prepare_ann_dataset, train_ann
from speech_recognition_app import SpeechRecognitionApp


class AnnUITests(unittest.TestCase):
    def owner(self):
        return SimpleNamespace(
            _load_dictionary_for_action=Mock(return_value=[{"placeholder": True}]),
            ann_feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
            ann_test_ratio_spin=SimpleNamespace(value=lambda: 0.2),
            ann_hidden_spin=SimpleNamespace(value=lambda: 4),
            ann_epochs_spin=SimpleNamespace(value=lambda: 2),
            ann_lr_spin=SimpleNamespace(value=lambda: 0.01),
            ann_status_label=Mock(), ann_model=None,
            ann_config_label=Mock(), _confirm_legacy_extraction=Mock(return_value=True),
            ann_last_test_metrics={"accuracy": 1.0, "loss": 0.0},
        )

    def dictionary(self, y):
        labels = ("cinco", "seis", "siete")
        return [{"label": labels[label], "mfcc": [[i, label], [i + 1, label + 1]]}
                for i, label in enumerate(y)]

    def test_train_all_singletons_uses_every_label_without_evaluating_training(self):
        owner = self.owner()
        owner._load_dictionary_for_action.return_value = self.dictionary([0, 1])
        with patch(
            "speech_recognition_app.evaluate_ann",
        ) as evaluate:
            SpeechRecognitionApp.ann_train_model(owner)
        self.assertEqual(owner.ann_model.n_classes, 2)
        self.assertIsNone(owner.ann_last_test_metrics)
        evaluate.assert_not_called()
        status = owner.ann_status_label.setText.call_args.args[0]
        self.assertIn("test_acc=n/a", status)
        self.assertIn("Training-only labels=2", status)
        self.assertIsNotNone(owner.ann_model.evaluation_split)

    def test_train_mixed_counts_keeps_all_labels_and_only_evaluates_holdout(self):
        owner = self.owner()
        dictionary = self.dictionary([0, 0, 0, 1, 1, 2])
        owner._load_dictionary_for_action.return_value = dictionary
        labels = prepare_ann_dataset(dictionary, "mfcc").idx_to_label
        with patch(
            "speech_recognition_app.train_ann", wraps=train_ann,
        ) as train, patch(
            "speech_recognition_app.evaluate_ann", return_value={"accuracy": 0.5, "loss": 1.0},
        ) as evaluate:
            SpeechRecognitionApp.ann_train_model(owner)
        train_args = train.call_args.kwargs
        self.assertEqual(set(train_args["y_train"]), {0, 1, 2})
        self.assertEqual(train_args["idx_to_label"], labels)
        test_X, test_y = evaluate.call_args.args[1:]
        self.assertEqual(set(test_y), {0, 1})
        self.assertEqual(test_X.shape[0], 2)
        train_rows = set(map(tuple, train_args["X_train"]))
        self.assertTrue(train_rows.isdisjoint(map(tuple, test_X)))
        self.assertEqual(owner.ann_last_test_metrics["accuracy"], 0.5)
        self.assertIn("Training-only labels=1", owner.ann_status_label.setText.call_args.args[0])

    def test_test_action_does_not_fall_back_to_training_when_no_test_samples(self):
        owner = self.owner()
        owner._load_dictionary_for_action.return_value = self.dictionary([0, 1])
        SpeechRecognitionApp.ann_train_model(owner)
        with patch(
            "speech_recognition_app.evaluate_ann",
        ) as evaluate, patch("speech_recognition_app.QMessageBox.warning") as warning:
            SpeechRecognitionApp.ann_test_model(owner)
        evaluate.assert_not_called()
        warning.assert_called_once()
        self.assertIsNone(owner.ann_last_test_metrics)
        self.assertIn("unavailable", owner.ann_status_label.setText.call_args.args[0])

    def test_test_action_reuses_saved_set_and_ignores_current_controls(self):
        owner = self.owner()
        owner._load_dictionary_for_action.return_value = self.dictionary([0, 0, 0, 1, 1, 2])
        with patch("speech_recognition_app.evaluate_ann", return_value={"accuracy": 0.5, "loss": 1.0}) as evaluate:
            SpeechRecognitionApp.ann_train_model(owner)
        original_X, original_y = evaluate.call_args.args[1:]
        owner.ann_test_ratio_spin = SimpleNamespace(value=Mock(side_effect=AssertionError("must not resplit")))
        owner.ann_feature_combo = SimpleNamespace(currentText=lambda: "bark")
        with patch(
            "speech_recognition_app.evaluate_ann", return_value={"accuracy": 0.5, "loss": 1.0},
        ) as evaluate, patch(
            "speech_recognition_app.create_ann_evaluation_split", side_effect=AssertionError("must not resplit"),
        ):
            SpeechRecognitionApp.ann_test_model(owner)
            SpeechRecognitionApp.ann_test_model(owner)
        self.assertEqual(evaluate.call_count, 2)
        for call in evaluate.call_args_list:
            np.testing.assert_array_equal(call.args[1], original_X)
            np.testing.assert_array_equal(call.args[2], original_y)
        self.assertIn("ANN held-out test", owner.ann_status_label.setText.call_args.args[0])

    def test_dictionary_change_clears_stale_metrics_without_evaluating(self):
        owner = self.owner()
        dictionary = self.dictionary([0, 0, 1, 1])
        owner._load_dictionary_for_action.return_value = dictionary
        SpeechRecognitionApp.ann_train_model(owner)
        owner._load_dictionary_for_action.return_value = dictionary[:-1]
        with patch("speech_recognition_app.evaluate_ann") as evaluate, patch(
            "speech_recognition_app.QMessageBox.warning",
        ) as warning:
            SpeechRecognitionApp.ann_test_model(owner)
        evaluate.assert_not_called()
        warning.assert_called_once()
        self.assertIsNone(owner.ann_last_test_metrics)
        self.assertIn("changed or are missing", owner.ann_status_label.setText.call_args.args[0])

    def test_dictionary_load_failure_clears_stale_test_metrics(self):
        owner = self.owner()
        owner.ann_model = object()
        owner._load_dictionary_for_action.return_value = None
        with patch("speech_recognition_app.evaluate_ann") as evaluate:
            SpeechRecognitionApp.ann_test_model(owner)
        evaluate.assert_not_called()
        self.assertIsNone(owner.ann_last_test_metrics)

    def test_legacy_model_does_not_sample_a_replacement_test_set(self):
        owner = self.owner()
        owner._load_dictionary_for_action.return_value = self.dictionary([0, 0, 1, 1])
        SpeechRecognitionApp.ann_train_model(owner)
        owner.ann_model.evaluation_split = None
        with patch("speech_recognition_app.evaluate_ann") as evaluate, patch(
            "speech_recognition_app.QMessageBox.warning",
        ) as warning:
            SpeechRecognitionApp.ann_test_model(owner)
        evaluate.assert_not_called()
        self.assertIn("Retrain and save", warning.call_args.args[2])
        self.assertIsNone(owner.ann_last_test_metrics)

    def test_save_load_then_test_reproduces_training_time_metrics(self):
        owner = self.owner()
        owner._load_dictionary_for_action.return_value = self.dictionary([0, 0, 0, 1, 1, 2])
        owner.ann_feature_combo = Mock()
        owner.ann_feature_combo.currentText.return_value = "mfcc"
        SpeechRecognitionApp.ann_train_model(owner)
        metrics = dict(owner.ann_last_test_metrics)
        with tempfile.TemporaryDirectory() as directory:
            owner._ann_model_path = Mock(return_value=str(Path(directory) / "test.ann.gz"))
            SpeechRecognitionApp.ann_save_model(owner)
            owner.ann_model = None
            SpeechRecognitionApp.ann_load_model(owner)
            self.assertIsNone(owner.ann_last_test_metrics)
            owner._load_dictionary_for_action.return_value.reverse()
            SpeechRecognitionApp.ann_test_model(owner)
        self.assertEqual(owner.ann_last_test_metrics, metrics)

    def test_invalid_dictionary_training_preserves_existing_model(self):
        owner = self.owner()
        old_model = object()
        owner.ann_model = old_model
        owner._load_dictionary_for_action.return_value = [{"label": "seis", "mfcc": [[np.nan]]}]
        with patch("speech_recognition_app.QMessageBox.warning") as warning:
            SpeechRecognitionApp.ann_train_model(owner)
        self.assertIs(owner.ann_model, old_model)
        warning.assert_called_once()

    def test_invalid_model_metadata_load_preserves_existing_model(self):
        owner = self.owner()
        old_model = object()
        owner.ann_model = old_model
        owner._ann_model_path = Mock(return_value="unused.ann.gz")
        with patch("speech_recognition_app.os.path.exists", return_value=True), patch(
            "speech_recognition_app.load_ann_model", side_effect=ValueError("Invalid saved ANN evaluation split"),
        ), patch("speech_recognition_app.QMessageBox.warning") as warning:
            SpeechRecognitionApp.ann_load_model(owner)
        self.assertIs(owner.ann_model, old_model)
        warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
