"""ANN and persisted-HMM UI queries must use model DSP settings, not live controls."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from extraction_config import default_extraction_config, extract_with_config
from speech_ann import feature_matrix_to_vector
from speech_recognition_app import QMessageBox, SpeechRecognitionApp


class ModelExtractionUITests(unittest.TestCase):
    def owner(self):
        config = default_extraction_config("mfcc")
        config.update(frame_ms=25, hop_ms=7, pre_emphasis=0.95, num_filters=18,
                      fmin_hz=120, fmax_hz=3000, n_fft=256)
        owner = SimpleNamespace(
            fs=8000, audio_data=np.sin(np.arange(800) * 0.2), segments=[(0, 800)],
            _select_segment_index=Mock(return_value=0),
            _current_params=Mock(side_effect=AssertionError("saved model must not read UI DSP controls")),
            _extract_features_by_type=Mock(side_effect=AssertionError("do not use the current-UI extractor")),
            ann_model=SimpleNamespace(feature_type="mfcc", input_dim=30, extraction_config=dict(config)),
            ann_status_label=Mock(),
            hmm_persist_bundle={"feature_type": "mfcc", "model_type": "continuous", "extraction_config": dict(config),
                                "models": {"seis": {"mu": np.zeros((2, 15))}}},
            hmm_p_status_label=Mock(),
        )
        owner._extract_model_features = lambda *args: SpeechRecognitionApp._extract_model_features(owner, *args)
        return owner

    def legacy_params(self):
        return {"frame_ms": 25, "hop_ms": 7, "pre_emphasis": 0.95, "lpc_order": 12,
                "wav_min": 6, "wav_max": 24}

    def test_ann_query_uses_saved_filter_fft_and_frame_settings(self):
        owner = self.owner()
        expected = extract_with_config(owner.audio_data, owner.fs, owner.ann_model.extraction_config)
        with patch("speech_recognition_app.classify_query_vector", return_value=("seis", 0.9)) as classify, patch(
            "speech_recognition_app.QMessageBox.information",
        ):
            SpeechRecognitionApp.ann_classify_segment(owner)
        np.testing.assert_array_equal(classify.call_args.args[1], feature_matrix_to_vector(expected))
        owner._current_params.assert_not_called()

    def test_hmm_query_uses_saved_settings_without_reading_dsp_controls(self):
        owner = self.owner()
        expected = extract_with_config(owner.audio_data, owner.fs, owner.hmm_persist_bundle["extraction_config"])
        with patch("speech_recognition_app.query_persisted_hmm", return_value=("seis", -1.0, [("seis", -1.0)])) as query, patch(
            "speech_recognition_app.QMessageBox.information",
        ):
            SpeechRecognitionApp.hmm_p_classify_segment(owner)
        np.testing.assert_array_equal(query.call_args.args[1], expected)
        owner._current_params.assert_not_called()

    def test_sampling_mismatch_stops_both_classifiers_before_prediction(self):
        for action in ("ann_classify_segment", "hmm_p_classify_segment"):
            owner = self.owner()
            owner.fs = 16000
            with self.subTest(action=action), patch("speech_recognition_app.classify_query_vector") as classify, patch(
                "speech_recognition_app.query_persisted_hmm",
            ) as query, patch("speech_recognition_app.QMessageBox.warning") as warning:
                getattr(SpeechRecognitionApp, action)(owner)
            classify.assert_not_called()
            query.assert_not_called()
            self.assertIn("model requires 8000 Hz", warning.call_args.args[2])

    def test_legacy_queries_require_consent_and_cancel_without_prediction(self):
        for action in ("ann_classify_segment", "hmm_p_classify_segment"):
            owner = self.owner()
            owner.ann_model.extraction_config = None
            owner.hmm_persist_bundle.pop("extraction_config")
            owner._current_params = Mock(return_value=self.legacy_params())
            with self.subTest(action=action), patch("speech_recognition_app.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as ask, patch(
                "speech_recognition_app.classify_query_vector",
            ) as classify, patch("speech_recognition_app.query_persisted_hmm") as query:
                getattr(SpeechRecognitionApp, action)(owner)
            classify.assert_not_called()
            query.assert_not_called()
            self.assertEqual(ask.call_args.args[-1], QMessageBox.StandardButton.No)
            self.assertIn("Compatibility cannot be verified", ask.call_args.args[2])

    def test_legacy_query_consent_uses_current_settings_once_without_mutating_model(self):
        owner = self.owner()
        owner.ann_model.extraction_config = None
        owner._current_params = Mock(return_value=self.legacy_params())
        with patch("speech_recognition_app.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes), patch(
            "speech_recognition_app.classify_query_vector", return_value=("seis", 0.9),
        ) as classify, patch("speech_recognition_app.QMessageBox.information"):
            SpeechRecognitionApp.ann_classify_segment(owner)
        classify.assert_called_once()
        self.assertIsNone(owner.ann_model.extraction_config)
        owner._current_params.assert_called_once_with()

    def test_legacy_width_mismatch_cannot_be_overridden_by_confirmation(self):
        owner = self.owner()
        owner.ann_model.extraction_config = None
        owner.ann_model.input_dim = 8
        owner._current_params = Mock(return_value=self.legacy_params())
        with patch("speech_recognition_app.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes), patch(
            "speech_recognition_app.classify_query_vector",
        ) as classify, patch("speech_recognition_app.QMessageBox.warning") as warning:
            SpeechRecognitionApp.ann_classify_segment(owner)
        classify.assert_not_called()
        self.assertIn("dimensions", warning.call_args.args[2])

    def training_owner(self):
        dictionary = [{"label": label, "mfcc": [[i, i + 1], [i + 2, i + 3]]}
                      for i, label in enumerate(("seis", "siete"))]
        return SimpleNamespace(
            _load_dictionary_for_action=Mock(return_value=dictionary),
            ann_feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
            hmm_p_feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
            hmm_p_type_combo=SimpleNamespace(currentText=lambda: "continuous"),
            _confirm_legacy_extraction=Mock(return_value=False),
            ann_model=object(), hmm_persist_bundle=object(),
        )

    def test_cancel_legacy_training_keeps_previous_models(self):
        for action, attr in (("ann_train_model", "ann_model"), ("hmm_p_train", "hmm_persist_bundle")):
            owner = self.training_owner()
            old_model = getattr(owner, attr)
            with self.subTest(action=action), patch("speech_recognition_app.train_ann") as ann_train, patch(
                "speech_recognition_app.train_persisted_hmm_models",
            ) as hmm_train:
                getattr(SpeechRecognitionApp, action)(owner)
            self.assertIs(getattr(owner, attr), old_model)
            ann_train.assert_not_called()
            hmm_train.assert_not_called()
            self.assertIn("pre_emphasis", owner._confirm_legacy_extraction.call_args.args[1])

    def test_mixed_training_profiles_show_error_and_preserve_models(self):
        for action, attr in (("ann_train_model", "ann_model"), ("hmm_p_train", "hmm_persist_bundle")):
            owner = self.training_owner()
            owner._load_dictionary_for_action.return_value[0]["pre_emphasis"] = 0
            old_model = getattr(owner, attr)
            with self.subTest(action=action), patch("speech_recognition_app.QMessageBox.warning") as warning:
                getattr(SpeechRecognitionApp, action)(owner)
            self.assertIs(getattr(owner, attr), old_model)
            owner._confirm_legacy_extraction.assert_not_called()
            self.assertIn("Incompatible", warning.call_args.args[2])

    def test_legacy_training_dialog_names_assumptions_and_defaults_to_no(self):
        config = default_extraction_config("mfcc")
        with patch("speech_recognition_app.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as ask:
            result = SpeechRecognitionApp._confirm_legacy_extraction(object(), config, ("pre_emphasis",))
        self.assertFalse(result)
        self.assertIn("pre-emphasis=0.97", ask.call_args.args[2])
        self.assertIn("Assumed legacy fields: pre_emphasis", ask.call_args.args[2])
        self.assertEqual(ask.call_args.args[-1], QMessageBox.StandardButton.No)

    def test_hmm_load_displays_saved_profile(self):
        owner = self.owner()
        bundle = owner.hmm_persist_bundle
        owner._hmm_bundle_path = Mock(return_value="unused.hmm.gz")
        owner.hmm_p_config_label = Mock()
        owner.hmm_p_feature_combo = Mock()
        owner.hmm_p_type_combo = Mock()
        with patch("speech_recognition_app.os.path.exists", return_value=True), patch(
            "speech_recognition_app.load_hmm_bundle", return_value=bundle,
        ):
            SpeechRecognitionApp.hmm_p_load_bundle(owner)
        text = owner.hmm_p_config_label.setText.call_args.args[0]
        self.assertIn("pre-emphasis=0.95", text)
        self.assertIn("FFT=256", text)


if __name__ == "__main__":
    unittest.main()
