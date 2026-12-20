"""Dictionary failures must stop UI actions without a success message."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from dictionary_store import DictionaryCorruptionError, load_dictionary
from speech_recognition_app import QApplication, SpeechRecognitionApp


class DictionaryUITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "dictionary.json"

    def test_dictionary_load_errors_are_reported_and_return_none(self):
        owner = SimpleNamespace(dictionary_file=str(self.path), _show_dictionary_error=Mock())
        self.path.write_text('[{"unfinished":', encoding="utf-8")
        self.assertIsNone(SpeechRecognitionApp._load_dictionary_for_action(owner))
        self.assertIsInstance(owner._show_dictionary_error.call_args.args[1], DictionaryCorruptionError)
        with patch("speech_recognition_app.load_dictionary", side_effect=PermissionError("denied")):
            self.assertIsNone(SpeechRecognitionApp._load_dictionary_for_action(owner))
        self.assertEqual(owner._show_dictionary_error.call_count, 2)

    def test_missing_dictionary_remains_a_normal_empty_result(self):
        owner = SimpleNamespace(dictionary_file=str(self.path), _show_dictionary_error=Mock())
        self.assertEqual(SpeechRecognitionApp._load_dictionary_for_action(owner), [])
        owner._show_dictionary_error.assert_not_called()

    def test_error_dialog_explains_preservation_and_recovery(self):
        with patch("speech_recognition_app.QMessageBox.critical") as critical:
            SpeechRecognitionApp._show_dictionary_error(
                object(), "save the segment", DictionaryCorruptionError("invalid dictionary"),
            )
        message = critical.call_args.args[2]
        self.assertIn("not been overwritten", message)
        self.assertIn("Restore a valid backup", message)

    def test_read_actions_stop_on_dictionary_failure(self):
        actions = (
            "prox_add_one_entry", "prox_build_full_index", "ann_train_model",
            "ann_test_model", "hmm_p_train", "compare_audio",
        )
        for name in actions:
            with self.subTest(action=name):
                owner = SimpleNamespace(ann_model=object(), _load_dictionary_for_action=Mock(return_value=None))
                with patch("speech_recognition_app.QMessageBox.warning") as warning:
                    getattr(SpeechRecognitionApp, name)(owner)
                owner._load_dictionary_for_action.assert_called_once_with()
                warning.assert_not_called()

    def segment_owner(self):
        return SimpleNamespace(
            dictionary_file=str(self.path), fs=8000,
            audio_data=np.sin(2 * np.pi * 440 * np.arange(800) / 8000), segments=[(0, 800)],
            _select_segment_index=Mock(return_value=0),
            _current_params=Mock(return_value={
                "frame_ms": 30, "hop_ms": 10, "pre_emphasis": .97,
                "lpc_order": 12, "wav_min": 6, "wav_max": 24,
            }),
            feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
            _show_dictionary_error=Mock(),
        )

    def test_save_segment_preserves_corruption_and_never_reports_success(self):
        raw = b'[{"label":"unfinished"'
        self.path.write_bytes(raw)
        owner = self.segment_owner()
        with patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)), patch(
            "speech_recognition_app.QMessageBox.information",
        ) as information:
            SpeechRecognitionApp.save_segment(owner)
        self.assertEqual(self.path.read_bytes(), raw)
        owner._show_dictionary_error.assert_called_once()
        information.assert_not_called()

    def test_save_segment_succeeds_after_atomic_commit(self):
        owner = self.segment_owner()
        with patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)), patch(
            "speech_recognition_app.QMessageBox.information",
        ) as information:
            SpeechRecognitionApp.save_segment(owner)
        self.assertEqual(load_dictionary(self.path)[0]["label"], "seis")
        information.assert_called_once()
        owner._show_dictionary_error.assert_not_called()

    def test_empty_mfcc_filter_is_reported_without_saving(self):
        owner = self.segment_owner()
        # Simulate an incompatible custom band using the real extraction path.
        with (patch("speech_recognition_app.DEFAULT_MEL_FMAX_HZ", 585),
              patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)),
              patch("speech_recognition_app.QMessageBox.warning") as warning):
            SpeechRecognitionApp.save_segment(owner)
        self.assertFalse(self.path.exists())
        self.assertEqual(warning.call_args.args[1], "Invalid MFCC settings")
        self.assertIn("filter 1 is empty", warning.call_args.args[2])

    def test_save_segment_write_failure_does_not_report_success(self):
        self.path.write_text("[]", encoding="utf-8")
        owner = self.segment_owner()
        with patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)), patch(
            "speech_recognition_app.QMessageBox.information",
        ) as information, patch("dictionary_store.os.replace", side_effect=OSError("replace failed")):
            SpeechRecognitionApp.save_segment(owner)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "[]")
        owner._show_dictionary_error.assert_called_once()
        information.assert_not_called()

    def test_qt_save_rejects_incompatible_preset_and_keeps_dictionary_usable(self):
        self.qt_app = QApplication.instance() or QApplication([])
        window = SpeechRecognitionApp()
        self.addCleanup(window.close)
        # Drain deferred waveform draws while the test window still owns its canvases.
        self.addCleanup(self.qt_app.processEvents)
        window.dictionary_file = str(self.path)
        window.audio_data = np.sin(2 * np.pi * 440 * np.arange(800) / window.fs)
        window.segments = [(0, 800)]
        window.segment_pick_combo.setCurrentText("auto-best")
        with (patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)),
              patch("speech_recognition_app.QMessageBox.warning") as warning,
              patch("speech_recognition_app.QMessageBox.information") as information):
            window.save_btn.click()
            original = self.path.read_bytes()
            information.assert_called_once()
            information.reset_mock()

            window.preset_combo.setCurrentText("Noisy Room")
            window.apply_preset_btn.click()
            with patch("dictionary_store.os.replace") as replace:
                window.save_btn.click()
                replace.assert_not_called()
            self.assertEqual(self.path.read_bytes(), original)
            warning.assert_called_once()
            message = warning.call_args.args[2]
            self.assertIn("frame_ms", message)
            self.assertIn("hop_ms", message)
            self.assertIn("dictionary was not changed", message)
            self.assertIn("Restore the prior preset", message)
            self.assertIn("different working directory", message)
            information.assert_not_called()

            window.compare_btn.click()
            self.assertIn("Closest match: seis", information.call_args.args[2])
            information.reset_mock()
            window.preset_combo.setCurrentText("Quiet Room (Recommended)")
            window.apply_preset_btn.click()
            window.save_btn.click()
            self.assertEqual(len(load_dictionary(self.path)), 2)
            information.assert_called_once()
            warning.assert_called_once()

    def test_save_segment_allows_different_feature_types(self):
        owner = self.segment_owner()
        with (patch("speech_recognition_app.QInputDialog.getText", return_value=("seis", True)),
              patch("speech_recognition_app.QMessageBox.warning") as warning,
              patch("speech_recognition_app.QMessageBox.information") as information):
            SpeechRecognitionApp.save_segment(owner)
            owner.feature_combo = SimpleNamespace(currentText=lambda: "bark")
            SpeechRecognitionApp.save_segment(owner)
        self.assertEqual([entry["feature_type"] for entry in load_dictionary(self.path)], ["mfcc", "bark"])
        self.assertEqual(information.call_count, 2)
        warning.assert_not_called()

    def test_import_failure_reports_error_without_success(self):
        for error in (DictionaryCorruptionError("invalid"), OSError("write failed")):
            with self.subTest(error=error):
                owner = SimpleNamespace(
                    dictionary_file=str(self.path), fs=8000,
                    _current_params=Mock(return_value={"frame_ms": 30, "hop_ms": 10, "pre_emphasis": .97}),
                    mswc_lang_combo=SimpleNamespace(currentText=lambda: "es"),
                    mswc_limit_spin=SimpleNamespace(value=lambda: 1),
                    mswc_lang_cap_spin=SimpleNamespace(value=lambda: 1),
                    prox_status_label=Mock(), repaint=Mock(), _show_dictionary_error=Mock(),
                )
                with patch("speech_recognition_app.os.path.isdir", return_value=True), patch(
                    "speech_recognition_app.import_mswc_to_dictionary", side_effect=error,
                ), patch("speech_recognition_app.QMessageBox.information") as information:
                    SpeechRecognitionApp.import_mswc_dataset(owner)
                owner._show_dictionary_error.assert_called_once()
                information.assert_not_called()
                self.assertIn("stopped", owner.prox_status_label.setText.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
