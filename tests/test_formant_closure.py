"""4.12 regression checks; no external corpus or private sheets needed."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from scripts import validate_formant_closure as audit
from signal_lab.controlled_speech import stimuli


class ClosureTests(unittest.TestCase):
    def test_frozen_controls_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
            audit.run(Path(directory))

    def test_all_policies_keep_their_measurements(self):
        _, _, wave = next(stimuli())
        before = wave.copy()
        times, results = audit.predict(wave)
        self.assertEqual(set(results), set(audit.METHODS))
        self.assertEqual(len(times), 30)
        for m, y in results.items():
            np.testing.assert_array_equal(np.isfinite(y), np.isfinite(results[audit.fixed(m)]))
        np.testing.assert_array_equal(before, wave)

    def test_missing_estimate_vs_unavailable_annotation(self):
        method = ("Burg", "4.5", "Q")
        data = [
            None,
            (np.array([400., 1300., np.nan]),
             {audit.BASE: None, method: np.array([100., 101., np.nan])}),
            (np.array([np.nan, 1700., 2450.]),
             {audit.BASE: None, method: np.array([np.nan, 100., 99.])}),
            (np.array([300., 800., 2100.]), {audit.BASE: None, method: None}),
        ]
        r = audit.real_metrics(data, method, {})
        self.assertEqual((r["clips"], r["intervals"], r["joint_refs"], r["joint_measured"]),
                         (4, 3, 1, 0))
        self.assertEqual((r["upper_refs"], r["upper_measured"], r["upper_hits"], r["upper_gains"]),
                         (2, 1, 1, 1))
        self.assertEqual((r["mae_f1"], r["mae_f2"], r["mae_f3"]), (100., 100.5, 99.))

    def test_panel_mismatch_before_inference(self):
        with patch.object(audit.human, "locked", return_value=({}, {})), \
                patch.object(audit.human, "panel", return_value=([], "bad")), \
                patch.object(audit, "predict") as predict:
            with self.assertRaises(ValueError):
                audit.recordings()
            predict.assert_not_called()

    def test_published_tables_reconcile(self):
        real = audit.archive("formant_closure_real_412.csv")
        synth = audit.archive("formant_closure_synthetic_412.csv")
        self.assertEqual((len(real), len(synth)), (288, 1152))
        for rows, panel, keys in (
            (real, ("sheet",), ("clips", "intervals", "upper_refs", "upper_hits", "joint_hits", "jumps")),
            (synth, ("snr", "region"), ("clips", "frames", "detected", "joint100", "jumps")),
        ):
            grouped = {}
            for row in rows:
                group = tuple(row[k] for k in (*panel, *audit.LABEL))
                grouped.setdefault(group, {})[row["vowel"]] = row
            for group in grouped.values():
                self.assertEqual(set(group), set("aeiou") | {"all"})
                for k in keys:
                    self.assertEqual(int(group["all"][k]), sum(int(group[v][k]) for v in "aeiou"))
        self.assertTrue(all(r["insufficient"] == "i o u" and r["eligible"] == "0"
                            for r in audit.archive("formant_closure_decision_412.csv")))

    def test_results_menu_is_lazy_and_read_only(self):
        from speech_recognition_app import QApplication, SpeechRecognitionApp
        app = QApplication.instance() or QApplication([])
        owner = SpeechRecognitionApp()
        self.addCleanup(owner.close)
        self.assertIsNone(owner.formant_results)
        original = owner.audio_data
        with patch.object(audit.human, "panel", side_effect=AssertionError):
            owner._switch_to_formant_results()
            view = owner.formant_results
            self.assertIs(view, owner.mode_stack.currentWidget())
            text = lambda col: view.table.item(0, col).text()
            self.assertEqual(text(1), "7981/14400")
            view.selector.setCurrentIndex(1)
            self.assertEqual((text(2), text(3)), ("7982/14400", "8125/14400"))
            view.panel.setCurrentIndex(1)
            self.assertFalse(view.snr.isEnabled())
            self.assertEqual((text(1), text(5)), ("14/27", "21/27"))
            self.assertIn("/u/", view.note.text())
            view.sheet.setCurrentIndex(1)
            self.assertEqual(text(1), "20/36")
            owner._switch_to_recognition()
            owner._switch_to_formant_results()
            self.assertIs(view, owner.formant_results)
            self.assertIs(owner.audio_data, original)
            app.processEvents()
