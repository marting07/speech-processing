"""Stage III interaction checks. Synthetic input and temporary persistence only."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox, QPushButton

from signal_lab.sources import Audio, save_wav
from speech_processing.app import window
from speech_processing.app.workspace import MODES
from speech_processing.data.dictionary import load_dictionary


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.w = window.SpeechRecognitionApp()
        self.addCleanup(self.w.close)
        # Cleanups run in reverse order: finish pending Matplotlib draws before close.
        self.addCleanup(self.flush)
        self.w.dictionary_file = str(Path(self.tmp.name)/"test.json")
        self.ui = self.w.workspace
        self.w.resize(800, 600)
        self.w.show()
        self.flush()

    def flush(self):
        for _ in range(3):
            self.app.processEvents()

    def test_compact_and_wide_navigation_follow_lazy_page_identity(self):
        self.assertTrue(self.ui.picker.isVisible())
        self.assertFalse(self.ui.navigation.isVisible())
        for index in (9, 3, 1, 5, 4, 6, 8, 7, 2, 0):
            with self.subTest(mode=MODES[index][0]):
                self.ui.picker.activated.emit(index)
                self.flush()
                self.assertEqual(self.ui.stack.currentWidget().property("route"), index)
                self.assertEqual(self.ui.heading.text(), MODES[index][0])
                self.assertEqual(self.ui.transport.isVisible(), index < 5)
                self.assertEqual(self.ui.picker.currentIndex(), index)
                self.assertEqual(self.ui.viewport.horizontalScrollBar().maximum(), 0)
                for btn in self.ui.findChildren(QPushButton):
                    if btn.isVisible():
                        self.assertGreaterEqual(btn.width(), btn.minimumSizeHint().width(), btn.text())
        self.assertEqual(self.ui.stack.count(), 10)
        self.w.resize(1250, 810)
        self.flush()
        self.assertTrue(self.ui.navigation.isVisible())
        self.assertFalse(self.ui.picker.isVisible())
        self.ui.buttons[9].click()
        self.assertIs(self.ui.stack.currentWidget(), self.w.vocoder_lab)
        self.ui.actions[0].trigger()
        self.assertEqual([i for i, b in enumerate(self.ui.buttons) if b.isChecked()], [0])

    def test_failed_lazy_load_keeps_navigation_in_sync(self):
        with patch("signal_lab.formant_results_view.FormantResults", side_effect=ValueError("bad")), \
                patch.object(QMessageBox, "warning") as warn:
            self.ui.picker.setCurrentIndex(6)
            self.ui.picker.activated.emit(6)
            warn.assert_called_once()
        self.assertEqual(self.ui.stack.count(), 5)
        self.assertEqual(self.ui.picker.currentIndex(), 0)
        self.assertTrue(self.ui.buttons[0].isChecked())

    def test_hidden_advanced_controls_do_not_set_other_page_heights(self):
        self.w.advanced_toggle_btn.click()
        self.flush()
        self.assertTrue(self.w.params_group.isVisible())
        self.assertGreater(self.ui.viewport.verticalScrollBar().maximum(), 0)
        self.assertGreater(self.ui.viewport.verticalScrollBar().value(), 0)
        self.ui.activate(3)
        self.flush()
        self.assertLess(self.ui.stack.height(), self.ui.stack.widget(0).minimumSizeHint().height())
        self.ui.activate(0)
        self.assertTrue(self.w.advanced_toggle_btn.isChecked())
        self.w.advanced_toggle_btn.click()
        self.flush()
        self.assertEqual(self.ui.viewport.horizontalScrollBar().maximum(), 0)

    def test_wav_replace_cancel_and_corrupt_do_not_touch_dictionary(self):
        self.w.load_example()
        self.w.segment_audio()
        old, boundaries = self.w.audio_data, self.w.segments
        self.w.lpc_synth_audio = synth = np.ones(10)
        path = Path(self.tmp.name)/"source.wav"
        with patch.object(QFileDialog, "getOpenFileName") as choose, \
                patch.object(QMessageBox, "warning") as warning:
            choose.return_value = ("", "")
            self.w.open_wav_btn.click()
            choose.return_value = (str(path), "")
            path.write_bytes(b"broken")
            self.w.open_wav_btn.click()
            warning.assert_called_once()
            self.assertIs(self.w.audio_data, old)
            self.assertIs(self.w.segments, boundaries)
            self.assertIs(self.w.lpc_synth_audio, synth)
            valid = path.with_name("valid.wav")
            save_wav(valid, Audio(np.sin(np.arange(16000)*.09), 16000, "test"))
            choose.return_value = (str(valid), "")
            self.w.open_wav_btn.click()
        self.assertEqual(self.w.audio_data.shape, (8000,))
        self.assertFalse(self.w.segments)
        self.assertFalse(self.w.lpc_synth_audio.size)
        self.assertFalse(Path(self.w.dictionary_file).exists())

    def test_shared_example_spectra_and_legacy_save_compare(self):
        w = self.w
        self.ui.activate(3)
        w.example_btn.click()
        w.segment_btn.click()
        self.assertEqual(len(w.segments), 2)
        self.assertIn("2 segments", self.ui.summary.text())
        self.assertEqual(len(self.ui.stack.currentWidget().preview.figure.axes[0].patches), 2)
        data, regions = w.audio_data.copy(), w.segments.copy()
        self.ui.activate(0)
        with patch.object(QInputDialog, "getItem", return_value=("Whole recording", True)):
            for button in w.view_buttons[1:]:
                button.click()
                self.assertIs(w.active_view, button)
                self.assertEqual(len(w.figure.axes), 2)
                self.assertEqual(len(w.ax.images), 1)
        with patch.object(QInputDialog, "getItem", return_value=("", False)):
            w.show_spec_btn.click()
            self.assertTrue(w.show_wavelet_btn.isChecked())
            self.assertFalse(w.show_spec_btn.isChecked())
        w.waveform_btn.click()
        self.assertEqual(len(w.figure.axes), 1)
        self.assertEqual(len(w.ax.patches), 2)
        np.testing.assert_array_equal(data, w.audio_data)
        self.assertEqual(w.segments, regions)
        w.segment_pick_combo.setCurrentText("auto-best")
        with patch.object(QInputDialog, "getText", return_value=("test", True)), \
                patch.object(QMessageBox, "information") as info, \
                patch.object(QMessageBox, "warning") as warn:
            w.save_btn.click()
            self.assertEqual(load_dictionary(w.dictionary_file)[0]["extraction_version"], 2)
            w.compare_btn.click()
            warn.assert_not_called()
            self.assertIn("Closest match: test", info.call_args.args[2])
            self.assertEqual(w.status_label.text(), "Closest match: test (dtw)")
        self.ui.activate(4)
        w.clear_segments_btn.click()
        self.assertFalse(w.segments)
        self.assertFalse(w.ax.patches)

    def test_mock_recording_and_live_stop_on_mode_change(self):
        w = self.w
        self.ui.activate(1)
        with patch.object(window, "is_available", return_value=True), \
                patch.object(window, "record_audio", return_value=np.ones(2400)), \
                patch.object(window, "RealtimeAudioStream") as stream:
            w.record_btn.click()
            self.assertEqual(w.audio_data.size, 2400)
            w.kalman_source_combo.setCurrentText("whole recording")
            w.run_kalman_btn.click()
            self.assertEqual(len(w.kalman_ax.lines), 2)
            w.start_rt_kalman_btn.click()
            self.assertTrue(w.rt_running)
            self.assertFalse(w.record_btn.isEnabled())
            self.ui.activate(2)
            stream.return_value.stop.assert_called_once()
            self.assertFalse(w.rt_running)
            self.assertTrue(w.record_btn.isEnabled())
            w.import_toggle.click()
            self.assertTrue(w.import_panel.isVisible())
            w.prox_index_combo.setCurrentText("lsh")
            self.assertFalse(w.prox_ax.axison)
            w.prox_index_combo.setCurrentText("fqt")
            self.assertTrue(w.prox_ax.axison)
