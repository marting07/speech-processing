import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from dictionary_store import build_entry
from extraction_config import default_extraction_config, extract_with_config
from speech_recognition_app import SpeechRecognitionApp


def make_owner(versions, backend):
    x = np.sin(np.arange(2400) * .2)
    entries = []
    for version in versions:
        cfg = dict(default_extraction_config("mfcc"), version=version)
        entry = build_entry(label="one", fs=8000, segment_seconds=(0., .3),
                            feature_type="mfcc", spectrogram=np.empty((0, 0)),
                            feature_matrix=extract_with_config(x, 8000, cfg))
        entry["extraction_version"] = version
        entries.append(entry)
    return SimpleNamespace(
        fs=8000, audio_data=x, segments=[(0, len(x))], status_label=Mock(), repaint=Mock(),
        _load_dictionary_for_action=Mock(return_value=entries), _select_segment_index=Mock(return_value=0),
        _confirm_legacy_extraction=Mock(), _current_params=Mock(return_value={
            'hmm_states': 3, 'codebook_size': 4, 'hmm_iters': 2
        }),
        feature_combo=SimpleNamespace(currentText=lambda: "mfcc"),
        recognition_backend_combo=SimpleNamespace(currentText=lambda: backend),
    )


class OnlineProfileTests(unittest.TestCase):
    def test_mixed_versions_stop_dtw_and_hmm(self):
        for backend in ('dtw', 'hmm-discrete', 'hmm-continuous'):
            with self.subTest(backend=backend), patch("speech_recognition_app.QMessageBox.warning") as warn, \
                    patch("speech_recognition_app.extract_with_config") as extract:
                SpeechRecognitionApp.compare_audio(make_owner([1, 2], backend))
            extract.assert_not_called()
            self.assertIn("version", warn.call_args.args[2])

    def test_recognition_uses_corrected_or_legacy_profile(self):
        for version in (1, 2):
            for backend in ('dtw', 'hmm-discrete', 'hmm-continuous'):
                with self.subTest(version=version, backend=backend), \
                        patch("speech_recognition_app.extract_with_config", wraps=extract_with_config) as extract, \
                        patch("speech_recognition_app.QMessageBox.information") as info:
                    SpeechRecognitionApp.compare_audio(make_owner([version], backend))
                self.assertEqual(extract.call_args.args[2]["version"], version)
                self.assertIn("Closest match: one", info.call_args.args[2])
