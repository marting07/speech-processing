"""MSWC ingestion must preserve dictionaries when storage fails."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from dataset_tools import import_mswc_to_dictionary
from dictionary_store import DictionaryCorruptionError, load_dictionary


class DictionaryImportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "dictionary.json"
        self.original = [{"label": "legacy", "mfcc": [[1.0, 2.0]]}]
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        clip = self.root / "es" / "clips" / "seis" / "one.wav"
        clip.parent.mkdir(parents=True)
        samples = .2 * np.sin(2 * np.pi * 440 * np.arange(800) / 8000)
        wavfile.write(clip, 8000, (samples * 32767).astype(np.int16))

    def ingest(self):
        return import_mswc_to_dictionary(
            str(self.path), str(self.root), fs=8000, frame_ms=30, hop_ms=10,
            languages=("es",), max_per_label=1,
        )

    def test_import_preserves_legacy_entries_and_deduplicates_sources(self):
        stats = self.ingest()
        entries = load_dictionary(self.path)
        self.assertEqual(stats["added"], 1)
        self.assertEqual(entries[0], self.original[0])
        self.assertEqual(entries[1]["label"], "es:seis")
        self.assertEqual(entries[1]["feature_type"], "mfcc")
        self.assertEqual(entries[1]["pre_emphasis"], .97)
        before = self.path.read_bytes()
        self.assertEqual(self.ingest()["added"], 0)
        self.assertEqual(self.path.read_bytes(), before)

    def test_corruption_stops_import_before_collecting_audio(self):
        raw = b'[{"label":"unfinished"'
        self.path.write_bytes(raw)
        with patch("dataset_tools.collect_mswc_files") as collect:
            with self.assertRaises(DictionaryCorruptionError):
                self.ingest()
            collect.assert_not_called()
        self.assertEqual(self.path.read_bytes(), raw)

    def test_import_replace_failure_keeps_existing_entries(self):
        original = self.path.read_bytes()
        with patch("dictionary_store.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                self.ingest()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".dictionary.json.*.tmp")), [])

    def test_corruption_after_initial_read_is_not_overwritten_at_save(self):
        raw = b'[{"label":"external interrupted write"'

        def audio_then_corrupt(path, target_fs):
            self.path.write_bytes(raw)
            return np.sin(2 * np.pi * 440 * np.arange(800) / target_fs).astype(np.float32)

        with patch("dataset_tools.load_audio_for_app", side_effect=audio_then_corrupt):
            with self.assertRaises(DictionaryCorruptionError):
                self.ingest()
        self.assertEqual(self.path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
