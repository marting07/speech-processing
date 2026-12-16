"""Regression coverage for dictionary corruption and interrupted writes."""

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dictionary_store import (
    DictionaryCorruptionError,
    append_entry,
    load_dictionary,
    save_dictionary,
)


class DictionaryStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "dictionary.json"
        self.original = [{"label": "seis", "mfcc": [[1.0, 2.0], [3.0, 4.0]]}]
        self.new_entry = {"label": "siete", "feature_type": "mfcc", "mfcc": {
            "frames": [{"coefficients": [5.0, 6.0]}],
        }}

    def write_original(self):
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        return self.path.read_bytes()

    def assert_no_temporary_files(self):
        self.assertEqual(list(self.path.parent.glob(".dictionary.json.*.tmp")), [])

    def test_missing_dictionary_is_empty_without_creating_a_file(self):
        self.assertEqual(load_dictionary(self.path), [])
        self.assertFalse(self.path.exists())

    def test_roundtrip_preserves_legacy_and_current_entries(self):
        save_dictionary(self.path, self.original)
        append_entry(self.path, self.new_entry)
        self.assertEqual(load_dictionary(self.path), self.original + [self.new_entry])
        self.assert_no_temporary_files()

    def test_empty_array_is_valid_for_append(self):
        self.path.write_text("[]", encoding="utf-8")
        append_entry(self.path, self.new_entry)
        self.assertEqual(load_dictionary(self.path), [self.new_entry])

    def test_complete_array_with_trailing_text_recovers_without_changing_file(self):
        text = " \n\t" + json.dumps(self.original) + ' interrupted tail with ] and [ brackets'
        self.path.write_text(text, encoding="utf-8")
        self.assertEqual(load_dictionary(self.path), self.original)
        self.assertEqual(self.path.read_text(encoding="utf-8"), text)
        append_entry(self.path, self.new_entry)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), self.original + [self.new_entry])

    def test_corruption_never_loads_as_empty_or_allows_overwriting(self):
        invalid_files = [
            b"", b" \n\t", b"null", b"{}", b"[null]", b"[1]", b"[[]]",
            b'[{"label":"seis","mfcc":[[1,2]]},{"label":"unfinished"',
            b'[{"label":"seis","mfcc":[[1,2]]}',
            b'[{"label":"seis"},]', b"[\xff]",
        ]
        for raw in invalid_files:
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                for operation in (
                    lambda: load_dictionary(self.path),
                    lambda: append_entry(self.path, self.new_entry),
                    lambda: save_dictionary(self.path, [self.new_entry]),
                ):
                    with self.assertRaises(DictionaryCorruptionError):
                        operation()
                    self.assertEqual(self.path.read_bytes(), raw)
                    self.assert_no_temporary_files()

    def test_invalid_new_container_or_entry_does_not_replace_data(self):
        original = self.write_original()
        for value in (None, {}, [None], [[1, 2]]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    save_dictionary(self.path, value)
                self.assertEqual(self.path.read_bytes(), original)
        with self.assertRaises(ValueError):
            append_entry(self.path, [])
        self.assertEqual(self.path.read_bytes(), original)

    def test_serialization_failure_keeps_existing_dictionary(self):
        original = self.write_original()
        with self.assertRaises(TypeError):
            append_entry(self.path, {"label": "invalid", "value": object()})
        self.assertEqual(self.path.read_bytes(), original)
        self.assert_no_temporary_files()

    def test_failed_first_save_does_not_create_dictionary(self):
        with self.assertRaises(TypeError):
            save_dictionary(self.path, [{"value": object()}])
        self.assertFalse(self.path.exists())
        self.assert_no_temporary_files()

    def test_partial_write_failure_keeps_existing_dictionary(self):
        original = self.write_original()

        def partial_write(entries, file, **kwargs):
            file.write('[{"partial":')
            raise OSError("simulated full disk")

        with patch("dictionary_store.json.dump", side_effect=partial_write):
            with self.assertRaises(OSError):
                save_dictionary(self.path, [self.new_entry])
        self.assertEqual(self.path.read_bytes(), original)
        self.assert_no_temporary_files()

    def test_sync_failure_keeps_existing_dictionary(self):
        original = self.write_original()
        with patch("dictionary_store.os.fsync", side_effect=OSError("sync failed")):
            with self.assertRaises(OSError):
                save_dictionary(self.path, [self.new_entry])
        self.assertEqual(self.path.read_bytes(), original)
        self.assert_no_temporary_files()

    def test_replace_failure_keeps_existing_dictionary(self):
        original = self.write_original()
        with patch("dictionary_store.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                append_entry(self.path, self.new_entry)
        self.assertEqual(self.path.read_bytes(), original)
        self.assert_no_temporary_files()

    def test_sync_and_complete_same_directory_temp_precede_replacement(self):
        original = self.write_original()
        real_sync, real_replace = os.fsync, os.replace
        events = []

        def sync(fd):
            events.append("sync")
            real_sync(fd)

        def replace(source, destination):
            source = Path(source)
            self.assertEqual(source.parent, self.path.parent)
            self.assertNotEqual(source, self.path)
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), [self.new_entry])
            self.assertEqual(self.path.read_bytes(), original)
            events.append("replace")
            real_replace(source, destination)

        with patch("dictionary_store.os.fsync", side_effect=sync), patch(
            "dictionary_store.os.replace", side_effect=replace,
        ):
            save_dictionary(self.path, [self.new_entry])
        self.assertEqual(events, ["sync", "replace"])
        self.assertEqual(load_dictionary(self.path), [self.new_entry])
        self.assert_no_temporary_files()

    def test_existing_file_permissions_are_preserved(self):
        self.write_original()
        self.path.chmod(0o640)
        append_entry(self.path, self.new_entry)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o640)

    def test_process_exit_during_write_never_publishes_partial_json(self):
        script = """
import os
import sys
import dictionary_store
def interrupted_dump(entries, file, **kwargs):
    file.write('[{"partial":')
    file.flush()
    os._exit(17)
dictionary_store.json.dump = interrupted_dump
dictionary_store.save_dictionary(sys.argv[1], [{"label": "new"}])
"""
        for exists in (True, False):
            with self.subTest(existing_dictionary=exists), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "dictionary.json"
                if exists:
                    path.write_text(json.dumps(self.original), encoding="utf-8")
                process = subprocess.run(
                    [sys.executable, "-c", script, str(path)],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(process.returncode, 17, process.stderr)
                self.assertEqual(load_dictionary(path), self.original if exists else [])
                self.assertEqual(path.exists(), exists)
                # Hard exits can leave an orphan temp, but it is never a dictionary source.
                self.assertEqual(len(list(path.parent.glob(".dictionary.json.*.tmp"))), 1)


if __name__ == "__main__":
    unittest.main()
