"""Synthetic legacy RAR headers only. No corpus or recognizer needed."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from zipfile import ZipFile
from zlib import crc32

from scripts import audit_biomex_headers as audit


def block(kind, flags, rest):
    body = struct.pack("<BHH", kind, flags, 7+len(rest))+rest
    return struct.pack("<H", crc32(body) & 0xffff)+body


def member(name, code=11, flags=0x8000):
    payload = b"not a real file"
    fields = struct.pack("<IIBIIBBHI", len(payload), 500, 2, code, 0, 20, 48, len(name), 0)
    return block(0x74, flags, fields+name)+payload


def release(*members):
    return audit.MAGIC+block(0x73, 0, bytes(6))+b"".join(members)+block(0x7b, 0, b"")


def names(tags):
    return [f"anon/voice/anon_{tag}{g}_{n}.{ext}".encode()
            for tag in tags for g in ("g04", "g10") for n in range(1, 11)
            for ext in ("wav", "lab")]


class TestBiomexHeaders(unittest.TestCase):
    def test_skip_payload_and_other_modalities(self):
        name = b"Anon\\Voice\\Anon_01G04_1.WAV"
        raw = release(member(b"other.bin"), member(name))
        self.assertEqual(audit.voice_headers(raw),
                         {b"anon/voice/anon_01g04_1.wav": (500, 11)})

    def test_invalid_archive(self):
        name = names(["01"])[0]
        raw = release(member(name))
        for invalid in (b"rar", raw[:-1], raw+b"extra", raw[:9]+b"\xff"+raw[10:],
                        release(member(name, flags=0x8004)), release(member(name), member(name.upper())),
                        raw[:-25]):
            with self.assertRaises(ValueError):
                audit.voice_headers(invalid)

    def test_suffixes_are_not_merged(self):
        files = {k: (100, i) for i, k in enumerate(names(["01"]))}
        files[b"anon/voice/anon_01g04_1 (1).wav"] = (100, 0)
        files[b"anon/voice/anon_01g04_1 (1).lab"] = (101, 1)
        files[b"anon/voice/anon_01g10_1 (1).lab"] = (100, 99)
        result = audit.summarize(files)
        self.assertEqual(result["unpaired"], {"G10_lab": 1})
        self.assertEqual(result["suffix_comparisons"],
                         {"G04_wav_same": 1, "G04_lab_different": 1, "G10_lab_different": 1})
        self.assertEqual(result["inventory"]["wav"], 21)
        self.assertEqual(result["distinct_wav"], 20)
        self.assertEqual(result["complete_tags"], 1)
        del files[b"anon/voice/anon_01g04_1.wav"]
        with self.assertRaises(ValueError):
            audit.summarize(files)

    def test_codes_are_not_collapsed_into_one_panel(self):
        files = {k: (100, i) for i, k in enumerate(names(["01", "02"]))}
        result = audit.summarize(files)
        self.assertEqual(result["inventory"]["repeated_slots"], 20)
        self.assertEqual((result["tags"], result["complete_tags"]), (2, 2))
        del files[next(iter(files))]
        self.assertEqual(audit.summarize(files)["complete_tags"], 1)

    def test_cross_archive_comparison_and_private_report(self):
        raw = release(*(member(k, i) for i, k in enumerate(names(["01"]))))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"local.zip"
            with ZipFile(path, "w") as z:
                z.writestr("secret.rar", raw)
            with self.assertRaises(ValueError):
                audit.audit(path)
            with ZipFile(path, "a") as z:
                for i in range(50):
                    z.writestr(f"private{i}.rar", raw)
            result = audit.audit(path)
            self.assertEqual(result["shared_signatures"], 40)
            self.assertEqual(result["anomalies"], [])
            for token in ("anon", "secret", "private", ".rar"):
                self.assertNotIn(token, json.dumps(result))
