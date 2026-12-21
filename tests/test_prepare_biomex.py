"""Synthetic WAV/LAB pairs inside stored legacy RAR members."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile
from zlib import crc32

import numpy as np

from scripts import prepare_biomex as prep
from tests.test_biomex_headers import block, release


def stored(name, payload):
    fields = struct.pack("<IIBIIBBHI", len(payload), len(payload), 2, crc32(payload),
                         0x50210000, 20, 48, len(name), 0)
    return block(0x74, 0x8000, fields+name)+payload


def tone(index, seconds):
    t = np.arange(round(16000*seconds))/16000
    signal = 9000*np.sin(2*np.pi*(191+index)*t)*(t % 2 < .3)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(signal.astype("<i2").tobytes())
    return buffer.getvalue()


def fixture(root, long=False):
    path = root/"toy.zip"
    entries = [stored(b"A001/Video/other.bin", b"ignored")]
    sources = {}
    for i, (group, series) in enumerate(sorted(prep.SLOTS)):
        stem = f"A001/Voice/A001_01{group}_{series}".encode()
        n = prep.paced.GROUPS[group]
        samples = tone(i, n*2 if long and series == 1 else .1)
        lab = "0 100 SILENCIO\n"+"".join(f"{j*100} {j*100+100} UNO\n" for j in range(1, n+1))
        entries.extend((stored(stem+b".WAV", samples), stored(stem+b".LAB", lab.encode())))
        sources[f"{group}_{series}"] = f"rec{i}"
    data = release(*entries)
    with ZipFile(path, "w") as z:
        z.writestr("toy/A001.rar", data)
        for i in range(2, 52):
            z.writestr(f"toy/A{i:03}.rar", b"sealed: never open")
    plan = dict(doi=prep.paced.DOI, authorized=True, adults_verified=True,
                independent_of_cv7=True, independent_of_natural=True,
                dev=[dict(code="A001", speaker="adult", session="visit", verified=True,
                          rar_sha256=sha256(data).hexdigest(), sources=sources)],
                test=[dict(speaker="held", session="other", source="sealed", pcm_sha256="a"*64)])
    return path, plan


class TestPreparation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.zip, self.doc = fixture(self.root)
        self.plan = self.root/"plan.json"
        self.output = self.root/"new"

    def save(self, plan):
        self.plan.write_text(json.dumps(plan))
        return prep.frozen.digest(self.plan)

    def test_htk_integer_grid_and_repetitions(self):
        raw = b"\xef\xbb\xbf0 625 SILENCIO\r\n625 1250 UNO\n1250 1875 1\n1875 2500 DOS\n2500 3125 CERO\n"
        converted = prep.normalize(raw, 5, "G04")
        self.assertEqual(converted, b"0 625 sil\n625 1250 uno\n1250 1875 1\n1875 2500 dos\n2500 3125 cero\n")
        for change in (b"SIL", b"silencio"):
            self.assertEqual(prep.normalize(raw.replace(b"SILENCIO", change), 5, "G04"), converted)
        for before, after in ((b"0 625", b"0.0 625"), (b"625 1250", b"620 1250"),
                              (b"3125", b"3126"), (b"UNO", b"noise"), (b"UNO", b"SILENCIO")):
            with self.assertRaises(ValueError):
                prep.normalize(raw.replace(before, after), 5, "G04")

    def test_no_fallback_and_no_silent_version_choice(self):
        with ZipFile(self.zip) as archive:
            files = prep.headers.voice_headers(archive.read("toy/A001.rar"))
        name = next(iter(files))
        files[name.replace(b"_01", b"_02")] = files[name]
        files[name.replace(b".wav", b" (1).wav")] = files[name]
        selected, extra = prep.select("a001", files)
        self.assertEqual(len(selected), 40)
        self.assertEqual(extra, {"other_session": 1, "suffix": 1})
        del files[name]
        with self.assertRaises(ValueError):
            prep.select("a001", files)

    def test_coverage_is_header_only(self):
        with ZipFile(self.zip) as archive:
            first = archive.read("toy/A001.rar")
            with patch.object(archive, "read", return_value=first), \
                    patch.object(prep, "containers", return_value={"a001": "test"}), \
                    patch.object(prep, "read_member", side_effect=AssertionError):
                self.assertEqual(prep.coverage(archive), dict(containers=1, standard_pairs=20, G04=10, G10=10))

    def test_exclusions_before_any_member(self):
        dev, test = self.doc["dev"][0], self.doc["test"][0]
        bad = [dict(self.doc, **{flag: False}) for flag in
               ("adults_verified", "authorized", "independent_of_natural", "independent_of_cv7")]
        for change in (dict(speaker="ADULT"), dict(session="visit"), dict(source="rec1"),
                       dict(code="A002"), dict(pcm_sha256="")):
            bad.append(dict(self.doc, test=[dict(test, **change)]))
        for change in (dict(verified=False), dict(sources={}), dict(code="../a001")):
            bad.append(dict(self.doc, dev=[dict(dev, **change)]))
        for doc in bad:
            with self.assertRaises(ValueError):
                prep.reviewed_plan(self.plan, self.save(doc), [])
        digest = self.save(self.doc)
        old = dict(speaker="train", clip="rec1", pcm_sha256="b"*64)
        with self.assertRaises(ValueError):
            prep.reviewed_plan(self.plan, digest, [old])
        with self.assertRaises(ValueError):
            prep.reviewed_plan(self.plan, "0"*64, [])

    def test_review_required_before_extraction(self):
        request = prep.reviewed_plan(self.plan, self.save(self.doc), [])
        with ZipFile(self.zip) as archive:
            files = prep.headers.voice_headers(archive.read("toy/A001.rar"))
            files[b"a001/voice/a001_01g04_1 (1).lab"] = (2, 3)
            with patch.object(prep.headers, "voice_headers", return_value=files), \
                    patch.object(prep, "read_member", side_effect=AssertionError), self.assertRaises(ValueError):
                prep.stage(archive, *request, self.output, [])
        self.assertFalse(self.output.exists())

    def test_crc_mismatch(self):
        with patch.object(prep.subprocess, "run") as command, self.assertRaises(ValueError):
            command.return_value.stdout = b"other"
            prep.read_member(b"", b"x.lab", (5, 0))

    def test_pin_and_cleanup(self):
        dev = self.doc["dev"][0]
        original = dev["rar_sha256"]
        with patch.object(prep.frozen.corpus, "metadata", return_value={}), \
                patch.object(prep.frozen.digits, "selection", return_value=([], [])), \
                patch.object(prep, "list_headers", side_effect=ValueError("Bad listing")) as listing:
            for expected in ("0"*64, original):
                dev["rar_sha256"] = expected
                with self.assertRaises(ValueError):
                    prep.run(self.zip, self.plan, self.save(self.doc), True, True, self.output)
                self.assertEqual(set(self.root.iterdir()), {self.plan, self.zip})
                self.assertEqual(listing.call_count, int(expected == original))

    @unittest.skipUnless(shutil.which("bsdtar"), "requires bsdtar with RAR support")
    def test_private_native_roundtrip(self):
        digest = self.save(self.doc)
        with patch.object(prep.frozen.corpus, "metadata", return_value={}), \
                patch.object(prep.frozen.digits, "selection", return_value=([], [])):
            args = (self.zip, self.plan, digest, True, True, self.output)
            self.assertEqual(prep.run(*args), {"dev_pairs": 20})
            with self.assertRaises(ValueError):
                prep.run(*args)
        ledger = self.output/"biomex-pinned.json"
        takes = prep.paced.preflight(ledger, prep.frozen.digest(ledger))
        self.assertEqual(len(takes), 20)
        self.assertEqual(takes[0].path.read_bytes(), tone(0, .1))
        self.assertEqual(takes[0].read()[1].words, ("uno",)*4)
        self.assertNotIn("A001", ledger.read_text())
        self.assertEqual(len(list(self.output.iterdir())), 42)
