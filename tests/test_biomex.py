import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

import numpy as np

from experiments import biomex_881 as bx
from scripts import benchmark_biomex as bench
from scripts import inventory_biomex as audit


class TestInventory(unittest.TestCase):
    def test_counts_and_rejected_members(self):
        headers = [b"x/Voice/x_01G04_1.WAV", b"x/Voice/x_01G04_1.lab"]
        counts = audit.voice_pairs(headers+[b"x/Video/test.mp4", b"x/Voice/x_01G04_1 (1).wav",
                                             b"x/Voice/a.wav", b"x/Voice/a.lab"])
        self.assertEqual(counts, dict(G04=1, wav=3, lab=2, unpaired=1, other_pairs=1))
        self.assertEqual(audit.voice_pairs(headers+[s.replace(b"_1.", b"_01.") for s in headers])
                         ["repeated_slots"], 1)
        for broken in (headers+headers, [b"../Voice/x.wav"]):
            with self.assertRaises(ValueError):
                audit.voice_pairs(broken)

    def test_only_header_listing_and_aggregate_results(self):
        headers = [f"x/Voice/x_01{g}_{i}.{ext}".encode()
                   for g in bx.GROUPS for i in range(1, 11) for ext in ("wav", "lab")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fake.zip"
            with ZipFile(path, "w") as z:
                z.writestr("folder/private.rar", b"Rar!\x1a\x07fake")
            with patch.object(audit.subprocess, "run") as listing:
                listing.return_value.stdout = b"\n".join(headers+[b"meta.xlsx"])
                self.assertEqual(audit.inventory(path), dict(containers=1, complete_containers=1,
                                                             G04=10, G10=10, wav=20, lab=20,
                                                             unpaired=0, other_pairs=0, repeated_slots=0,
                                                             spreadsheet_headers=1))
                self.assertEqual(listing.call_args.args[0], ["bsdtar", "-tf", "-"])
            self.assertEqual(list(Path(tmp).iterdir()), [path])


def synthetic(path, i, rate=16000):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes((np.arange(1600)+i).astype("<i2").tobytes())


class TestPacedSignal(unittest.TestCase):
    def test_filter_and_grid(self):
        t = np.arange(16001)/16000
        self.assertTrue(np.allclose(bx.decimate(np.ones_like(t)), 1))
        impulse = np.zeros_like(t)
        impulse[1200] = 1
        y = bx.decimate(impulse)
        self.assertEqual((len(y), y.argmax()), (8001, 600))
        for freq in (1000, 6000):
            x = np.sin(2*np.pi*freq*t)
            target = x[::2] if freq == 1000 else np.zeros(8001)
            self.assertLess(np.max(abs(bx.decimate(x)-target)[40:-40]), 1e-4)

    def test_unchanged_short_grid_and_separate_long_grid(self):
        bench.verify()
        zero = np.zeros((1, 15))
        models = {"continuous": {bench.digits.SILENCE: {"mu": zero}}}
        bank = bench.digits.Acoustics(zero[0], np.ones(15), zero, models)
        adapted = bx.PacedBank(bank)
        x = np.sin(.19*np.arange(160000))*.2
        for kind, expected in bank.observations(x[:64000]).items():
            np.testing.assert_array_equal(adapted.observations(x[:64000])[kind], expected)
        with self.assertRaises(ValueError):
            bank.observations(x)
        self.assertEqual(adapted.observations(x)["continuous"].shape, (1998, 15))

    def test_labels(self):
        truth = ("cero", "uno", "uno", "nueve")
        self.assertEqual(bx.transcript(b"\xef\xbb\xbf0\nUNO\nsil\n1\n9", "tokens", 16000, "G04"), truth)
        for units, scale in bx.UNITS.items():
            raw = "\n".join(f"{i*scale/5} {(i+1)*scale/5} {v}"
                            for i, v in enumerate(("sil", "0", "1", "1", "9")))
            self.assertEqual(bx.transcript(raw.encode(), units, 16000, "G04"), truth)
        for label in ("12", "uno dos", "sil", "unknown"):
            with self.assertRaises(ValueError):
                bx.transcript(("0\n1\n1\n"+label).encode(), "tokens", 16000, "G04")
        for times in ("nan 1", ".5 .5", ".4 .9", ".7 2"):
            with self.assertRaises(ValueError):
                bx.transcript(f"0 .1 0\n.1 .2 1\n.2 .6 1\n{times} 9".encode(), "seconds", 16000, "G04")

    def test_wav_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"a.wav"
            synthetic(path, 0, 8000)
            with self.assertRaises(ValueError):
                bx.read_pcm(path)
            synthetic(path, 0)
            link = path.with_name("b.wav")
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                bx.read_pcm(link)
            path.write_bytes(path.read_bytes()[:-3])
            with self.assertRaises(ValueError):
                bx.read_pcm(path)


class TestPacedLedger(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.path = self.root/"draft.json"
        rows = [dict(speaker="reserved", session="other", source="held",
                     split="test", pcm_sha256="a"*64)]
        for i in range(20):
            name = f"pair{i}"
            group = "G04" if i < 10 else "G10"
            synthetic(self.root/(name+".wav"), i)
            (self.root/(name+".lab")).write_text("1\n"*bx.GROUPS[group])
            rows.append(dict(speaker="private", session="one", source=name, split="dev",
                             stem=name, group=group, series=1+i%10, verified=True,
                             pcm_sha256=None, lab_sha256=None))
        self.doc = dict(doi=bx.DOI, units="tokens", authorized=True, adults_verified=True,
                        independent_of_cv7=True, independent_of_natural=True, rows=rows)

    def save(self, doc):
        self.path.write_text(json.dumps(doc))
        return bench.digest(self.path)

    def test_exclusions_before_opening_audio(self):
        test, first, *others = self.doc["rows"]
        for field in ("adults_verified", "authorized", "independent_of_natural", "independent_of_cv7"):
            with self.assertRaises(ValueError):
                bx.preflight(self.path, self.save(dict(self.doc, **{field: False})), prepare=True)
        for bad in (dict(test, speaker="PRIVATE"), dict(test, session="ONE"),
                    dict(test, stem="hidden"), dict(test, source="PAIR0")):
            doc = dict(self.doc, rows=[bad, first, *others])
            with patch.object(bx, "read_pcm", side_effect=AssertionError), self.assertRaises(ValueError):
                bx.preflight(self.path, self.save(doc), prepare=True)
        for change in (dict(stem="../bad"), dict(verified=False), dict(group="G10"), dict(stem="Pair1"),
                       dict(series=True), dict(series=2), dict(series=11)):
            doc = dict(self.doc, rows=[test, dict(first, **change), *others])
            with self.assertRaises(ValueError):
                bx.preflight(self.path, self.save(doc), prepare=True)
        for rows in ([first, *others], [test, *others]):
            with self.assertRaises(ValueError):
                bx.preflight(self.path, self.save(dict(self.doc, rows=rows)), prepare=True)

    def test_pinned_content_and_collisions(self):
        doc = bx.preflight(self.path, self.save(self.doc), prepare=True)
        digest = self.save(doc)
        self.assertEqual(len(bx.preflight(self.path, digest)), 20)
        first = doc["rows"][1]
        for override in (dict(speaker="PRIVATE"), dict(clip="PAIR0"), dict(pcm_sha256=first["pcm_sha256"])):
            old = dict(speaker="train", clip="old", pcm_sha256="b"*64)
            with self.assertRaises(ValueError):
                bx.preflight(self.path, digest, [dict(old, **override)])
        with self.assertRaises(ValueError):
            bx.preflight(self.path, "0"*64)
        take = bx.preflight(self.path, digest)[0]
        for path in (take.path, take.path.with_suffix(".lab")):
            raw = path.read_bytes()
            path.write_bytes(raw[:-1]+b"!")
            with self.assertRaises(ValueError):
                take.read()
            path.write_bytes(raw)
        doc["rows"][0]["pcm_sha256"] = first["pcm_sha256"]
        with self.assertRaises(ValueError):
            bx.preflight(self.path, self.save(doc))

    @patch.object(bench.corpus, "metadata", return_value={})
    @patch.object(bench.digits, "selection", return_value=([], []))
    @patch.object(bench.prior, "reconstruct", return_value=(None, None))
    @patch.object(bench.natural, "bank_digest", return_value=bench.prior.BANK)
    def test_private_pipeline(self, fingerprint, reconstruct, selection, metadata):
        out = self.root/"out"
        with patch("sys.stdout", new_callable=io.StringIO) as log:
            draft = dict(ledger=self.path, sha256=self.save(self.doc), prepare=True)
            bench.run(None, None, **draft)
            with self.assertRaises(FileExistsError):
                bench.run(None, None, **draft)
            pin = self.root/"biomex-pinned.json"
            args = dict(ledger=pin, sha256=bench.digest(pin))
            bench.run(None, None, **args, preflight=True)
            reconstruct.assert_not_called()

            def predict(bank, profile, samples, task):
                self.assertEqual((task, samples.shape), ("free", (800,)))
                return {("discrete", "C"): ("uno",)*4, ("discrete", "control"): None,
                        ("continuous", "C"): (), ("continuous", "control"): ("uno",)*10}

            with patch.object(bx.natural, "recognize", side_effect=predict) as decoder:
                bench.run(None, None, archive=True, output=out, **args)
                with self.assertRaises(FileExistsError):
                    bench.run(None, None, archive=True, output=out, **args)
                self.assertEqual(decoder.call_count, 20)
        raw = (out/bench.OUTPUT).read_text()
        for value in ("pair0", "reserved", "private,", "uno"):
            self.assertNotIn(value, raw+log.getvalue())
        rows = {(r["group"], r["kind"], r["decoder"]): r for r in csv.DictReader(raw.splitlines())}
        self.assertEqual(len(rows), 8)
        discrete = rows["G04", "discrete", "control"]
        self.assertEqual((discrete["deletions"], discrete["no_path"], discrete["regressed"]),
                         ("40", "10", "10"))
        self.assertEqual(rows["G10", "continuous", "control"]["recovered"], "10")
        self.assertEqual(rows["G10", "continuous", "C"]["silence"], "10")
