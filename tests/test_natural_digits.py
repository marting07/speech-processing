"""8.8 synthetic fixtures. No recordings, downloads or private model files."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from experiments import natural_digits_88 as natural
from scripts import benchmark_natural_digits as bench
from scripts.benchmark_connected_hmm import models_for, observations


def tiny_bank():
    bank = Mock(models={k: models_for(k, True, True) for k in ("discrete", "continuous")})
    bank.observations.return_value = {k: observations(k, [4, 0, 1, 4, 0, 1, 4]) for k in bank.models}
    return bank, {"tres": (.7, .25), "uno": (1.3, .45)}


class NaturalTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ledger = self.root/"ledger.json"
        pcm = np.arange(1600, dtype="<i2").tobytes()
        with wave.open(str(self.root/"sample.wav"), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(pcm)
        self.dev = dict(split="dev", speaker="person-a", session="visit-a", source="origin-a",
                        pcm_sha256=sha256(pcm).hexdigest(), wav="sample.wav", speed="fast",
                        words=["tres", "tres"], pause=True, verified=True)
        self.test = dict(split="test", speaker="person-b", session="visit-b", source="origin-b",
                         pcm_sha256="b"*64)
        self.doc = dict(protocol="natural-es-8.8", authorized=True, independent_of_cv7=True,
                        provenance="fixture", task="short", rows=[self.dev, self.test])

    def save(self, **changes):
        data = json.dumps(dict(self.doc, **changes)).encode()
        self.ledger.write_bytes(data)
        return sha256(data).hexdigest()

    def test_authorization_manifest_and_seal(self):
        for changes in ({"authorized": 1}, {"independent_of_cv7": False}, {"provenance": ""},
                        {"task": "pairs"}, {"rows": [self.dev]}, {"rows": [self.test]},
                        {"rows": [self.dev, dict(self.test, wav="reserved.wav")]},
                        {"rows": [self.dev, dict(self.test, words=["uno"])]}):
            with self.assertRaises(ValueError):
                natural.preflight(self.ledger, self.save(**changes))
        with self.assertRaises(ValueError):
            natural.preflight(self.ledger, "0"*64)
        raw = b'{"task":"free","task":"short"}'
        self.ledger.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            natural.preflight(self.ledger, sha256(raw).hexdigest())

    def test_global_leakage_and_duplicates(self):
        for split in ("train", "test"):
            for field in ("speaker", "session", "source", "pcm_sha256"):
                other = dict(self.test, split=split, **{field: self.dev[field]})
                rows = [self.dev, other]
                if split == "train":
                    rows.append(dict(self.test, speaker="c", session="d", source="e", pcm_sha256="c"*64))
                with self.assertRaises(ValueError):
                    natural.preflight(self.ledger, self.save(rows=rows))
        for old in (dict(speaker="PERSON-A", clip="y", pcm_sha256="a"*64),
                    dict(speaker="x", clip="y", pcm_sha256=self.dev["pcm_sha256"])):
            with self.assertRaises(ValueError):
                natural.preflight(self.ledger, self.save(), [old])

    def test_reject_invalid_dev_before_wav(self):
        for changes in (dict(words=["uno"]), dict(words=["uno", "once"]), dict(words=["uno"]*5),
                        dict(speed=""), dict(pause=0), dict(verified=False), dict(wav="../sample.wav"),
                        dict(speaker=""), dict(source=None)):
            with self.assertRaises(ValueError):
                natural.preflight(self.ledger, self.save(rows=[dict(self.dev, **changes), self.test]))

    def test_pcm_and_symlink(self):
        _, (take,) = natural.preflight(self.ledger, self.save())
        np.testing.assert_array_equal(take.samples(), np.arange(1600)/32768)
        copy = self.root/"other.wav"
        take.path.rename(copy)
        take.path.symlink_to(copy)
        with self.assertRaises(ValueError):
            take.samples()
        take.path.unlink()
        take.path.write_bytes(copy.read_bytes()[:-2]+b"00")
        with self.assertRaises(ValueError):
            take.samples()

    def test_free_and_declared_formats(self):
        bank, profile = tiny_bank()
        for task, size in (("free", 4), ("wide", 6), ("short", 7)):
            paths = natural.recognize(bank, profile, np.zeros(1000), task)
            self.assertEqual(len(paths), size)
            self.assertNotIn(("discrete", "C_short"), paths)
            self.assertEqual(set(paths.values()), {("tres", "tres")})
        bank.observations.return_value["continuous"] = observations("continuous", [0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        paths = natural.recognize(bank, profile, np.zeros(1000), "short")
        self.assertEqual(len(paths["continuous", "C"]), 5)
        self.assertIn(len(paths["continuous", "C_short"]), (0, 2, 3, 4))

    def test_full_samples_and_no_reference_input(self):
        bank, profile = tiny_bank()
        for text in (["tres", "tres"], ["seis", "siete"]):
            row = dict(self.dev, words=text, pause=text[0] == "tres")
            task, takes = natural.preflight(self.ledger, self.save(rows=[row, self.test]))
            rows = natural.measure(bank, profile, task, takes)
            self.assertEqual(len(rows), 56)
            self.assertEqual(rows[0]["exact"], int(text[0] == "tres"))
            self.assertEqual(rows[0]["reference"], 2)
            self.assertEqual(sum(r["takes"] for r in rows), 4*7)
            self.assertTrue(all(r["wer"] is None for r in rows if not r["takes"]))
        self.assertEqual(bank.observations.call_count, 2)
        for call in bank.observations.call_args_list:
            np.testing.assert_array_equal(call.args[0], np.arange(1600)/32768)

    def test_edits_paired_counts_and_failures(self):
        _, (take,) = natural.preflight(self.ledger, self.save())
        total = natural.Scores()
        for predicted in (None, (), ("tres", "uno", "dos")):
            total.add(take, predicted, take.words)
        total.add(take, take.words, None)
        row = total.row("all", "discrete", "control")
        self.assertEqual((row["no_path"], row["silence"], row["regressed"], row["recovered"]), (1, 1, 3, 1))
        self.assertEqual((row["reference"], row["deletions"], row["substitutions"], row["insertions"]),
                         (8, 4, 1, 1))
        self.assertEqual(row["wer"], .75)
        self.assertEqual(row["char_reference"], 32)

    def test_private_run_without_test_audio_and_no_overwrite(self):
        bank, profile = tiny_bank()
        out = self.root/"new"
        args = dict(models=None, selection=None, ledger=self.ledger, sha256=self.save())
        with patch.object(bench.corpus, "metadata"), patch.object(bench.digits, "selection", return_value=([], [])), \
                patch.object(bench, "reconstruct", return_value=(bank, profile)) as fit, \
                patch.object(natural, "bank_digest", return_value=bench.BANK):
            bench.run(**args, preflight=True)
            fit.assert_not_called()
            bench.run(**args, archive=True, output=out)
            with self.assertRaises(FileExistsError):
                bench.run(**args, archive=True, output=out)
            fit.assert_called_once()
        csv_file = out/bench.OUTPUT
        with csv_file.open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 56)
        self.assertFalse(out.stat().st_mode & 0o077)
        for value in ("person-a", "visit-a", "origin-a", "sample.wav", "tres", self.dev["pcm_sha256"]):
            self.assertNotIn(value, csv_file.read_text())

    def test_bank_fingerprint_changes_on_parameter_edit(self):
        bank, profile = tiny_bank()
        bank.mean, bank.scale, bank.codebook = [0.], [1.], [[0.]]
        before = natural.bank_digest(bank, profile)
        bank.models["discrete"]["uno"]["b"][0, 0] = .01
        self.assertNotEqual(before, natural.bank_digest(bank, profile))
