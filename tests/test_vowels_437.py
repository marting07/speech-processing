"""Synthetic checks for 4.3.7. No corpus, speaker files or annotations required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.prepare_vowels_437 import WORDS, ordered_rows, panel, verify_model
from scripts.score_vowels_437 import coverage, evaluate, macro, parse, read_panel, readings, shared


class TransferTests(unittest.TestCase):
    def test_frozen_code_and_altered_panel(self):
        verify_model()
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"freeze.json").write_text("{}")
            with self.assertRaises(ValueError):
                read_panel(p)

    def test_dev_only_exclusions_and_disjoint_speakers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root/"es_dev.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["LINK", "WORD", "VALID", "SPEAKER"])
                for word in WORDS:
                    path = root/"clips"/word
                    path.mkdir(parents=True)
                    for speaker in ("pilot", "unknown", "dup", "dup", "same", word):
                        (path/f"{speaker}.opus").touch()
                        w.writerow([f"{word}/{speaker}.opus", word, "True", speaker])
            previous = [("old", "pilot", root/"pilot.opus")]
            a = ordered_rows(root, previous, 1)
            self.assertEqual(a, ordered_rows(root, previous, 1))
            self.assertEqual(len(a), 5)
            self.assertEqual(len({r[1] for r in a}), 5)
            self.assertTrue(all(r[1] not in {"dup", "pilot", "unknown"} for r in a))
            with self.assertRaises(ValueError):
                ordered_rows(root, previous, 2)

    def test_pcm_duplicate_against_pilot(self):
        with patch("scripts.prepare_vowels_437.select_dev",
                   return_value=[("dos", "old", Path("old.opus"))]), \
                patch("scripts.prepare_vowels_437.ordered_rows",
                      return_value=[("uno", "other", "new", Path("new.opus"))]), \
                patch("scripts.prepare_vowels_437.decode", return_value=np.ones(8000)):
            with self.assertRaises(ValueError):
                panel(Path("."))

    def test_temporal_rules(self):
        head = b"case,start_ms,end_ms,status\n"
        for bad in (b"", b"F01,2,2,marked\n", b"F01,1,2,unclear\n",
                    b"F01,,,absent\n"*2, b"F01,0,1001,marked\n", b"F02,,,absent\n"):
            with self.assertRaises(ValueError):
                parse(head+bad, ["F01"])
        self.assertEqual(shared((5, 25), (10, 20)), (10, 20))
        self.assertIsNone(shared((5, 25), (11, 20)))
        self.assertIsNone(shared(None, (10, 20)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key in "ab":
                (root/f"{key}.csv").write_bytes(head+b"F01,10,20,marked\n")
            with self.assertRaises(ValueError):
                readings(root, ["F01"])
            (root/"b.csv").write_bytes(head+b"F01,9,21,marked\n")
            old, results = readings(root, ["F01"])
            self.assertEqual(results["consensus"]["F01"], (10, 20))
            (root/"b.csv").write_bytes(head+b"F01,9,22,marked\n")
            self.assertNotEqual(old, readings(root, ["F01"])[0])

    def test_omissions_gains_losses_and_unlabelled(self):
        data = {1: dict(vowel="a", B=65, B2=45, B3=65),
                2: dict(vowel="a", B=45, B2=35, B3=45),
                3: dict(vowel="i", B=None, B2=None, B3=None),
                4: dict(vowel="u", B=35, B2=35, B3=35)}
        refs = {"consensus": {1: (45, 65), 2: (45, 65), 3: (30, 60), 4: None}}
        c = list(coverage(data))[1]
        self.assertEqual((c["windows"], c["earlier"], c["b2_b3_differ"]), (3, 2, 2))
        rows = list(evaluate(data, refs))
        b2 = rows[1]
        self.assertEqual((b2["refs"], b2["missing"], b2["paired"]), (3, 1, 2))
        self.assertEqual((b2["hits"], b2["gained"], b2["lost"]), (1, 1, 1))
        self.assertEqual((b2["b2_only"], b2["b3_only"]), (1, 1))
        self.assertEqual(list(macro(rows))[1]["macro_pct"], "")

    def test_macro_weights_each_vowel_once(self):
        rows = {k: dict(vowel=k, B=35, B2=35, B3=35) for k in "aeiou"}
        rows["extra"] = dict(vowel="a", B=35, B2=35, B3=35)
        refs = {"consensus": {k: (35, 36) if k == "extra" else (1, 10) for k in rows}}
        self.assertEqual(list(macro(list(evaluate(rows, refs))))[0]["macro_pct"], 10)
