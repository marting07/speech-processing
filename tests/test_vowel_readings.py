"""Synthetic checks for independent 4.3.1 readings; no external audio needed."""
import json
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.score_vowel_readings import measure, score, summarize
from scripts.vowel_agreement import Reading, consensus, freeze, parse
from scripts.vowel_plates import FIELDS, display_spectrum, fingerprint
from signal_lab.vocal_tract import VOWELS, synthesize

HEADER = ",".join(FIELDS) + "\n"


def raw(first):
    return (HEADER + "V01," + first + "\n" +
            "".join(f"V{i:02},,,,,,unclear\n" for i in range(2, 51))).encode()


class VowelReadingTests(unittest.TestCase):
    def test_private_reader_rejects_invalid_and_saves_partial(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from scripts.mark_vowels import Reader
        app = QApplication.instance() or QApplication([])
        stream = StringIO()
        page = Reader([("V01", "uno", np.zeros(8000)), ("V02", "dos", np.zeros(8000))], stream)
        self.addCleanup(page.close)
        page.advance()
        self.assertEqual(stream.getvalue(), "")
        for ms, hz in [(100, 20), (170, 25), (130, 300)]:
            page.click(SimpleNamespace(inaxes=page.spec, xdata=ms, ydata=hz))
        page.advance()
        self.assertEqual(page.index, 1)
        page.status.setCurrentText("unclear")
        page.advance()
        data = parse((HEADER + stream.getvalue()).encode(), {"V01", "V02"})
        self.assertEqual(data["V01"], Reading(100, 170, (300, None, None)))
        self.assertIsNone(data["V02"])
        self.assertFalse(page.save.isEnabled())
        app.processEvents()

    def test_spectral_axis_and_silence(self):
        wave = np.sin(2*np.pi*np.arange(8000)/8)
        p = display_spectrum(wave)
        self.assertEqual(p.shape, (129, 500))
        self.assertEqual(p[:, 250].argmax(), 32)
        self.assertTrue(np.isfinite(display_spectrum(wave*0)).all())

    def test_invalid_rows_and_missing_cases(self):
        for line in ("1,49,400,900,2500,marked", "0,50,600,,400,marked",
                     "0,100,,,4000,marked", "0,100,,,,absent", ",,,,,",
                     "0,1010,400,,,marked", "0,100,400,,,marked,extra"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(raw(line), {f"V{i:02}" for i in range(1, 51)})
        for rows in ("", "V01,,,,,,absent\n"*2, "V02,,,,,,unclear\n"):
            with self.assertRaises(ValueError):
                parse((HEADER + rows).encode(), {"V01"})

    def test_partial_consensus_and_inclusive_thresholds(self):
        a = Reading(100, 180, (300, 900, 2500))
        b = Reading(130, 200, (400, 1050, 2700))
        self.assertEqual(consensus(a, b), Reading(130, 180, (350, 975, 2600)))
        self.assertEqual(consensus(a, Reading(100, 180, (401, None, 2600))).hz,
                         (None, None, 2550))
        self.assertIsNone(consensus(a, None))
        self.assertIsNone(consensus(a, Reading(131, 180+1, b.hz)))
        self.assertIsNone(consensus(a, Reading(130, 201, b.hz)))

    def test_measure_uses_intersection_not_auto(self):
        x = synthesize(VOWELS["u"], seconds=.3)[0].samples
        a = {"x": Reading(80, 180, (300, 900, None))}
        b = {"x": Reading(90, 190, (400, 950, None))}
        with patch("scripts.score_vowel_readings.nucleus", return_value=(0, 560)), \
                patch("scripts.score_vowel_readings.estimate") as fit:
            fit.return_value = {m: np.ones((7, 3)) for m in ("Fusion", "Hybrid", 8)}
            row, = measure([("x", "uno", x)], a, b)
            self.assertEqual(fit.call_args.args[1], (720, 1440))
            self.assertIs(row[4], False)

    def test_matched_denominators_and_missing_references(self):
        a = Reading(0, 100, (300, 900, None))
        p = np.array([400, 1200, 2700])
        rows = [("u", a, a, a, True, {"Fusion": p, "Hybrid": p, 8: p}),
                ("u", a, a, a, None, {"Fusion": p+200, "Hybrid": p, 8: None}),
                ("u", a, None, None, None, {})]
        table = {(r["formant"], r["sample"]): r for r in summarize(rows)
                 if r["method"] == "Fusion" and r["vowel"] == "u"}
        f1 = table["F1", "common"]
        self.assertEqual((f1["total"], f1["nuclei"], f1["measured"]), (3, 2, 1))
        self.assertEqual((f1["within_100"], f1["mae_hz"]), (1, 100))
        self.assertEqual(table["F1", "fh"]["mae_hz"], 200)
        self.assertEqual(table["F3", "available"]["mae_hz"], "")
        self.assertEqual(f1["center_inside"], 1)

    def test_freeze_and_tampering(self):
        x = synthesize(VOWELS["u"], seconds=.3)[0].samples
        cases = [(f"V{i:02}", "uno", x) for i in range(1, 51)]
        with TemporaryDirectory() as tmp, patch("scripts.score_vowel_readings.cohort",
                                                return_value=cases):
            root = Path(tmp)
            (root/"cohort.sha256").write_text(fingerprint(cases))
            a, b, lock = root/"a", root/"b", root/"lock"
            a.write_bytes(raw("50,150,300,900,,marked"))
            with self.assertRaises(ValueError):
                freeze(a, a, root, lock)
            b.write_bytes(raw("50,160,310,910,,marked"))
            freeze(a, b, root, lock)
            with self.assertRaises(FileExistsError):
                freeze(a, b, root, lock)
            self.assertEqual(score(a, b, lock)[0]["nuclei"], 1)
            self.assertEqual(json.loads(lock.read_text())["cohort"], fingerprint(cases))
            b.write_bytes(raw("50,160,320,910,,marked"))
            with self.assertRaises(ValueError):
                score(a, b, lock)
