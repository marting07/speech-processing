"""4.3.4 paired audit controls, no access to reader sheets or corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.validate_uno_b import agreement, paired_rows, predict, verify_code, write_csv
from signal_lab.uno_adaptive import Candidate, METHODS


class FrozenBTests(unittest.TestCase):
    def test_freeze_rejects_substitute_predictions(self):
        verify_code()
        with self.assertRaisesRegex(ValueError, "Centers differ"):
            predict([("example", np.zeros(8000))])

    def test_paired_recovery_nasal_miss_and_no_annotation(self):
        base = Candidate(40, 110, 1.)
        early = Candidate(0, 70, 1.)
        pred = dict.fromkeys(METHODS, base)
        pred["early"] = early
        refs = [{"u": (60, 90)}, {"u": (30, 50), "n": (55, 90)}, {}, {"u": (10, 40)}]
        predictions = [pred, pred, pred, dict.fromkeys(METHODS)]
        rows = {(r["group"], r["method"]): r for r in
                paired_rows(predictions, {"zoom": refs}, [True, False, False, False])}
        self.assertEqual(len(rows), 6)
        old = rows["zoom", "original"]
        self.assertEqual((old["miss_in_n"], old["refs_n"]), (1, 1))
        new = rows["zoom", "early"]
        self.assertEqual((new["refs"], new["paired"], new["missing"]), (3, 2, 1))
        self.assertEqual((new["hits"], new["gained"], new["lost"]), (1, 1, 1))
        self.assertEqual(rows["prior_four", "early"]["lost"], 1)
        self.assertEqual(rows["outside_four", "early"]["gained"], 1)
        self.assertEqual(rows["outside_four", "early"]["clips"], 3)

    def test_both_marked_does_not_imply_agreement(self):
        x = {"u": (10, 40)}
        y = {"u": (70, 100)}
        data = agreement(dict(zoom_a=[x, x, x], zoom_b=[x, y, {}], zoom=[x, {}, {}]))
        self.assertEqual(data[0], dict(region="u", reader_a=3, reader_b=2, both=2, shared=1))
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"counts.csv"
            write_csv(target, data)
            with self.assertRaises(FileExistsError):
                write_csv(target, data)
