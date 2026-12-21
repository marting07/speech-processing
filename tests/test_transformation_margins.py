import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_transformation_margins as report
from signal_lab import transformation_margins as audit, voice_transform
from signal_lab.controlled_speech import STEADY, stimuli
from signal_lab.formant_assignment import replay
from signal_lab.multiorder import Pool


def read(name):
    with (report.DOCS/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class MarginTests(unittest.TestCase):
    def test_local_cost_with_coupled_second_and_third_roles(self):
        terms = np.zeros((5, 3, 5))
        terms[1, 1, 1] = 2
        terms[3, 2, 0] = 3
        costs = terms.sum(axis=2)
        frame = Pool(np.array([350, 850, 2020, 2100, 3300]), np.ones(5), np.full(5, 8),
                     np.array([[0, 1, 3], [0, 2, 4]]), costs, costs)
        row = audit.local_margin(frame, terms, np.array([True, False]))
        self.assertEqual((row["local_gap"], row["local_f2"], row["local_f3"]), (5, 2, 3))
        self.assertEqual((row["width"], row["contrast"]), (3, 0))

    def test_no_coverage_and_invalid_target(self):
        x = np.zeros(1280)
        missing = np.full((14, 3), np.nan)
        y, viable, hits, events = audit.audit(x, missing, 2100)
        self.assertTrue(np.isnan(y).all())
        self.assertEqual((viable, hits, events), (0, 0, []))
        self.assertTrue(np.isnan(report.errors(y, np.ones(3))).all())
        with self.assertRaises(ValueError):
            audit.audit(x, missing, np.nan)
        with self.assertRaises(ValueError):
            report.errors(y[:-1], np.ones(3))

    def test_reference_only_in_diagnostics(self):
        stream = iter(stimuli())
        next(stream)
        next(stream)
        design, _, x = next(stream)
        y = voice_transform.transform(x, formants=.9).samples[STEADY:]
        fit, pools, _ = replay(y)
        target = .9*design.parameters(STEADY)[0][2]
        original = fit.smoothed.copy()
        _, viable, hits, events = audit.audit(y, fit.smoothed, target)
        self.assertEqual(viable, sum(np.any(abs(p.hz[p.triples[:, 2]]-target) <= 100)
                                     for p in pools if p is not None))
        self.assertEqual(len(events), viable-hits)
        self.assertTrue(events)
        for e in events:
            self.assertGreaterEqual(e["path_gap"], -1e-8)
            self.assertAlmostEqual(e["local_f3"], sum(e[k] for k in report.TERMS))
        unchanged, n, _, _ = audit.audit(y, fit.smoothed, 5000.)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(unchanged, original)
        np.testing.assert_array_equal(fit.smoothed, original)
        with self.assertRaises(ArithmeticError):
            audit.audit(y, original+1, target)

    def test_decision_needs_one_method_and_both_levels(self):
        index = {(p, v, m): dict(f1=30, f2=31, f3=12 if m == "A" else 0)
                 for p in ("clean", "20dB", "10dB") for v in ("all", "o", "u")
                 for m in ("4.5", "A")}
        self.assertTrue(report.passes(index, "A"))
        for key, field, value in [(("20dB", "all", "A"), "f3", 11),
                                  (("10dB", "u", "A"), "f3", 0),
                                  (("clean", "all", "A"), "f2", 30)]:
            row = index[key]
            old, row[field] = row[field], value
            self.assertFalse(report.passes(index, "A"))
            row[field] = old
        with self.assertRaises(ValueError):
            report.passes(index, "oracle")

    def test_frozen_inputs_and_no_overwrite(self):
        report.verify()
        with TemporaryDirectory() as d, self.assertRaises(FileExistsError):
            report.run(Path(d))

    def test_published_balances(self):
        gains, margins = map(read, report.TABLES)
        self.assertEqual((len(gains), len(margins)), (108, 18))
        index = {(r["panel"], r["vowel"], r["method"]):
                 {k: int(r[k]) for k in ("f1", "f2", "f3", "signals", "joint", "gain", "loss")}
                 for r in gains}
        self.assertEqual(len(index), 108)
        for (p, v, m), row in index.items():
            base = index[p, v, "4.5"]
            self.assertEqual(row["f3"]-base["f3"], row["gain"]-row["loss"])
            self.assertLessEqual(row["joint"], min(row[k] for k in ("f1", "f2", "f3")))
            if v == "all":
                for k in row:
                    self.assertEqual(row[k], sum(index[p, vowel, m][k] for vowel in "aeiou"))
        self.assertFalse(any(report.passes(index, m) for m in report.consensus_variants.VARIANTS))
        for r in margins:
            self.assertEqual(int(r["missed"]), int(r["viable"])-int(r["dp"]))
            if int(r["missed"]):
                for total, keys in (("local_gap", ("local_f1", "local_f2", "local_f3")),
                                    ("local_f3", report.TERMS),
                                    ("path_gap", ("point", "exterior", "edge_f1", "edge_f2", "edge_f3"))):
                    self.assertAlmostEqual(float(r[total]), sum(float(r[k]) for k in keys), places=7)
