"""4.3.3: synthetic controls only. No reads of the private corpus or labels."""
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_uno_adaptive import aggregate
from scripts.uno_secondary import FIELDS, load, parse, shared, verified
from signal_lab.uno_adaptive import (Candidate, METHODS, best, check_baseline,
                                     choose_duration, localize, spectral_change)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8000)/8000
        self.x = np.sin(2*np.pi*200*self.t)

    def test_parity_no_mutation_or_nonfinite(self):
        rng = np.random.default_rng(433)
        for x in (self.x, np.zeros(8000), self.x[:399], rng.normal(size=8000),
                  self.x + .03*rng.normal(size=8000)):
            before = x.copy()
            result = localize(x)
            check_baseline(x, result)
            np.testing.assert_array_equal(before, x)
        for x in (np.zeros(8000), self.x[:399]):
            self.assertTrue(all(c is None for c in localize(x).values()))
        for x in ([np.nan], self.x[:, None]):
            with self.assertRaises(ValueError):
                localize(x)
        with self.assertRaises(RuntimeError):
            check_baseline(self.x, {"original": None})

    def test_exact_lengths_and_even_center(self):
        for duration in (50, 60, 70):
            out = localize(self.x[:8*duration])
            choice = out["adaptive"]
            self.assertEqual((choice.start, choice.end, choice.center), (0, duration, duration//2))
            self.assertEqual(out["original"] is not None, duration == 70)
            self.assertEqual(out["fixed60"] is not None, duration >= 60)
        # A periodic region after a long aperiodic active section is not first.
        noise = np.random.default_rng(12).normal(0, .6, 6000)
        out = localize(np.r_[noise, self.x[:2000]])
        self.assertTrue(all(c is None for c in out.values()))

    def test_ties_and_longest_eligible(self):
        a, b = Candidate(0, 50, 1), Candidate(10, 70, .95)
        self.assertEqual(choose_duration([None, b, a, Candidate(0, 70, .9499)]), b)
        self.assertIsNone(choose_duration([None]))
        self.assertEqual(best([10, 20], 50, np.ones(2)).start, 10)

    def test_total_variation_and_temporal_priority(self):
        frames = np.array([self.x[:240], 2*self.x[:240], np.sin(2*np.pi*2000*self.t[:240])])
        same, change = spectral_change(frames)
        self.assertAlmostEqual(same, 0.)
        self.assertTrue(.99 < change <= 1.)
        signal = self.x * (1 + self.t)
        out = localize(signal)
        self.assertLess(out["early"].center, out["original"].center)
        self.assertLessEqual(out["stable"].score, out["original"].score)
        self.assertNotEqual(out["log"].score, out["original"].score)

    def test_handover_and_abstentions(self):
        old, new = Candidate(0, 70, 1), Candidate(20, 90, 1)
        data = [dict.fromkeys(METHODS, old) for _ in range(4)]
        for r in data:
            r["early"] = new
        data[2]["early"] = None
        refs = [{"u": (35, 55), "n": (55, 80)}, {"u": (55, 85)}, {"u": (30, 40)}, {}]
        rows = {r["method"]: r for r in aggregate(data, refs, "control")}
        r = rows["early"]
        self.assertEqual((r["refs"], r["paired"], r["missing"]), (3, 2, 1))
        self.assertEqual((r["gained"], r["lost"], r["miss_in_n"]), (1, 2, 1))
        self.assertEqual(r["hits"], rows["original"]["hits"] + r["gained"] - r["lost"])
        self.assertEqual(rows["original"]["miss_in_o"], "")


def sheet(*rows):
    buf = StringIO()
    csv.writer(buf).writerows([FIELDS, *rows])
    return buf.getvalue().encode()


class SecondaryTests(unittest.TestCase):
    def test_optional_short_intersections(self):
        a = {"u": (5, 45), "n": (50, 90)}
        b = {"u": (15, 35), "n": (85, 95), "o": (100, 130)}
        self.assertEqual(shared(a, b), {"u": (15, 35)})

    def test_invalid_annotations(self):
        row = ["U01", "visible", 5, 40, 50, 90, 100, 140, ""]
        for bad in (sheet(row, row), sheet(), sheet(row[:4] + [30] + row[5:]),
                    sheet(row[:4]+["", "", "", "", ""]), sheet(row[:2]+[""]+row[3:])):
            with self.assertRaises(ValueError):
                parse(bad, ["U01"])

    def test_separate_lock(self):
        uno = [("a", np.zeros(8000))]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, start in (("a", 5), ("b", 10)):
                (folder/f"{name}.csv").write_bytes(sheet(["U01","visible",start,40,50,90,100,140,""]))
            lock, _ = load(folder, uno)
            (folder/"lock.json").write_text(json.dumps(lock))
            self.assertEqual(verified(folder, uno)["zoom_short"][0]["u"], (10, 40))
            with self.assertRaises(ValueError):
                verified(folder, [("a", np.ones(8000))])
            (folder/"b.csv").write_bytes(sheet(["U01","visible",11,40,50,90,100,140,""]))
            with self.assertRaises(ValueError):
                verified(folder, uno)
