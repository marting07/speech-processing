"""Synthetic controls for the 4.3.6 energy transforms and paired comparison."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.benchmark_uno_compression import classify, run, summarize
from signal_lab.uno_adaptive import Candidate, localize
from signal_lab.uno_compression import METHODS, compare


class CompressionTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(3200)/8000
        self.x = np.sin(2*np.pi*200*t)*(1+20*t)

    def test_scalar_oracle_and_distinct_roots_and_log(self):
        before = self.x.copy()
        base = localize(self.x)["early"]
        trace, out = compare(self.x, base)
        self.assertEqual(base, out["B"])
        self.assertNotEqual(out["B2"].center, out["B3"].center)
        np.testing.assert_array_equal(self.x, before)
        energy = [np.var(self.x[i:i+240]) for i in range(0, len(self.x)-239, 80)]
        floor = .01*max(energy)
        functions = {"B": float, "B1": math.sqrt, "B2": lambda v: v**.25,
                     "B3": lambda v: math.log1p(v/floor)}
        ids = np.flatnonzero(trace.eligible)
        for name, transform in functions.items():
            values = {}
            for i in ids:
                s = sum(transform(energy[i+j])*trace.frame_periodicity[i, j] for j in range(5))
                values[10*i+35] = s/5 * 2**(-(i-ids[0])/10)
            self.assertEqual(out[name].center, max(values, key=values.get))
            self.assertAlmostEqual(out[name].score, max(values.values()), places=12)

    def test_identical_admissibility_and_unchanged_abstention(self):
        for x in (np.zeros(8000), self.x[:559], self.x[:560], self.x, -self.x):
            b = localize(x)["early"]
            trace, results = compare(x, b)
            for c in results.values():
                self.assertEqual(c is None, b is None)
                if c is not None:
                    self.assertEqual(c.end-c.start, 70)
                    self.assertIn(c.center, trace.centers[trace.eligible])
        with self.assertRaises(ValueError):
            compare(self.x, None)
        with self.assertRaises(ValueError):
            compare([np.nan], None)

    def test_blocked_reference_is_not_recovered(self):
        x = np.r_[np.zeros(1600), self.x]
        trace, out = compare(x, localize(x)["early"])
        for c in out.values():
            self.assertEqual(classify(trace, c, (40, 90)), "both")

    def test_retention_and_gains_are_relative_to_b(self):
        rows = [dict.fromkeys(METHODS, Candidate(20, 90, 1)) for _ in range(4)]
        for row in rows:
            row["B2"] = Candidate(0, 70, 1)
        rows.append(dict.fromkeys(METHODS))
        refs = [{"u": (30, 55), "n": (55, 80)}, {"u": (50, 70)},
                {"u": (30, 60)}, {}, {"u": (30, 60)}]
        table = {r["method"]: r for r in summarize(rows, refs, "test")}
        r = table["B2"]
        self.assertEqual((r["refs"], r["windows"], r["paired"], r["missing"]), (4, 4, 3, 1))
        self.assertEqual((r["retained"], r["gained"], r["lost"]), (1, 1, 1))
        self.assertEqual((table["B"]["in_n"], r["in_n"], r["early"]), (1, 0, 1))
        self.assertEqual(r["hits"], table["B"]["hits"]+r["gained"]-r["lost"])
        with self.assertRaises(ValueError):
            list(summarize(rows, refs[:-1], "invalid"))

    def test_reject_altered_readers_before_prediction(self):
        with TemporaryDirectory() as tmp, patch("scripts.benchmark_uno_compression.predict") as predict:
            root = Path(tmp)
            (root/"lock.json").write_text("{}")
            with self.assertRaises(ValueError):
                run(root, root, root/"out")
            predict.assert_not_called()
            self.assertFalse((root/"out").exists())
