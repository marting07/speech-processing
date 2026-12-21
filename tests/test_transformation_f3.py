import csv
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_transformation_f3 as report
from signal_lab import transformation_f3 as audit, voice_transform
from signal_lab.controlled_speech import stimuli


def read(name):
    with (report.DOCS/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class FixedPlanTests(unittest.TestCase):
    def test_marks_and_superposition_on_other_wave(self):
        (_, _, dry), _, (_, _, mixture) = islice(stimuli(), 3)
        runs = audit.plan(mixture)
        self.assertTrue(runs)
        result = voice_transform.transform(mixture, formants=.9)
        self.assertLessEqual(audit.check_plan(mixture, runs, result), 1e-10)
        np.testing.assert_allclose(audit.render(dry, runs)+audit.render(mixture-dry, runs),
                                   result.samples, rtol=0, atol=1e-10)
        with self.assertRaises(ArithmeticError):
            audit.check_plan(mixture, (), result)
        with self.assertRaises(ArithmeticError):
            audit.residual(result.samples, result.samples+1e-5)

    def test_no_epochs_and_missing_estimates(self):
        x = np.zeros(2560)
        np.testing.assert_array_equal(audit.render(x, audit.plan(x)), x)
        (median, _), counts, _ = audit.inspect(x, np.array([330, 820, 2350]))
        self.assertTrue(np.isnan(median))
        self.assertEqual((counts["gate"], counts["missing"], counts["hit"]), (14, 14, 0))
        with self.assertRaises(ValueError):
            audit.estimates(np.zeros((13, 3)))

    def test_band_grid_and_power(self):
        x = np.cos(2*np.pi*2000*np.arange(2560)/8000)
        target, high = audit.bands(x, 2000)
        self.assertTrue(np.all(target > 100*high))
        np.testing.assert_allclose(audit.bands(2*x, 2000), 4*audit.bands(x, 2000))
        with self.assertRaises(ValueError):
            audit.bands(x, 3400)

    def test_design_pairing_and_frozen_median(self):
        group = tuple(islice(stimuli(), 3))
        with self.assertRaises(ValueError):
            report.evaluate(group[::-1])
        _, rows, pairs = report.evaluate(group)
        for _, snr, x in group:
            for f in report.SCALES:
                y = voice_transform.transform(x, formants=f).samples
                self.assertAlmostEqual(rows[snr, f][0], report.prior.control.formants(y, 1.)[2])
            if snr is not None:
                self.assertEqual(pairs[snr][0]["frame_nn"], rows[snr, .9][3]["hit"])

    def test_guards(self):
        report.verify()
        with TemporaryDirectory() as path, self.assertRaises(FileExistsError):
            report.run(Path(path))
        rows = read(report.TABLES[0])
        report.check_replay(rows)
        with self.assertRaises(ValueError):
            report.check_replay(rows[:-1])
        rows[0]["pairs"] = "0"
        with self.assertRaises(ArithmeticError):
            report.check_replay(rows)


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.main, self.poles, self.pairs = map(read, report.TABLES)
        self.index = {(r["panel"], r["vowel"]): r for r in self.main if r["formants"] == "0.9"}

    def test_exclusive_failures_and_tracking_balances(self):
        self.assertEqual(len(self.main), 54)
        for row in self.main:
            n = {k: int(v) for k, v in row.items() if v.isdigit()}
            self.assertEqual(n["frames"], 14*n["signals"])
            self.assertEqual(n["frames"]-n["hit"], sum(n[k] for k in audit.REASONS))
            self.assertEqual(n["dp"], n["local"]+n["dp_gain"]-n["dp_drop"])
            self.assertEqual(n["hit"], n["dp"]+n["smooth_gain"]-n["smooth_loss"])
            self.assertTrue(n["stable"] >= n["admitted"] >= n["viable"] >= max(n["local"], n["dp"]))
            self.assertLessEqual(n["wrong_high"]+n["missing"], n["frames"]-n["hit"])

    def test_order_support(self):
        self.assertEqual(len(self.poles), 216)
        for r in self.main:
            orders = [p for p in self.poles if all(p[k] == r[k] for k in ("panel", "formants", "vowel"))]
            self.assertEqual(tuple(int(p["order"]) for p in orders), audit.ORDERS)
            for k in ("stable", "admitted"):
                values = [int(p[k]) for p in orders]
                self.assertTrue(max(values) <= int(r[k]) <= sum(values))

    def test_paired_counts_and_intersections(self):
        self.assertEqual(len(self.pairs), 12)
        for row in self.pairs:
            self.assertLessEqual(max(float(row[k]) for k in ("max_replay", "max_linearity")), 1e-10)
            for prefix, total, hits in (("signal_", "signals", "signal_hits"), ("frame_", "frames", "hit")):
                clean = self.index["clean", row["vowel"]]
                noisy = self.index[row["panel"], row["vowel"]]
                self.assertEqual(row[prefix+"cc"], clean[hits])
                self.assertEqual(row[prefix+"nn"], noisy[hits])
                a, b, both = (int(row[prefix+k]) for k in ("remove_noise", "replace_plan", "both_rescue"))
                self.assertLessEqual(both, min(a, b))
                self.assertLessEqual(a+b-both, int(row[total])-int(noisy[hits]))
