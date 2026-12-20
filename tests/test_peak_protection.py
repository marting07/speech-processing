"""5.4.2: offline peak guarantees and paired evaluation without private recordings."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_peak_protection as bench
from signal_lab import peak_protection as dsp
from signal_lab import vocoder, vocoder_audit


def rows(name):
    with (bench.ROOT/"docs"/f"vocoder_{name}_542.csv").open() as f:
        return list(csv.DictReader(f))


class PeakProtectionTests(unittest.TestCase):
    def test_identity_silence_ceiling_and_invalid_input(self):
        for method in (dsp.global_attenuation, dsp.local_limiting):
            for x in (np.zeros(101), np.array([-1., -.5, -0., 0., 1.])):
                x.flags.writeable = False
                out = method(x)
                self.assertFalse(np.shares_memory(x, out))
                np.testing.assert_array_equal(out, x)
            for x in ([], [[1]], [np.nan], [-np.inf], [1j]):
                with self.assertRaises(ValueError):
                    method(x)

    def test_global_minimal_gain(self):
        x = np.array([1., -2., .25, 0., 1.5])
        actual = dsp.global_attenuation(x)
        np.testing.assert_array_equal(actual, x/2)
        self.assertGreater(np.max(abs(x*np.nextafter(.5, 1.))), 1.)
        bench.check(x, actual)

    def test_local_support_and_half_cosine(self):
        x = np.full(250, .5)
        x[55] = -2.
        out = dsp.local_limiting(x)
        self.assertEqual(out[55], -1.)
        np.testing.assert_array_equal(out[:16], x[:16])
        np.testing.assert_array_equal(out[215:], x[215:])
        self.assertAlmostEqual(out[35], .375)
        self.assertAlmostEqual(out[135], .375)
        gain = out/x
        self.assertTrue(np.all(np.diff(gain[15:56]) <= 0))
        self.assertTrue(np.all(np.diff(gain[55:216]) >= 0))
        bench.check(x, out)

    def test_overlaps_take_minimum_not_product(self):
        x = np.full(240, .5)
        first, second = x.copy(), x.copy()
        first[30], second[60] = 3., -1.5
        x[30], x[60] = first[30], second[60]
        a = dsp.local_limiting(first)/first
        b = dsp.local_limiting(second)/second
        out = dsp.local_limiting(x)
        np.testing.assert_allclose(out, x*np.minimum(a, b), rtol=1e-14)
        self.assertGreater(abs(out[50]), abs(x[50]*a[50]*b[50]))
        bench.check(x, out)

    def test_edges_dense_and_just_over(self):
        for x in (np.array([1.01]), np.array([-2., 0., 2.]), np.full(100, np.nextafter(1., 2.)),
                  np.linspace(-4., 4., 811), np.array([-32768, 4], dtype=np.int16)):
            copy = x.copy()
            for method in (dsp.global_attenuation, dsp.local_limiting):
                out = method(x)
                bench.check(x.astype(float), out)
                self.assertEqual(np.max(abs(out)), 1.)
                np.testing.assert_array_equal(x, copy)

    def test_distinguish_losses_gains_and_abstentions(self):
        hz = np.array([100., np.nan, 200., 200., np.nan])
        before = np.array([120., 100., 100., np.nan, np.nan])
        result = bench.pitch_metrics(hz, before, np.array([100., 100., 100., np.nan, 100.]))
        self.assertEqual((result["targets"], result["hits"], result["lost"], result["gained"]),
                         (4, 1, 2, 1))
        self.assertEqual((result["detection_changes"], result["paired"]), (2, 2))
        self.assertAlmostEqual(result["max_cents"], 1200.)

    def test_level_transition_is_invariant_to_uniform_gain(self):
        y = np.full(240, .5)
        y[75] = 2.
        p = vocoder.Parameters(len(y), np.zeros((3, 12)), np.array([0., 115., 0.]),
                               vocoder.levels(y))
        original = vocoder.Synthesis(y, y, y)
        ref = vocoder_audit.transition_diagnostics(y, p, original)
        uniform = bench.transitions(y, p, original, dsp.global_attenuation(y), ref)
        local = bench.transitions(y, p, original, dsp.local_limiting(y), ref)
        for pair in ("UV", "VU"):
            self.assertLess(uniform[pair][2][0], 1e-12)
            self.assertGreater(local[pair][2][0], 1e-3)
            self.assertTrue(local[pair][3][0])

    def test_frozen_controls_and_new_destination(self):
        bench.verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                bench.run(Path(tmp))
        with (bench.ROOT/"docs/vocoder_peaks_541.csv").open() as stream:
            control = list(csv.DictReader(stream))
        bench.reconcile("peaks", control, True)
        control[-1]["exceeded"] = "99"
        with self.assertRaises(ArithmeticError):
            bench.reconcile("peaks", control, True)

    def test_export_both_tables_to_fresh_directory(self):
        fixtures = ([{"panel": "example", "clips": 2}], [{"pair": "UV", "boundaries": 3}])
        with TemporaryDirectory() as tmp, patch.object(bench, "stimuli", return_value=()), \
                patch.object(bench, "conditions", return_value=()), \
                patch.object(bench, "tables", return_value=fixtures), patch("builtins.print"):
            output = Path(tmp)/"new"
            bench.run(output)
            for name, expected in zip(("protection", "boundaries"), fixtures, strict=True):
                with (output/f"vocoder_{name}_542.csv").open() as f:
                    self.assertEqual(list(csv.DictReader(f)),
                                     [{k: str(v) for k, v in expected[0].items()}])
            with self.assertRaises(FileExistsError):
                bench.run(output)

    def test_published_aggregates(self):
        table = rows("protection")
        detail = rows("boundaries")
        self.assertEqual(len(table), 33)
        self.assertEqual(len(detail), 9*len(table))
        stats = {(r["panel"], r["subset"], r["method"]): r for r in table}
        self.assertEqual(len(stats), len(table))
        self.assertEqual(stats["combined", "all", "5.4"]["clips"], "820")
        self.assertEqual(stats["combined", "over", "5.4"]["exceeded"], "34")
        self.assertEqual(stats["combined", "over", "5.4"]["runs"], "13")
        for (panel, subset, method), r in stats.items():
            ref = stats[panel, subset, "5.4"]
            self.assertEqual(int(r["hits"]), int(ref["hits"])+int(r["gained"])-int(r["lost"]))
            self.assertEqual(r["targets"], ref["targets"])
            if method != "5.4":
                self.assertEqual((r["over"], r["runs"], r["exceeded"]), ("0", "0", "0"))
                self.assertLessEqual(float(r["peak"]), 1.)
                self.assertEqual(r["affected"], ref["over"])
            group = [d for d in detail if (d["panel"], d["subset"], d["method"])
                     == (panel, subset, method)]
            self.assertEqual({d["pair"] for d in group}, set(vocoder_audit.PAIRS))
            self.assertEqual(sum(int(d["boundaries"]) for d in group),
                             int(r["samples"])//80-int(r["clips"]))
            if method == "global":
                self.assertEqual(r["preserved"], "1")
                self.assertEqual(sum(int(d["changed"]) for d in group), 0)
