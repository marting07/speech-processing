"""5.4.1 audit controls, independent of the private corpus."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import audit_vocoder as report
from signal_lab import vocoder, vocoder_audit as audit
from signal_lab.controlled_speech import ONSET, stimuli


def example(raw, target, hz):
    raw = np.asarray(raw, dtype=float)
    target = np.array(target, dtype=float)
    p = vocoder.Parameters(len(raw), np.zeros((len(target), 12)), np.array(hz), target)
    gains = target/np.maximum(vocoder.levels(raw), 1e-8)
    y = raw*np.interp(np.arange(len(raw)), p.centers, gains)
    return p, vocoder.Synthesis(np.zeros(len(raw)), raw, y)


def read(name):
    with (report.ROOT/"docs"/f"vocoder_{name}_541.csv").open() as f:
        return list(csv.DictReader(f))


class VocoderAuditTests(unittest.TestCase):
    def test_strict_threshold_and_runs_across_block_edge(self):
        np.testing.assert_array_equal(audit.runs([1, 1, 0, 1, 0, 1, 1, 1]), [2, 1, 3])
        self.assertEqual(len(audit.runs([])), 0)
        p, result = example(np.ones(160), [1., 1.], [0., 120.])
        row = audit.peak_diagnostics(np.ones(160), p, result)
        self.assertEqual((row["runs"], row["exceeded"]), (0, 0))
        x = np.zeros(160)
        x[78:82] = 2
        p, result = example(x, vocoder.levels(x), [0., 120.])
        row = audit.peak_diagnostics(x, p, result)
        self.assertEqual((row["runs"], row["exceeded"], row["longest"]), (1, 4, 4))
        self.assertTrue(row["near"])
        self.assertEqual(row["state"], "U")
        self.assertTrue(row["own_over"])

    def test_interpolation_creates_peak_with_equal_target_levels(self):
        x = np.full(160, .5)
        raw = np.r_[np.ones(80), np.full(80, 5.)]
        p, result = example(raw, [.5, .5], [0, 120])
        row = audit.peak_diagnostics(x, p, result)
        self.assertGreater(row["peak"], 1.)
        self.assertFalse(row["own_over"])
        self.assertAlmostEqual(row["own_at_peak"], .5)
        self.assertAlmostEqual(row["crest"], 1.)
        self.assertEqual(row["state"], "V")
        self.assertAlmostEqual(row["uplift"], row["peak"]-.5)
        result.output[0] += 1e-9
        with self.assertRaises(ArithmeticError):
            audit.peak_diagnostics(x, p, result)

    def test_own_gain_can_create_new_peak(self):
        raw = np.zeros(160)
        raw[79] = 1
        raw[80:] = 1
        p, result = example(raw, [.15, .01], [120., 0.])
        row = audit.peak_diagnostics(np.zeros(160), p, result)
        summary = report.summarize_peaks("control", [row])
        self.assertEqual((summary["output_over"], summary["own_new"]), (0, 1))
        self.assertIsNone(summary["median_crest"])

    def test_directional_changes_and_silent_partial_tail(self):
        x = np.r_[np.ones(80), np.full(80, .5), np.ones(80), np.zeros(13)]
        p, result = example(np.ones(len(x)), [1., .5, 1., 0.], [0., 123., 0., 0.])
        transitions = audit.transition_diagnostics(x, p, result)
        self.assertEqual(set(transitions), set(audit.PAIRS))
        self.assertEqual(sum(len(group[0]) for group in transitions.values()), 3)
        self.assertAlmostEqual(transitions["UV"][2][0], 20*np.log10(2))
        self.assertAlmostEqual(transitions["VU"][0][0], .5)
        self.assertEqual(len(transitions["US"][2]), 0)
        self.assertEqual(len(transitions["US"][0]), 1)
        summary = list(report.summarize_transitions("test", [transitions]*2))
        self.assertEqual(sum(row["boundaries"] for row in summary), 6)
        self.assertEqual(sum(row["active"] for row in summary), 4)
        self.assertEqual(audit.peak_diagnostics(x, p, result)["silent_nonzero"], 1)

    def test_attack_removal_retains_noise_and_mask(self):
        it = stimuli()
        _, _, clean = next(it)
        _, _, x = next(it)
        p = vocoder.unpack(vocoder.encode(x))
        with patch.object(audit, "track_robust", wraps=audit.track_robust) as tracker:
            original, control, missed = audit.attack_diagnostics(x, clean, p, ONSET)
        passed = tracker.call_args.args[0][120:-120]
        np.testing.assert_array_equal(passed[:ONSET], x[:ONSET])
        np.testing.assert_array_equal(passed[ONSET:], x[ONSET:]-clean[ONSET:])
        np.testing.assert_array_equal(original[:-2], control[:-2])
        np.testing.assert_array_equal(missed, p.hz[8:10] == 0)
        with self.assertRaises(ValueError):
            audit.attack_diagnostics(x, clean, p, ONSET+1)

    def test_attack_counts_grouped_without_joining_clips(self):
        a = np.array([True, False, True, True])
        b = np.array([True, True, False, True])
        items = [(kind, (a, b, np.array([False, True]))) for kind in ("frication", "burst")]
        row = next(report.summarize_attacks("fixture", items))
        self.assertEqual((row["runs"], row["longest"], row["affected"]), (4, 2, 2))
        self.assertEqual((row["suppressed"], row["retained"], row["new"]), (2, 4, 2))

    def test_controls_and_destinations(self):
        report.verify()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                report.run(Path(tmp))
        with (report.ROOT/"docs/vocoder_54.csv").open() as f:
            historical = list(csv.DictReader(f))
        for row in historical:
            for field in ("raw_error", "output_error"):
                row[field] = float(row[field])
        report.reconcile(historical, True)
        historical[-1]["output_error"] += .01
        with self.assertRaises(ArithmeticError):
            report.reconcile(historical, True)

    def test_published_denominators(self):
        peaks, attacks, transitions = (read(key) for key in ("peaks", "attacks", "transitions"))
        self.assertEqual((len(peaks), len(attacks), len(transitions)), (5, 108, 45))
        with (report.ROOT/"docs/vocoder_54.csv").open() as f:
            original = {r["panel"]: r for r in csv.DictReader(f) if r["vowel"] == "all"}
        for row in peaks:
            label = row["panel"]
            n = int(row["output_over"])
            self.assertEqual(n, int(row["own_removed"])+int(row["own_persist"]))
            self.assertEqual(n, sum(int(row[key]) for key in ("peak_v", "peak_u", "peak_s")))
            group = [r for r in transitions if r["panel"] == label]
            self.assertEqual({r["pair"] for r in group}, set(audit.PAIRS))
            self.assertEqual(sum(int(r["boundaries"]) for r in group),
                             int(row["samples"])//80-int(row["clips"]))
            if label != "synthetic":
                self.assertEqual(row["output_over"], original[label]["output_over"])
                self.assertEqual(row["silent"], original[label]["silent"])
        for r in attacks:
            self.assertEqual(int(r["activations"]), int(r["suppressed"])+int(r["retained"]))
            if r["block"] not in ("all", "7", "8"):
                self.assertEqual((r["suppressed"], r["new"]), ("0", "0"))
            if r["block"] == r["onset"] == "all" and r["panel"] != "synthetic":
                self.assertEqual(r["activations"], original[r["panel"]]["false_voiced"])
