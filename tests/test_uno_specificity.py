"""Synthetic 4.4.8 controls. Do not require audio files or reader marks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_uno_specificity import analyze, consistent, run, summarize
from scripts.prepare_uno_specificity import prepare
from signal_lab.uno_specificity import WIDTHS, measure, pairs


class SpecificityTests(unittest.TestCase):
    def test_matched_distances_and_adjacent_windows(self):
        parts = pairs(1600, (10, 80), (110, 180), 20)
        self.assertEqual(parts["transition"], (slice(480, 640), slice(880, 1040)))
        self.assertEqual(parts["source_matched"], (slice(80, 240), slice(480, 640)))
        self.assertEqual(parts["target_matched"], (slice(880, 1040), slice(1280, 1440)))
        for name, (a, b) in parts.items():
            self.assertEqual(b.start-a.stop, 0 if "adjacent" in name else 240)

    def test_no_repair_or_label_imputation(self):
        self.assertEqual(set(pairs(800, (0, 40), None, 20)), {"source_adjacent"})
        self.assertEqual(set(pairs(800, None, (40, 80), 20)), {"target_adjacent"})
        overlap = pairs(800, (0, 41), (40, 90), 20)
        self.assertNotIn("transition", overlap)
        self.assertNotIn("source_matched", overlap)
        self.assertNotIn("transition", pairs(800, (0, 19), (45, 65), 20))
        with self.assertRaises(ValueError):
            pairs(800, (0, 25), (45, 101), 20)

    def test_level_drop_is_not_a_relative_drop(self):
        x = np.sin(2*np.pi*625*np.arange(160)/8000)
        parts = pairs(640, (0, 40), (40, 80), 20)
        values = measure(np.concatenate([x, x, .5*x, .5*x]), parts)
        db, pp = values["transition"]
        self.assertAlmostEqual(db, -6.020599913)
        self.assertAlmostEqual(pp, 0.)
        self.assertAlmostEqual(values["target_matched"][0], 0.)
        self.assertFalse(measure(np.zeros(640), parts))

    def test_consistency_not_three_marginal_counts(self):
        down, up = (-1., -2.), (1., 1.)
        values = {w: [{"transition": down if w != v else up} for v in WIDTHS]
                  + [{"transition": (-1., 1.)}] for w in WIDTHS}
        row = next(consistent(values))
        self.assertEqual((row["clips"], row["db_down_all"], row["both_down_all"]), (4, 1, 0))

    def test_matched_control_needs_same_clip_in_both_groups(self):
        values = {w: [{"source_adjacent": (-1., -2.), "transition": (-4., -3.)},
                      {"source_adjacent": (-2., -2.)}] for w in WIDTHS}
        values[10][1]["transition"] = (-1., -1.)
        common = [r for r in summarize(values) if r["mode"] == "source_adjacent"
                  and r["scope"] == "common"]
        self.assertEqual([r["paired"] for r in common], [1, 1, 1])
        self.assertEqual(common[0]["delta_db"], -3.)

    def test_coverage_only_ignores_signal_and_protects_output(self):
        cases = {("five", "un", "agreement"): [(np.full(800, np.nan), (0, 40), (50, 70))]}
        counts, metrics, signs = analyze(cases, True)
        self.assertEqual(len(counts), 3)
        self.assertEqual((metrics, signs), ([], []))
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"readers.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "4.4.8 readings"):
                run(Path(tmp), Path(tmp)/"new")
            with self.assertRaises(FileExistsError):
                prepare(Path(tmp))
            with self.assertRaises(FileExistsError):
                run(Path(tmp), Path(tmp))
