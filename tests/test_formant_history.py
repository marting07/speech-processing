"""Independent controls for the F2 history audit."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_formant_history as audit
from scripts.summarize_history_edges import aggregate
from signal_lab.formant_history import DT, components, diagnose, exposure, forward, isolated
from signal_lab.formant_tracking import _smooth_run


class TestFormantHistory(unittest.TestCase):
    def setUp(self):
        self.hz = np.tile([400., 1400., 2500.], (9, 1))
        self.hz[:, 1] += np.arange(9)*30.
        self.hz[3:, 2] += 410
        self.bw = np.full_like(self.hz, 150.)

    def test_no_prediction_on_restart_and_prefix_parity(self):
        self.bw[2:5, 1] = [10., 300., 800.]
        log = forward(self.hz[:, 1], self.bw[:, 1])
        self.assertTrue(np.isnan(log[0, :4]).all())
        self.assertEqual(log[1, 0], self.hz[0, 1])
        self.assertEqual(log[1, 1], 30.)
        self.assertAlmostEqual(log[1, 2], 900+1e6*DT**2+4e9*DT**4/4+900)
        for j in range(1, len(log)):
            prediction, innovation, s, gain, filtered = log[j]
            self.assertGreater(s, 0.)
            self.assertAlmostEqual(prediction+gain*innovation, filtered)
            self.assertAlmostEqual(_smooth_run(self.hz[:j+1], self.bw[:j+1], DT)[-1, 1],
                                   filtered, places=8)

    def test_single_cut_matches_keep_and_no_future_in_filter(self):
        paths, base, keep, joins = diagnose(self.hz, self.bw)
        j, = joins
        self.assertEqual((j.start, j.edge, j.stop), (0, 3, 9))
        np.testing.assert_array_equal(j.final, paths["spare_f2"].final)
        self.assertTrue(np.isnan(base.innovation[3]))
        self.assertEqual(j.innovation, keep.innovation[3])
        self.assertEqual(exposure(base, keep, 2), "future")
        self.assertEqual(exposure(base, keep, 3), "past")
        effect = components(base, keep, paths, 2)
        self.assertEqual(effect["forward_delta"], 0.)
        self.assertGreater(abs(effect["backward_delta"]), 1e-8)

    def test_isolated_does_not_remove_two_edges(self):
        self.hz[6:, 2] -= 410
        _, base, keep, joins = diagnose(self.hz, self.bw)
        self.assertEqual(exposure(base, keep, 4), "both")
        self.assertEqual([(j.start, j.edge, j.stop) for j in joins], [(0, 3, 6), (3, 6, 9)])
        for j in joins:
            w = slice(j.start, j.stop)
            np.testing.assert_array_equal(j.final[:, 1], _smooth_run(self.hz[w], self.bw[w], DT)[:, 1])
        self.assertNotEqual(joins[1].prediction, keep.prediction[6])

    def test_holes_and_other_roles_block_history(self):
        self.hz[1] = np.nan
        self.hz[5:, 0] += 370
        self.hz[5:, 2] -= 410
        _, base, keep, joins = diagnose(self.hz, self.bw)
        self.assertEqual([(j.start, j.stop) for j in joins], [(2, 5)])
        self.assertEqual(exposure(base, keep, 6), "none")
        with self.assertRaises(ValueError):
            exposure(base, keep, 1)
        with self.assertRaises(ValueError):
            isolated(self.hz, self.bw, base, 5)

    def test_strict_cut_band_and_inclusive_hits(self):
        self.hz[3:, 2] -= 60
        self.assertFalse(diagnose(self.hz, self.bw)[3])
        self.assertEqual([audit.band(z) for z in (1, 1.01, 2, 2.01)],
                         ["low", "mid", "mid", "high"])
        self.assertEqual(audit.outcome(900, 1100, 1000), "kept")
        self.assertEqual(audit.outcome(899, 900, 1000), "gain")

    def test_edge_outside_region_not_counted_as_border_prediction(self):
        paths, _, _, joins = diagnose(self.hz, self.bw)
        mask = np.arange(9) != 3
        rows = list(audit.edge_rows({}, self.hz, self.bw, paths["shared"], joins, mask, self.hz))
        self.assertEqual([(r["side"], r["frames"]) for r in rows], [("before", 3), ("after", 5)])
        self.assertTrue(all(r["edge_f2"] == "" for r in rows))
        mask[3] = True
        rows = list(audit.edge_rows({}, self.hz, self.bw, paths["shared"], joins, mask, self.hz))
        self.assertEqual(rows[1]["edge_f2"], "kept")

    def test_includes_unchanged_and_missing_controls(self):
        self.hz[7] = np.nan
        trace = (self.hz, self.bw, *diagnose(self.hz, self.bw))
        g, frames, edges = defaultdict(Counter), [], []
        label = dict(path="D", config=1, vowel="i", snr="10", region="transition")
        audit.collect(g, frames, edges, label, trace, np.ones(9, bool), self.hz)
        key = ("D", "i", "10", "transition")
        self.assertEqual(g[key+("all",)]["frames"], 9)
        self.assertEqual(g[key+("all",)]["f2_kept"], 8)
        self.assertEqual(g[key+("missing",)]["frames"], 1)
        self.assertEqual(g[key+("none",)]["frames"], 1)
        self.assertEqual(len(frames), 7)
        with self.assertRaises(ArithmeticError):
            audit.summarize(g)

    def test_protected_outputs(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))

    def split_rows(self):
        paths, _, _, joins = diagnose(self.hz, self.bw)
        label = dict(path="D", config=1, vowel="i", snr="10")
        for part, mask in (("transition", np.arange(9) < 5), ("steady", np.arange(9) >= 5)):
            yield from audit.edge_rows(dict(**label, region=part), self.hz, self.bw,
                                       paths["shared"], joins, mask, self.hz)

    def test_cut_spans_two_regions_but_one_observed_border(self):
        result = aggregate(self.split_rows())
        full, = [r for r in result if (r["cohort"], r["side"], r["band"]) == ("panel", "after", "all")]
        self.assertEqual((full["cuts"], full["frame_pairs"], full["border_n"]), (1, 6, 1))
        self.assertEqual(full["edge_f2_kept"], 1)
        self.assertTrue(all(r["border_n"] == 0 for r in result if r["side"] == "before"))

    def test_reject_duplicate_border_and_mislabeled_innovation(self):
        rows = list(self.split_rows())
        with self.assertRaises(ValueError):
            aggregate(rows+rows)
        with self.assertRaises(ValueError):
            aggregate([dict(rows[0], band="wrong")])
