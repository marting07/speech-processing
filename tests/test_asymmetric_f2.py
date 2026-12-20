"""4.8.5: directionality, parity and safety of the experimental smoother."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_asymmetric_f2 as bench
from signal_lab.asymmetric_f2 import asymmetric, smooth_f2, validated
from signal_lab.formant_history import diagnose, forward
from signal_lab.formant_tracking import _smooth_run, smooth
from signal_lab.smoothing_context import DT, EPS


class TestAsymmetricF2(unittest.TestCase):
    def setUp(self):
        self.hz = np.tile([420., 1300., 2500.], (10, 1))
        self.hz[:, 1] += np.arange(10)*32.
        self.bw = np.full_like(self.hz, 150.)
        self.bw[2:5, 1] = [15., 310., 700.]

    def audited(self):
        trace = (self.hz, self.bw, *diagnose(self.hz, self.bw))
        return validated(trace), trace[2]

    def test_no_jump_and_exact_threshold(self):
        self.hz[4:, 2] += 350.
        self.hz.setflags(write=False)
        self.bw.setflags(write=False)
        result, _ = self.audited()
        np.testing.assert_allclose(result.final, smooth(self.hz, self.bw, DT), atol=EPS, rtol=0)
        self.assertFalse(result.resets.any())

    def test_jump_blocks_only_backward_information(self):
        self.hz[4:, 2] += 350.01
        result, paths = self.audited()
        np.testing.assert_array_equal(result.resets[3], [True, False, True])
        np.testing.assert_allclose(result.final[:4], paths["shared"].final[:4], atol=EPS, rtol=0)
        np.testing.assert_allclose(result.final[4:], paths["spare_f2"].final[4:], atol=EPS, rtol=0)
        self.assertGreater(abs(result.final[4, 1]-paths["shared"].final[4, 1]), EPS)
        self.hz[4:, 1] += 180.
        self.bw[4:, 1] = 240.
        changed, other = self.audited()
        np.testing.assert_array_equal(result.final[:4], changed.final[:4])
        self.assertGreater(abs(other["spare_f2"].final[3, 1]-paths["spare_f2"].final[3, 1]), 1.)

    def test_multiple_joins_use_all_past_not_next_segment(self):
        self.hz[3:6, 2] += 480.
        result, paths = self.audited()
        for a, b in ((0, 3), (3, 6), (6, 10)):
            prefix = _smooth_run(self.hz[:b], self.bw[:b], DT)
            np.testing.assert_allclose(result.final[a:b, 1], prefix[a:b, 1], atol=EPS, rtol=0)
        self.assertGreater(abs(result.final[4, 1]-paths["spare_f2"].final[4, 1]), EPS)
        self.assertGreater(abs(result.final[4, 1]-paths["shared"].final[4, 1]), EPS)

    def test_every_edge_gated_is_forward_only(self):
        y, bw = self.hz[:, 1], self.bw[:, 1]
        filtered, final = smooth_f2(y, bw, np.ones(9, bool))
        np.testing.assert_allclose(filtered, forward(y, bw)[:, 4], atol=EPS, rtol=0)
        np.testing.assert_array_equal(final, filtered)
        with self.assertRaises(ValueError):
            smooth_f2(y, bw, np.ones(10, bool))

    def test_other_jumps_and_gaps_stop_both_passes(self):
        self.hz[2:, 2] += 480
        self.hz[5:, [0, 2]] -= [0, 480]
        self.hz[5:, 0] += 380
        self.hz[7, :] = np.nan
        self.hz[9, 1] += 380
        result, _ = self.audited()
        np.testing.assert_array_equal(result.resets[[4, 8]], True)
        self.assertTrue(np.isnan(result.final[7]).all())
        expected = smooth(self.hz, self.bw, DT)
        np.testing.assert_allclose(result.final[5:], expected[5:], atol=EPS, rtol=0, equal_nan=True)

    def test_invalid_width_and_singletons(self):
        self.bw[1::2, 1] = 0
        result, _, filtered = asymmetric(self.hz, self.bw)
        np.testing.assert_array_equal(result.final[::2], self.hz[::2])
        self.assertTrue(np.isnan(filtered[1::2]).all())
        self.assertFalse(result.fallback.any())
        with self.assertRaises(ValueError):
            asymmetric(self.hz, self.bw[:3])

    def test_invalid_recombination_falls_back_to_whole_dp_triple(self):
        self.hz[:5, 1] = 1100.
        self.hz[5:, 1] = 1400.
        self.hz[5:, 0] = 1200.
        self.hz[:5, 0] = 900.
        self.hz[5:, 2] += 480.
        self.bw[5:, 1] = 600.
        result, raw, _ = asymmetric(self.hz, self.bw)
        self.assertLess(raw[5, 1]-raw[5, 0], 180.)
        self.assertTrue(result.fallback[5])
        np.testing.assert_array_equal(result.final[5], self.hz[5])

    def test_context_partition_and_joint_outcome(self):
        self.hz[3:6, 2] += 400.
        trace = (self.hz, self.bw, *diagnose(self.hz, self.bw))
        paths = dict(**trace[2], asymmetric=validated(trace))
        groups = defaultdict(Counter)
        bench.contexts(groups, "D", "10", "i", "transition", trace, paths,
                       np.ones(10, bool), self.hz)
        for name in bench.CONTROLS:
            items = [r for r in bench.context_rows(groups)
                     if r["control"] == name and r["cohort"] == "i10_transition"]
            self.assertEqual({r["context"]: r["detected"] for r in items},
                             {"future": 3, "both": 3, "past": 4})
            self.assertEqual(sum(r["joint_kept"] for r in items), 10)

    def test_frozen_chain_and_no_overwrite(self):
        bench.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(Path(tmp))
