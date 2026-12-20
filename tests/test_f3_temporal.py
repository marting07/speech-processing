import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import audit_f3_temporal as audit
from scripts import summarize_f3_temporal as summary
from signal_lab import f3_temporal as lab
from signal_lab.formant_tracking import smooth
from signal_lab.smoothing_context import DT, forward


class TemporalWidthTests(unittest.TestCase):
    def setUp(self):
        self.hz = np.array([[400., 1600., f] for f in (2380., 2520., 2720., 2680.)])
        self.bw = np.full_like(self.hz, 150.)
        self.b = np.array([55., 190., 420., 300.])
        self.e = np.array([180., 100., 125., 80.])

    def test_all_masks_use_same_orientation(self):
        grid = lab.widths(self.b, self.e, 1)
        for mask, row in enumerate(grid):
            expected = [(self.e if mask & bit else self.b)[j]
                        for j, bit in enumerate((1, 2, 4, 4))]
            np.testing.assert_array_equal(row, expected)

    def test_direct_prefix_and_joint_output(self):
        before = self.bw.copy()
        for i in range(4):
            grid, flags = lab.replay(self.hz, self.bw, self.b, self.e, i)
            for m, sequence in enumerate(lab.widths(self.b, self.e, i)):
                test = self.bw.copy()
                test[:, 2] = sequence
                k = forward(self.hz[:i+1], test[:i+1])
                self.assertAlmostEqual(grid[m, 0], k[2], places=8)
                self.assertEqual(grid[m, 2], smooth(self.hz, test, DT)[i, 2])
                self.assertEqual(grid[m, 0], grid[m ^ 4, 0])
                self.assertEqual(grid[m, 2], self.hz[i, 2] if flags[m] else grid[m, 1])
        np.testing.assert_array_equal(before, self.bw)

    def test_empty_blocks_and_identical_widths(self):
        grid, _ = lab.replay(self.hz[:1], self.bw[:1], self.b[:1], self.e[:1], 0)
        self.assertTrue((grid == self.hz[0, 2]).all())
        grid, _ = lab.replay(self.hz, self.bw, self.b, self.b, 2)
        self.assertTrue((grid == grid[0]).all())

    def test_cut_or_invalid_donor_rejected(self):
        for channel in (0, 1, 2):
            hz = self.hz.copy()
            hz[1, channel] += 351
            with self.assertRaises(ValueError):
                lab.replay(hz, self.bw, self.b, self.e, 1)
        for donor in (self.e[:3], np.zeros(4), self.e*np.nan):
            with self.assertRaises(ValueError):
                lab.widths(self.b, donor, 1)
        with self.assertRaises(ValueError):
            lab.widths(self.b, self.e, 4)

    def test_effects_share_interaction_and_reverse(self):
        masks = np.arange(8)
        values = np.stack([masks & 1, (masks & 6) == 6, masks == 7], axis=1)
        expected = [[1, 0, 1/3], [0, .5, 1/3], [0, .5, 1/3]]
        np.testing.assert_allclose(lab.contributions(values), expected)
        np.testing.assert_allclose(lab.contributions(values[::-1]), -np.array(expected))
        with self.assertRaises(ValueError):
            lab.contributions(values[:7])

    def test_group_reconciliation_and_threshold(self):
        grid = np.full((1, 2, 8, 4), 100.)
        grid[..., 3] = 0
        grid[0, 0, :4, 1:3] = -100.01
        ref = dict(shared=1, b_common=0, b_swap=1, e_swap=1, e_common=1, widths=.5)
        key = ("contrast", "weak", "1", "D", "burst", "8-10", "all")
        masks, effects, pair = summary.summaries(key, grid, ref)
        self.assertEqual((len(masks), len(effects)), (16, 6))
        self.assertEqual(pair["final_future"], .5)
        self.assertEqual(pair["forward_future"], 0)
        with self.assertRaises(ArithmeticError):
            summary.summaries(key, grid, dict(ref, widths=0))

    def test_no_overwrite_or_missing_archive(self):
        audit.verify()
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            audit.run(Path(folder), 1)
        with self.assertRaises(ValueError):
            summary.checked({}, None)
        with self.assertRaises(ArithmeticError):
            audit.validate(((), {}, ()), None)
