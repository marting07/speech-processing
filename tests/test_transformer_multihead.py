"""T.3 invariants with fixed artificial inputs."""
from itertools import product
from math import cos, sin
import unittest

import numpy as np

from experiments.transformer_attention import self_attention
from experiments.transformer_multihead import multi_head_attention, sinusoidal_positions
from scripts.benchmark_transformer_t3 import run


class MultiHeadTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(101)
        self.x = rng.normal(size=(2, 6, 8))
        self.w = tuple(rng.normal(size=(8, 8))/np.sqrt(8) for _ in range(4))
        self.mask = np.array([[False, True, True, False, True, True],
                              [True, False, False, False, False, False]])
        for a in (self.x, *self.w, self.mask):
            a.setflags(write=False)

    def test_positions_known_norm_and_odd_width(self):
        pe = sinusoidal_positions(self.mask, 4)
        self.assertFalse(pe[~self.mask].any())
        np.testing.assert_array_equal(pe[0, 1], [0, 1, 0, 1])
        np.testing.assert_allclose(pe[0, 4], [sin(2), cos(2), sin(.02), cos(.02)], atol=1e-14)
        np.testing.assert_allclose((pe[self.mask]**2).sum(axis=1), 2., atol=1e-14)
        odd = sinusoidal_positions(self.mask, 3)
        np.testing.assert_allclose(odd[0, 2], [sin(1), cos(1), sin(1/10000**(2/3))], atol=1e-14)

    def test_one_head_parity(self):
        for causal in (True, False):
            x = self.x+sinusoidal_positions(self.mask, 8)
            y, a = self_attention(x, *self.w[:3], self.mask, causal=causal)
            z, b = multi_head_attention(x, *self.w[:3], np.eye(8), self.mask,
                                        heads=1, causal=causal)
            np.testing.assert_allclose(z, y, atol=1e-12, rtol=0)
            np.testing.assert_allclose(b[:, 0], a, atol=1e-12, rtol=0)

    def test_head_permutation_compensated_by_output_rows(self):
        y, a = multi_head_attention(self.x, *self.w, self.mask, heads=4)
        order = [3, 1, 0, 2]
        columns = np.arange(8).reshape(4, 2)[order].ravel()
        w = [m[:, columns] for m in self.w[:3]]+[self.w[3][columns]]
        z, b = multi_head_attention(self.x, *w, self.mask, heads=4)
        np.testing.assert_allclose(z, y, atol=1e-12, rtol=0)
        np.testing.assert_allclose(b, a[:, order], atol=1e-12, rtol=0)

    def test_holes_and_batch_isolation(self):
        x = self.x+sinusoidal_positions(self.mask, 8)
        x[~self.mask] = np.finfo(float).max
        for causal in (False, True):
            y, a = multi_head_attention(x, *self.w, self.mask, heads=2, causal=causal)
            self.assertEqual(a.shape, (2, 2, 6, 6))
            self.assertFalse(y[~self.mask].any())
            for i, mask in enumerate(self.mask):
                valid = np.ones((1, mask.sum()), bool)
                compact = self.x[i, mask][None]+sinusoidal_positions(valid, 8)
                z, b = multi_head_attention(compact, *self.w, valid, heads=2, causal=causal)
                np.testing.assert_allclose(y[i, mask], z[0], atol=1e-12, rtol=0)
                np.testing.assert_allclose(a[i][:, mask][:, :, mask], b[0], atol=1e-12, rtol=0)
                self.assertFalse(a[i][:, ~mask].any())
                self.assertFalse(a[i][:, :, ~mask].any())

    def test_causal_prefix(self):
        x = self.x+sinusoidal_positions(self.mask, 8)
        y, a = multi_head_attention(x, *self.w, self.mask, heads=4, causal=True)
        z, b = multi_head_attention(x[:, :3], *self.w, self.mask[:, :3], heads=4, causal=True)
        np.testing.assert_allclose(y[:, :3], z, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a[:, :, :3, :3], b, atol=1e-12, rtol=0)
        self.assertFalse(np.triu(a, 1).any())

    def test_reverse_valid_order(self):
        valid = np.ones_like(self.mask)
        for positions in (False, True):
            pe = sinusoidal_positions(valid, 8) if positions else 0.
            y, _ = multi_head_attention(self.x+pe, *self.w, valid, heads=2)
            z, _ = multi_head_attention(self.x[:, ::-1]+pe, *self.w, valid, heads=2)
            error = np.max(np.abs(y-z[:, ::-1]))
            if positions:
                self.assertGreater(error, 1e-10)
            else:
                self.assertLessEqual(error, 1e-10)

    def test_reject_invalid(self):
        for h in (0, -2, 3, True, 2.):
            with self.assertRaises(ValueError):
                multi_head_attention(self.x, *self.w, self.mask, heads=h)
        for width in (False, 0, -2, 2.5):
            with self.assertRaises(ValueError):
                sinusoidal_positions(self.mask, width)
        for mask in (np.zeros_like(self.mask), self.mask.astype(int), self.mask[0], self.mask[:, :0]):
            with self.assertRaises(ValueError):
                sinusoidal_positions(mask, 8)
            with self.assertRaises(ValueError):
                multi_head_attention(self.x, *self.w, mask, heads=2)
        for wo in (self.w[3][:, :1], self.w[3]*np.nan):
            with self.assertRaises(ValueError):
                multi_head_attention(self.x, *self.w[:3], wo, self.mask, heads=2)
        with self.assertRaises(ValueError):
            multi_head_attention(self.x*1e200, *self.w, self.mask, heads=2)

    def test_complete_synthetic_grid(self):
        report = run()
        grid = {(r["seed"], r["features"], r["heads"], r["positional"], r["causal"])
                for r in report["batches"]}
        expected = product((17, 29, 47), ("log_mel", "mfcc"), (1, 2, 4), (False, True), (False, True))
        self.assertEqual(grid, set(expected))
        self.assertEqual(len(report["batches"]), 72)
        self.assertEqual(report["sequences"], 360)
        self.assertLessEqual(report["worst"]["row_sum"], 1e-12)
        self.assertLessEqual(max(report["worst"].values()), 1e-10)
