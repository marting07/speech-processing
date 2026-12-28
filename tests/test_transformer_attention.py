"""T.2 attention invariants, no recordings or fitted weights."""
import unittest

import numpy as np

from experiments.transformer_attention import scaled_dot_product, self_attention
from scripts.benchmark_transformer_t2 import run


class AttentionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(2, 5, 4))
        self.matrices = tuple(rng.normal(size=(4, d)) for d in (3, 3, 2))
        self.valid = np.array([[False, True, False, True, True], [True, False, False, False, False]])

    def test_manual_scaled_logits(self):
        q = np.eye(2)[None]*np.sqrt(2.)
        k = np.eye(2)[None]*np.log(3.)
        y, a = scaled_dot_product(q, k, [[[2], [6]]], [[True, True]])
        np.testing.assert_allclose(a, [[[.75, .25], [.25, .75]]], atol=1e-14)
        np.testing.assert_allclose(y, [[[3], [5]]], atol=1e-14)

    def test_ties_extremes_and_silence(self):
        q = np.array([[[1.], [0.], [-1.]]])
        k = np.array([[[1e4], [1e4], [-1e4]]])
        y, a = scaled_dot_product(q, k, q, [[True]*3])
        np.testing.assert_allclose(a, [[[.5, .5, 0], [1/3]*3, [0, 0, 1]]])
        np.testing.assert_allclose(y[0, :, 0], [.5, 0, -1])
        y, a = self_attention(np.zeros_like(self.x), *self.matrices, self.valid)
        self.assertFalse(y.any())
        np.testing.assert_allclose(a[0, 1], [0, 1/3, 0, 1/3, 1/3])
        self.assertEqual(a[1, 0, 0], 1)

    def test_interior_padding_and_immutability(self):
        args = (self.x, *self.matrices, self.valid)
        for array in args:
            array.setflags(write=False)
        for causal in (False, True):
            y, a = self_attention(*args, causal=causal)
            altered = self.x.copy()
            altered[~self.valid] = np.finfo(float).max
            output, weights = self_attention(altered, *self.matrices, self.valid, causal=causal)
            np.testing.assert_array_equal(output, y)
            np.testing.assert_array_equal(weights, a)
            self.assertFalse(y[~self.valid].any())
            self.assertFalse(a[~self.valid].any())
            self.assertFalse(a.swapaxes(1, 2)[~self.valid].any())
            for i, mask in enumerate(self.valid):
                single, w = self_attention(self.x[i, mask][None], *self.matrices,
                                           np.ones((1, mask.sum()), bool), causal=causal)
                np.testing.assert_allclose(y[i, mask], single[0], atol=1e-12)
                np.testing.assert_allclose(a[i, mask][:, mask], w[0], atol=1e-12)

    def test_future_and_sequence_permutation(self):
        valid = np.ones_like(self.valid)
        y, a = self_attention(self.x, *self.matrices, valid, causal=True)
        changed = self.x.copy()
        changed[:, 3:] *= -17
        z, b = self_attention(changed, *self.matrices, valid, causal=True)
        np.testing.assert_array_equal(y[:, :3], z[:, :3])
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        self.assertFalse(np.triu(a, 1).any())
        np.testing.assert_array_equal(a[:, 0, 0], [1., 1.])
        y, a = self_attention(self.x, *self.matrices, self.valid)
        order = [2, 1, 4, 0, 3]
        z, b = self_attention(self.x[::-1, order], *self.matrices, self.valid[::-1, order])
        np.testing.assert_allclose(z, y[::-1, order], atol=1e-12)
        np.testing.assert_allclose(b, a[::-1, order][:, :, order], atol=1e-12)

    def test_fail_closed(self):
        x, mask = self.x, self.valid
        q, k, v = self.matrices
        for args in ((x[0], q, k, v, mask), (x, q, k[:, :2], v, mask),
                     (x, q, k, v[:3], mask), (x, q, k, v, mask.astype(int)),
                     (x, q, k, v, mask[0]), (x, q, k, v, np.zeros_like(mask)),
                     (x, q, k, v, np.stack((mask[0], np.zeros(5, bool)))),
                     (x[:, :0], q, k, v, mask[:, :0]), (x, q*float("nan"), k, v, mask),
                     (x.astype(complex), q, k, v, mask), (x, q, k, v*float("inf"), mask)):
            with self.assertRaises(ValueError):
                self_attention(*args)
        with self.assertRaises(ValueError):
            self_attention(x, q, k, v, mask, causal=1)
        with self.assertRaises(ValueError):
            scaled_dot_product(x, x[:, :2], x, mask)
        with self.assertRaises(ValueError):
            scaled_dot_product(x*1e200, x*1e200, x, mask)

    def test_synthetic_oracle(self):
        report = run()
        self.assertEqual(report["sequences"], 60)
        self.assertEqual(len(report["batches"]), 12)
        self.assertEqual({(r["features"], r["seed"], r["causal"]) for r in report["batches"]},
                         {(f, s, c) for f in ("mfcc", "log_mel") for s in (17, 29, 47)
                          for c in (False, True)})
        for row in report["batches"]:
            self.assertEqual(row["lengths"], [1, 21, 39, 51, 63])
        self.assertLessEqual(report["worst"]["row_sum"], 1e-12)
        self.assertLessEqual(max(report["worst"].values()), 1e-10)
