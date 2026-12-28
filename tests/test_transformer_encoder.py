"""T.4 encoder controls: mathematical fixtures only."""
import unittest

import numpy as np

from experiments.transformer_encoder import WordEncoder, _cross_entropy
from experiments.transformer_multihead import sinusoidal_positions
from scripts.benchmark_transformer_t4 import run


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.model = WordEncoder(3, 4, width=8, heads=2, hidden=9)
        self.x = np.random.default_rng(38).normal(size=(2, 5, 3))
        self.mask = np.array([[False, True, True, False, True], [True, False, False, False, False]])

    def test_residual_identity_and_pooling(self):
        for key, param in self.model.params.items():
            if key.startswith("block"):
                param.fill(0.)
        logits, frames = self.model.forward(self.x, self.mask)
        expected = self.x @ self.model.params["input"]+sinusoidal_positions(self.mask, 8)
        expected -= expected.mean(axis=-1, keepdims=True)
        expected /= np.sqrt(np.mean(expected**2, axis=-1, keepdims=True)+1e-5)
        expected[~self.mask] = 0.
        np.testing.assert_allclose(frames, expected, atol=1e-12, rtol=0)
        for i, mask in enumerate(self.mask):
            score = expected[i, mask].mean(axis=0) @ self.model.params["classifier"]
            np.testing.assert_allclose(logits[i], score, atol=1e-12, rtol=0)

    def test_nonzero_bias_holes_and_immutability(self):
        for name, value in self.model.params.items():
            if value.ndim == 1:
                value += .2
            value.setflags(write=False)
        self.x[~self.mask] = np.finfo(float).max
        self.x.setflags(write=False)
        self.mask.setflags(write=False)
        y, frames = self.model.forward(self.x, self.mask)
        loss, grads, dx = self.model.loss_and_gradients(self.x, self.mask, [0, 3])
        self.assertFalse(frames[~self.mask].any())
        self.assertFalse(dx[~self.mask].any())
        self.assertEqual(set(grads), set(self.model.params))
        for key, value in grads.items():
            self.assertEqual(value.shape, self.model.params[key].shape)
        individual = []
        for i, mask in enumerate(self.mask):
            compact = self.x[i, mask][None]
            valid = np.ones(compact.shape[:2], bool)
            score, _ = self.model.forward(compact, valid)
            np.testing.assert_allclose(y[i], score[0], atol=1e-12, rtol=0)
            single = self.model.loss_and_gradients(compact, valid, [3*i])
            np.testing.assert_allclose(dx[i, mask], single[2][0]/2, atol=1e-12, rtol=0)
            individual.append(single)
        self.assertAlmostEqual(loss, sum(v[0] for v in individual)/2)
        for key, value in grads.items():
            expected = sum(v[1][key] for v in individual)/2
            np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)

    def test_constant_input_and_single_frame(self):
        model = WordEncoder(2, 3, width=4, layers=1)
        model.params["input"].fill(0.)
        model.params["input"][0] = [1., 0., 1., 0.]
        x = np.ones((1, 1, 2))
        logits, frames = model.forward(x, [[True]])
        np.testing.assert_array_equal(frames, np.zeros_like(frames))
        np.testing.assert_array_equal(logits, np.zeros_like(logits))
        loss, grads, dx = model.loss_and_gradients(x, [[True]], [2])
        self.assertAlmostEqual(loss, np.log(3))
        self.assertTrue(all(np.isfinite(t).all() for t in (*grads.values(), dx)))

    def test_stable_loss_and_class_gradient(self):
        logits = np.array([[10000., -10000.], [0., 0.]])
        loss, gradient = _cross_entropy(logits, [1, 0])
        self.assertAlmostEqual(loss, (20000+np.log(2))/2)
        np.testing.assert_array_equal(gradient, [[.5, -.5], [-.25, .25]])
        shifted, _ = _cross_entropy(logits+1000, [1, 0])
        self.assertEqual(loss, shifted)

    def test_no_updates_or_label_dependent_forward(self):
        before = {k: v.copy() for k, v in self.model.params.items()}
        y, _ = self.model.forward(self.x, self.mask)
        for labels in ([1, 2], [3, 0]):
            self.model.loss_and_gradients(self.x, self.mask, labels)
            np.testing.assert_array_equal(y, self.model.forward(self.x, self.mask)[0])
        for k, v in before.items():
            np.testing.assert_array_equal(v, self.model.params[k])

    def test_invalid(self):
        for kw in ({"width": 7}, {"layers": 0}, {"hidden": False}, {"heads": 0}):
            with self.assertRaises(ValueError):
                WordEncoder(3, 4, **kw)
        for labels in ([1], [-1, 1], [0., 1.], [True, False], [0, 4], [[0], [1]]):
            with self.assertRaises(ValueError):
                self.model.loss_and_gradients(self.x, self.mask, labels)
        for x, mask in ((self.x[:, :, :2], self.mask), (self.x*np.nan, self.mask),
                        (self.x, self.mask.astype(int)), (self.x, np.zeros_like(self.mask))):
            with self.assertRaises(ValueError):
                self.model.forward(x, mask)
        self.model.params["block0.b1"][0] = np.inf
        with self.assertRaises(ValueError):
            self.model.forward(self.x, self.mask)

    def test_synthetic_grid_and_derivatives(self):
        report = run()
        self.assertEqual(len(report["batches"]), 6)
        self.assertEqual({(b["seed"], b["features"]) for b in report["batches"]},
                         {(s, f) for s in (17, 29, 47) for f in ("mfcc", "log_mel")})
        self.assertEqual(len(report["directional"]), 30)
        self.assertLessEqual(max(report["directional"].values()), 1e-7)
        self.assertLessEqual(max(report["worst"].values()), 1e-10)
