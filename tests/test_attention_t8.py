"""T.8: synthetic attention and UI contracts, no recordings or devices."""
import os
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import attention_t8 as audit


class AttentionTests(unittest.TestCase):
    def test_uniform_and_diagonal(self):
        a = np.stack([np.eye(3), np.ones((3, 3))/3])[None]
        values, received = audit.describe(a)
        np.testing.assert_allclose(received, 1/3)
        np.testing.assert_allclose(values[0, :, 0], [1, 0], atol=1e-12)
        np.testing.assert_allclose(values[0, :, 1], [0, 80/9])
        np.testing.assert_allclose(values[..., 2:], 1/3)

    def test_received_not_row_sums(self):
        a = np.zeros((1, 1, 5, 5))
        a[..., -1] = 1
        v, p = audit.describe(a)
        np.testing.assert_array_equal(p[0, 0], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(v[0, 0], [1, 20, 0, 0, 1])
        one, _ = audit.describe(np.ones((1, 1, 1, 1)))
        self.assertTrue(np.isnan(one[0, 0, 0]))
        self.assertEqual(one[0, 0, 1], 0.)

    def test_invalid_attention(self):
        for x in (np.zeros((1, 2, 2, 2)), np.ones((1, 1, 1, 2)),
                  np.array([[[[-1, 2], [0, 1]]]]), np.full((1, 1, 1, 1), np.nan)):
            with self.assertRaises(ValueError):
                audit.describe(x)

    def test_trace_compact_vs_padded_no_weight_updates(self):
        rng = np.random.default_rng(10)
        model = audit.dev.WordEncoder(13, 10)
        before = {k: v.copy() for k, v in model.params.items()}
        items = [rng.normal(size=(n, 13)) for n in (7, 13)]
        x, mask = audit.dev.pack(items)
        x[~mask] = 100.
        logits, _, cache = model._forward(x, mask, retain=True)
        guess, weights, error = audit.trace(model, items[0])
        self.assertEqual(guess, logits[0].argmax())
        self.assertEqual(error, 0.)
        self.assertEqual(weights.shape, (2, 4, 7, 7))
        for layer, block in enumerate(cache[2]):
            np.testing.assert_allclose(weights[layer], block[4][0, :, :7, :7], atol=1e-12)
            self.assertFalse(block[4][0, :, :, 7:].any())
        for k, value in model.params.items():
            np.testing.assert_array_equal(value, before[k])

    def test_parity_failure_and_excluded_rejects(self):
        model = audit.dev.WordEncoder(24, 10)
        items = [np.zeros((n, 24)) for n in (5, 9)]
        guesses = audit.dev.predict(model, items)
        accepted = np.array([10, 11])
        truth = np.r_[np.arange(10), guesses]
        matrix = audit.dev.score(truth, accepted, guesses)[1]["confusion"]
        summary, _ = audit.evaluate(model, items, accepted, truth, matrix)
        self.assertEqual(summary["groups"]["correct"]["count"], 2)
        self.assertIsNone(summary["groups"]["wrong"]["means"])
        self.assertEqual(sum(r[-1] for r in summary["confusion"]), 10)
        with self.assertRaises(ValueError):
            audit.evaluate(model, items, accepted, truth, [])


class ViewerTests(unittest.TestCase):
    def test_public_and_private_navigation(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from experiments.attention_view_t8 import QApplication, Viewer
        app = QApplication.instance() or QApplication([])
        rng = np.random.default_rng(3)
        model = audit.dev.WordEncoder(24, 10)
        items = [rng.normal(size=(n, 24)) for n in (8, 11)]
        guesses = audit.dev.predict(model, items)
        truth = guesses.copy()
        truth[1] = (truth[1]+1) % 10
        full = np.r_[truth, np.arange(10)]
        accepted = np.arange(2)
        matrix = audit.dev.score(full, accepted, guesses)[1]["confusion"]
        summary, _ = audit.evaluate(model, items, accepted, full, matrix)
        report = dict(labels=audit.LABELS, trials=[dict(seed=17, features="log_mel", **summary)])
        public = Viewer(report, {})
        self.assertEqual(public.mode.count(), 1)
        public.close()
        session = audit.Session(model, items, items, truth, guesses)
        viewer = Viewer(report, {("log_mel", 17): session})
        viewer.show()
        self.addCleanup(viewer.close)
        viewer.mode.setCurrentIndex(1)
        viewer.layer.setCurrentIndex(1)
        viewer.head.setCurrentIndex(3)
        viewer.click(SimpleNamespace(inaxes=viewer.matrix, ydata=35.))
        self.assertEqual(viewer.query, 2)
        self.assertEqual(viewer.matrix.get_ylim(), (10., 90.))
        viewer.buttons[1].click()
        self.assertEqual(viewer.length, 11)
        viewer.filters[0].setCurrentIndex(1)
        viewer.filters[2].setCurrentIndex(1+(guesses[0]+1) % 10)
        self.assertIsNone(viewer.matrix)
        self.assertFalse(viewer.buttons[1].isEnabled())
        viewer.mode.setCurrentIndex(0)
        app.processEvents()
        self.assertEqual(len(viewer.figure.axes), 3)
