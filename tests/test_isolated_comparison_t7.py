"""Synthetic T.7 contracts without corpus access."""
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from experiments import isolated_comparison_t7 as bench
from experiments import temporal_cnn
from experiments.recognition_benchmark import exact_dtw


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12)
        self.mel = [self.rng.normal(size=(n, 24)) for n in (7, 11)]
        self.mfcc = [x[:, :13] for x in self.mel]

    def test_directional_gradients_and_padding(self):
        for name in ("mlp", "temporal", "cnn2d"):
            rng = np.random.default_rng(12)
            model = bench.Control(name, 17)
            items = [rng.normal(size=(n, 13 if name == "mlp" else 24)) for n in (7, 11)]
            logits, _ = model.forward(items)
            np.testing.assert_allclose(logits[:1], model.forward(items[:1])[0], atol=1e-12)
            _, grads = model.loss_and_gradients(items, [0, 2])
            for key, value in model.params.items():
                direction = rng.normal(size=value.shape)
                direction /= np.linalg.norm(direction)
                saved = value.copy()
                losses = []
                for step in (1e-6, -1e-6):
                    value[:] = saved + step*direction
                    scores = model.forward(items)[0]
                    losses.append((np.logaddexp.reduce(scores, axis=1)-scores[[0, 1], [0, 2]]).mean())
                value[:] = saved
                self.assertAlmostEqual((losses[0]-losses[1])/2e-6,
                                       (grads[key]*direction).sum(), delta=1e-7)

    def test_temporal_parity_and_frequency_patches(self):
        model = bench.Control("temporal", 17)
        reference = temporal_cnn.TemporalCNN(np.zeros(24), np.ones(24), tuple(model.params.values()), 9, 5)
        np.testing.assert_allclose(model.forward(self.mel)[0], reference.logits(self.mel), atol=1e-12)
        patches, pool = bench.Control("cnn2d", 17).patches(self.mel)
        self.assertEqual(patches.shape, (2, 11, 7, 25))
        np.testing.assert_array_equal(patches[0, 2, 6], self.mel[0][:5, 18:23].ravel())
        np.testing.assert_array_equal(patches[0, 0, 0, :10], np.zeros(10))
        self.assertFalse(pool[0, :, 7:].any())
        np.testing.assert_allclose(pool.sum(axis=2), 1.)

    @unittest.skipUnless(shutil.which("cc"), "C compiler required")
    def test_dtw_zero_extension(self):
        query = self.rng.normal(size=(9, 13))
        expected = np.argmin([exact_dtw(query, x) for x in self.mfcc])
        with bench.dev.corpus.compiled_kernel() as lib:
            predict, arrays = bench.dtw(self.mfcc, np.arange(2), lib)
            self.assertEqual(predict(query), expected)
            self.assertFalse(arrays[0][:, 13:].any())
            for x in self.mfcc:
                self.assertAlmostEqual(exact_dtw(query, x),
                                       exact_dtw(np.pad(query, ((0, 0), (0, 2))),
                                                 np.pad(x, ((0, 0), (0, 2)))))

    def test_hmm_and_accounting(self):
        train = [self.rng.normal(size=(8, 13)) for _ in range(20)]
        for seed, count in ((None, 1600), (17, 2316)):
            engine = bench.markov(train, np.arange(20) % 10, seed)
            row = bench.measure("hmm", seed, engine, train[0], train[:9], np.arange(9), np.arange(10))
            self.assertEqual(row["parameters"], count)
            self.assertEqual(row["model_bytes"], (count+26)*8)
            self.assertEqual(row["confusion"][9][10], 1)
            self.assertGreaterEqual(row["p95_ms"], row["median_ms"])

    def test_cohort_and_reference_guard(self):
        labels = np.arange(10)
        items = [(self.mel[0], self.mfcc[0])]*10
        baseline = dict(labels=bench.LABELS, train_accepted=[1]*10, validation_accepted=10,
                        trials=[dict(seed=17, log_mel=dict(confusion=[]))])
        with self.assertRaisesRegex(ValueError, "cohort"):
            bench.compare(items, labels, items, labels[:-1], labels, baseline)
        engine = (lambda x: 0, [])
        with patch.object(bench.dev.corpus, "compiled_kernel"), patch.object(bench, "dtw", return_value=engine), \
                patch.object(bench, "markov", return_value=engine), patch.object(bench, "neural", return_value=engine):
            with self.assertRaisesRegex(ValueError, "parity"):
                bench.compare(items, labels, items, labels, labels, baseline)
