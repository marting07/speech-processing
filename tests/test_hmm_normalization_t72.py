"""T.7.2 synthetic contracts without private data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import hmm_normalization_t72 as audit


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.train = [rng.normal(size=(8, 15)) for _ in range(20)]
        self.validation = [rng.normal(size=(11, 15)) for _ in range(2)]
        self.labels = np.arange(20) % 10

    def test_native_channels_and_independent_queries(self):
        for channels in (13, 15):
            for mode in audit.MODES:
                refs, queries = audit.prepare(self.train, self.validation, channels, mode)
                changed = [self.validation[0], self.validation[1]+100]
                other, altered = audit.prepare(self.train, changed, channels, mode)
                self.assertEqual(refs[0].shape, (8, channels))
                self.assertEqual(queries[0].shape, (11, channels))
                np.testing.assert_array_equal(refs, other)
                np.testing.assert_array_equal(queries[0], altered[0])
                if mode == "cmn":
                    np.testing.assert_allclose(queries[1], altered[1], atol=1e-12)
                elif mode == "raw":
                    np.testing.assert_array_equal(refs[0], self.train[0][:, :channels])

    def test_discrete_refits_codebook_on_train_only(self):
        hmm = audit.bench.hmm
        with patch.object(hmm, "_kmeans_codebook", wraps=hmm._kmeans_codebook) as book:
            audit.predict_grid(self.train, self.validation, self.labels, 29, 13)
        self.assertEqual(book.call_count, 3)
        for mode, call in zip(audit.MODES, book.call_args_list, strict=True):
            refs, _ = audit.prepare(self.train, [], 13, mode)
            np.testing.assert_array_equal(call.args[0], np.concatenate(refs))
            self.assertEqual((call.args[1], call.kwargs["seed"]), (32, 29))

    def test_both_families_reproduce_t7(self):
        x, y = audit.dev.normalize([x[:, :13] for x in self.train],
                                   [x[:, :13] for x in self.validation])
        for seed in (None, 17):
            predict, _ = audit.bench.markov(x, self.labels, seed)
            actual = audit.predict_grid(self.train, self.validation, self.labels, seed, 13)
            np.testing.assert_array_equal(actual["train"], [predict(item) for item in y])

    def test_wrong_to_wrong_and_rejections(self):
        truth = np.repeat(np.arange(10), 3)
        accepted = np.arange(29)
        a, b = truth[:-1].copy(), truth[:-1].copy()
        a[:3], b[:3] = [0, 1, 2], [1, 0, 3]
        outputs = dict(train=a, raw=a, cmn=b)
        report = audit.summarize(outputs, accepted, truth)
        pair = report["contrasts"]["train->cmn"]
        self.assertEqual([pair[k][0] for k in ("gained", "lost", "changed")], [1, 1, 3])
        self.assertEqual(report["scores"]["cmn"]["confusion"][9][10], 1)
        for bad in (b[:-1], b.astype(float), b+10, b-1):
            with self.assertRaises(ValueError):
                audit.summarize(dict(outputs, cmn=bad), accepted, truth)

    def test_reject_changed_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"bad").write_bytes(b"not an archive")
            spec = dict(file="bad", sha256="0"*64)
            with self.assertRaisesRegex(ValueError, "bank"):
                audit.frozen(root, dict(artifacts={"hmm_continuous": spec}), [])
        with patch.object(audit, "BASELINE", "0"*64), self.assertRaisesRegex(ValueError, "report"):
            audit.controls()
