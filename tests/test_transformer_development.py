"""T.6 synthetic tests only; never open the development corpus."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import transformer_development as dev
from scripts.benchmark_transformer_t5 import tones


class DevelopmentTests(unittest.TestCase):
    def test_full_train_prefix_and_leakage(self):
        def rows(role, n, speakers):
            return [dict(label=dev.LABELS[i % 10], split=role, speaker=f"{role}{i % speakers}",
                         samples=3200, clip=f"{role}{i}.mp3", pcm_sha256=f"{role}{i}")
                    for i in range(n)]

        validation = rows("validation", 300, 224)
        for field in (None, "speaker", "clip", "pcm_sha256", "split"):
            train = rows("train", 1600, 1108)
            if field:
                train[-1][field] = validation[0][field]
            data = dict(archive_sha256="a", subsets=dict(train=train, validation=validation, test=[1]))
            prefix = json.dumps(data, indent=2).split('    "test": [')[0].encode()
            training = prefix.split(b'    "validation": [')[0]
            meta = dict(training_manifest_sha256=sha256(training).hexdigest(), source_corpus_sha256="a")
            with TemporaryDirectory() as tmp, patch.object(dev.corpus, "DEVELOPMENT", sha256(prefix).hexdigest()):
                path = Path(tmp)/"plan"
                path.write_bytes(prefix+b'    "test": [\nnot JSON')
                if field:
                    with self.assertRaises(ValueError):
                        dev.selection(path, meta)
                else:
                    self.assertEqual(dev.selection(path, meta), (train, validation))
                    with self.assertRaises(ValueError):
                        dev.selection(path, dict(meta, training_manifest_sha256="bad"))

    def test_channel_statistics_use_only_unpadded_train(self):
        items = [np.array([[0., 2.]]), np.array([[2., 2.], [4., 2.]])]
        train, valid = dev.normalize(items, [np.array([[2., 5.]])])
        alternate, _ = dev.normalize(items, [np.full((10, 2), 1e8)])
        np.testing.assert_array_equal(np.concatenate(train), np.concatenate(alternate))
        np.testing.assert_array_equal(valid[0], [[0., 3.]])
        x, mask = dev.pack(train)
        np.testing.assert_array_equal(mask, [[True, False], [True, True]])
        np.testing.assert_array_equal(x[~mask], [[0., 0.]])
        self.assertAlmostEqual(x[mask][:, 0].std(), 1.)

    def test_order_budget_and_epoch(self):
        order = dev.batches(1531, 17)
        self.assertEqual(order.shape, (400, 16))
        np.testing.assert_array_equal(order, dev.batches(1531, 17))
        self.assertFalse(np.array_equal(order, dev.batches(1531, 29)))
        for i in range(4):
            np.testing.assert_array_equal(np.sort(order.ravel()[1531*i:1531*(i+1)]), np.arange(1531))

    def test_rejection_is_not_a_class_or_removed_from_denominator(self):
        truth = np.arange(10)
        kept = np.arange(1, 10)
        pred = kept.copy()
        pred[0] = 2
        ok, report = dev.score(truth, kept, pred)
        self.assertEqual(ok.sum(), 8)
        self.assertEqual(report["top1"], .8)
        self.assertAlmostEqual(report["macro_f1"], (7+2/3)/10)
        self.assertEqual(report["confusion"][0][-1], 1)
        self.assertEqual(report["confusion"][1][2], 1)
        self.assertEqual(dev.score(truth, [], [])[1]["macro_f1"], 0.)

    def test_shared_cuts_and_missing_class(self):
        with patch.object(dev.corpus.profile, "energy_cut",
                          side_effect=[(None, "none"), (np.ones(320), "accepted")]):
            pairs, indices = dev.extract([np.zeros(320), np.ones(320)])
        np.testing.assert_array_equal(indices, [1])
        self.assertEqual([x.shape for x in pairs[0]], [(2, 24), (2, 13)])
        with self.assertRaises(ValueError):
            dev.compare(pairs, np.array([0]), [], [], np.arange(10))

    def test_paired_synthetic_training_with_rejections(self):
        items = tones()
        report = dev.compare(items, np.arange(10), items[:8], np.arange(8), np.arange(10))
        self.assertEqual([r["seed"] for r in report["trials"]], [17, 29, 47])
        for trial in report["trials"]:
            self.assertEqual(sum(trial["paired"].values()), 10)
            self.assertGreaterEqual(trial["paired"]["neither"], 2)
            for name in ("log_mel", "mfcc"):
                matrix = np.array(trial[name]["confusion"])
                self.assertEqual(matrix.shape, (10, 11))
                self.assertEqual(matrix[:, -1].sum(), 2)
                self.assertLess(trial[name]["loss_last"], trial[name]["loss_first"])
