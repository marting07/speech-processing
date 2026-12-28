"""Synthetic tests for the paired DTW representation audit."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import dtw_representation_t71 as audit
from experiments.recognition_benchmark import exact_dtw


class RepresentationTests(unittest.TestCase):
    def test_same_cut_and_prefix(self):
        x = np.pad(np.random.default_rng(7).normal(size=3200), 800)
        views, indices = audit.extract([np.zeros_like(x), x])
        np.testing.assert_array_equal(indices, [1])
        cut, _ = audit.dev.corpus.profile.energy_cut(x)
        np.testing.assert_array_equal(views["t7"][0][:, :13], audit.dev.features(cut)[1])
        np.testing.assert_array_equal(views["v2"][0], audit.dev.corpus.features(cut))

    def test_normalization_and_no_validation_leak(self):
        rng = np.random.default_rng(18)
        x, y = rng.normal(size=(8, 15)), rng.normal(size=(9, 15))
        for n in (13, 15):
            train, valid = audit.transform([x], [y], n, "train")
            changed, _ = audit.transform([x], [y+1000], n, "train")
            np.testing.assert_array_equal(train[0], changed[0])
            self.assertFalse(valid[0][:, n:].any())
            np.testing.assert_allclose(valid[0][:, :n], ((y-x.mean(0))/x.std(0))[:, :n])
            a, b = audit.transform([x], [y+1000], n, "cmn")
            for item in (a[0], b[0]):
                np.testing.assert_allclose(item.mean(0), 0, atol=1e-12)
            self.assertAlmostEqual(exact_dtw(a[0], b[0]),
                                   exact_dtw((x-x.mean(0))[:, :n], (y-y.mean(0))[:, :n]))
        with self.assertRaises(ValueError):
            audit.transform([x], [y], 12, "train")

    @unittest.skipUnless(shutil.which("cc"), "C compiler required")
    def test_kernel_matches_reference_every_cell(self):
        rng = np.random.default_rng(27)
        data = [rng.normal(size=(n, 15)) for n in (8, 10, 15)]
        with audit.dev.corpus.compiled_kernel() as lib:
            for n in (13, 15):
                for mode in ("train", "cmn", "raw"):
                    train, valid = audit.transform(data[:2], data[2:], n, mode)
                    index = audit.dev.corpus.ExactDTW(lib, np.concatenate(train), [8, 10], [0, 1])
                    expected = [exact_dtw(valid[0][:, :n], row[:, :n]) for row in train]
                    np.testing.assert_allclose(index.scores(valid[0]), expected, rtol=1e-12)

    def test_gains_and_losses_do_not_cancel(self):
        truth = np.repeat(np.arange(10), 2)
        hits = {"_".join(map(str, key)): truth == -1 for key in audit.GRID}
        hits["frozen_67"] = truth == -1
        hits[audit.BRIDGE[0]][0] = True
        hits[audit.BRIDGE[1]][1] = True
        contrasts = audit.contrasts(truth, hits)
        self.assertEqual(len(contrasts), 25)
        for a, b in zip(audit.BRIDGE, audit.BRIDGE[1:]):
            self.assertIn(a+"->"+b, contrasts)
        first = contrasts["t7_13_train->t7_13_cmn"]
        for k in ("gained", "lost"):
            self.assertEqual(first[k], [1]+[0]*9)

    def test_corrupt_bank_and_matrix_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"fixture").write_bytes(b"corrupt")
            metadata = {"artifacts": {"dtw": {"file": "fixture", "sha256": "0"*64}}}
            with self.assertRaisesRegex(ValueError, "bank"):
                audit.frozen_index(path, metadata, None)
        with self.assertRaisesRegex(ValueError, "T.7"):
            audit.check_controls({audit.BRIDGE[0]: {"confusion": [[0]*11]*10}})
