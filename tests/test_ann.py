"""ANN vocabulary sizing and handwritten class-preserving split regressions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import speech_ann as ann


class StratifiedSplitTests(unittest.TestCase):
    def split(self, y, ratio=0.2, seed=13):
        return ann.stratified_train_test_split_indices(np.asarray(y, dtype=int), ratio, seed)

    def assert_partition(self, y, train, test):
        self.assertEqual(np.intersect1d(train, test).size, 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(y)))
        self.assertEqual(set(np.asarray(y)[train]), set(y))

    def test_singletons_remain_in_training_without_fake_test_set(self):
        train, test = self.split([0, 1])
        self.assert_partition([0, 1], train, test)
        self.assertEqual(test.size, 0)

    def test_imbalanced_classes_keep_training_and_test_coverage(self):
        y = np.array([0] * 20 + [1] * 2 + [2])
        train, test = self.split(y)
        self.assert_partition(y, train, test)
        self.assertEqual(np.count_nonzero(y[test] == 0), 4)
        self.assertEqual(np.count_nonzero(y[test] == 1), 1)
        self.assertNotIn(2, y[test])

    def test_high_ratio_never_removes_last_training_example(self):
        y = np.repeat(np.arange(4), 2)
        train, test = self.split(y, 0.99)
        self.assert_partition(y, train, test)
        self.assertEqual(train.size, 4)
        self.assertEqual(test.size, 4)

    def test_low_ratio_still_tests_each_non_singleton_class(self):
        y = np.repeat(np.arange(3), 3)
        train, test = self.split(y, 0.01)
        self.assert_partition(y, train, test)
        self.assertEqual(set(y[test]), {0, 1, 2})
        self.assertEqual(test.size, 3)

    def test_reproducible_for_seed_and_changes_with_seed(self):
        y = np.repeat(np.arange(3), 20)
        first = self.split(y)
        again = self.split(y)
        other = self.split(y, seed=23)
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(first[1], other[1]))

    def test_empty_input_returns_empty_integer_indices(self):
        train, test = self.split([])
        self.assertEqual(train.size + test.size, 0)
        self.assertTrue(np.issubdtype(train.dtype, np.integer))
        self.assertTrue(np.issubdtype(test.dtype, np.integer))

    def test_invalid_ratios_are_rejected(self):
        for ratio in (-0.1, 0, 1, 1.1, np.nan, np.inf):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                self.split([0, 0, 1, 1], ratio)

    def test_invalid_class_ids_are_rejected(self):
        for y in (np.array([[0, 1]]), np.array([0.5, 1.0]), np.array([-1, 0])):
            with self.subTest(y=y), self.assertRaises(ValueError):
                ann.stratified_train_test_split_indices(y)


class AnnVocabularyTests(unittest.TestCase):
    def train(self, X, y, labels):
        return ann.train_ann(np.asarray(X, dtype=float), np.asarray(y), labels, "mfcc",
                             hidden_dim=4, epochs=2, batch_size=2)

    def test_output_covers_full_mapping_when_highest_class_is_absent(self):
        labels = {0: "cinco", 1: "cuatro", 2: "seis"}
        model, history = self.train([[0, 1], [1, 0]], [0, 1], labels)
        self.assertEqual(model.n_classes, 3)
        self.assertEqual(model.W2.shape, (4, 3))
        self.assertEqual(model.b2.shape, (3,))
        self.assertEqual(model.predict_proba(np.zeros((1, 2))).shape, (1, 3))
        metrics = ann.evaluate_ann(model, np.zeros((1, 2)), np.array([2]))
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertTrue(np.all(np.isfinite(history["loss"])))

    def test_singleton_classes_train_and_survive_save_load(self):
        X = np.array([[0, 1], [1, 0]], dtype=float)
        y = np.array([0, 1])
        train, test = ann.stratified_train_test_split_indices(y)
        model, _ = self.train(X[train], y[train], {0: "seis", 1: "siete"})
        self.assertEqual(model.n_classes, 2)
        self.assertEqual(test.size, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "test.ann.gz")
            ann.save_ann_model(model, path)
            restored = ann.load_ann_model(path)
        self.assertEqual(restored.idx_to_label, model.idx_to_label)
        self.assertEqual(restored.n_classes, 2)
        np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))

    def test_invalid_label_mappings_are_rejected(self):
        for labels in ({}, {1: "seis"}, {0: "seis", 2: "siete"}):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                self.train([[1, 2]], [0], labels)

    def test_invalid_training_ids_or_length_are_rejected(self):
        for y in ([2], [-1], [0.5], [[0]], [], [0, 1]):
            with self.subTest(y=y), self.assertRaises(ValueError):
                self.train([[1, 2]], y, {0: "seis", 1: "siete"})

    def test_model_owns_label_mapping(self):
        labels = {0: "seis", 1: "siete"}
        model, _ = self.train([[0, 1], [1, 0]], [0, 1], labels)
        labels[0] = "changed"
        self.assertEqual(model.idx_to_label[0], "seis")


if __name__ == "__main__":
    unittest.main()
