"""Persisted ANN held-out identity, vocabulary, and compatibility regressions."""

from collections import Counter
from copy import deepcopy
import gzip
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

import speech_ann as ann


def make_dictionary(counts=(4, 3, 1)):
    entries = []
    for label, count in zip(("cinco", "seis", "siete"), counts):
        for _ in range(count):
            offset = len(entries)
            entries.append({"label": label, "mfcc": [[offset, 2], [offset + 1, 3]]})
    return entries


def train_experiment(dictionary, mapping=None):
    dataset = ann.prepare_ann_dataset(dictionary, "mfcc", mapping)
    split, train, test = ann.create_ann_evaluation_split(dataset, 0.2, 13)
    model, _ = ann.train_ann(dataset.X[train], dataset.y[train], dataset.idx_to_label,
                             "mfcc", hidden_dim=4, epochs=2)
    model.evaluation_split = split
    return model, dataset, train, test


class AnnExperimentTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = make_dictionary()
        self.model, self.dataset, self.train, self.test = train_experiment(self.dictionary)

    def test_exact_heldout_records_are_reused_repeatedly(self):
        for _ in range(3):
            X, y = ann.resolve_ann_test_set(self.model, self.dictionary)
            np.testing.assert_array_equal(X, self.dataset.X[self.test])
            np.testing.assert_array_equal(y, self.dataset.y[self.test])
        split = self.model.evaluation_split
        self.assertTrue(set(split.train_ids).isdisjoint(split.test_ids))
        self.assertEqual(Counter(split.train_ids + split.test_ids), Counter(self.dataset.sample_ids))

    def test_normalization_is_fit_only_on_saved_training_rows(self):
        np.testing.assert_allclose(self.model.mean, self.dataset.X[self.train].mean(axis=0))
        np.testing.assert_allclose(self.model.std, self.dataset.X[self.train].std(axis=0))

    def test_dictionary_reordering_preserves_test_order_and_metrics(self):
        original = ann.resolve_ann_test_set(self.model, self.dictionary)
        reordered = ann.resolve_ann_test_set(self.model, list(reversed(self.dictionary)))
        for a, b in zip(original, reordered):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(ann.evaluate_ann(self.model, *original), ann.evaluate_ann(self.model, *reordered))

    def test_saved_vocabulary_is_used_instead_of_alphabetic_remapping(self):
        mapping = {0: "siete", 1: "seis", 2: "cinco"}
        model, dataset, _, test = train_experiment(self.dictionary, mapping)
        X, y = ann.resolve_ann_test_set(model, self.dictionary)
        self.assertEqual(dataset.idx_to_label, mapping)
        np.testing.assert_array_equal(y, dataset.y[test])
        np.testing.assert_array_equal(X, dataset.X[test])
        self.assertTrue(np.any(y == 2))

    def test_missing_lower_label_does_not_renumber_remaining_ids(self):
        subset = [entry for entry in self.dictionary if entry["label"] != "cinco"]
        dataset = ann.prepare_ann_dataset(subset, "mfcc", self.model.idx_to_label)
        self.assertEqual(set(dataset.y), {1, 2})
        self.assertEqual(dataset.idx_to_label, self.model.idx_to_label)
        with self.assertRaisesRegex(ValueError, "changed or are missing"):
            ann.resolve_ann_test_set(self.model, subset)

    def test_missing_training_or_test_record_refuses_a_partial_score(self):
        for index in (self.train[0], self.test[0]):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "changed or are missing"):
                ann.resolve_ann_test_set(self.model, [entry for i, entry in enumerate(self.dictionary) if i != index])

    def test_edits_additions_and_duplicate_count_changes_require_retraining(self):
        changed = deepcopy(self.dictionary)
        changed[0]["mfcc"][0][0] += 0.1
        relabeled = deepcopy(self.dictionary)
        relabeled[0]["label"] = "seis"
        extra = deepcopy(self.dictionary) + [{"label": "cinco", "mfcc": [[100, 101]]}]
        duplicate = deepcopy(self.dictionary) + [deepcopy(self.dictionary[0])]
        for dictionary in (changed, relabeled, extra, duplicate, []):
            with self.subTest(dictionary=dictionary), self.assertRaisesRegex(ValueError, "changed or are missing"):
                ann.resolve_ann_test_set(self.model, dictionary)

    def test_unknown_label_is_not_silently_mapped_to_existing_neuron(self):
        dictionary = self.dictionary + [{"label": "aaa-new", "mfcc": [[3, 4]]}]
        with self.assertRaisesRegex(ValueError, "outside the saved ANN vocabulary"):
            ann.resolve_ann_test_set(self.model, dictionary)

    def test_full_matrix_edits_are_detected_even_when_pooled_vector_is_identical(self):
        dictionary = deepcopy(self.dictionary)
        dictionary[0]["mfcc"].reverse()
        np.testing.assert_array_equal(ann.prepare_ann_dataset(dictionary, "mfcc").X, self.dataset.X)
        with self.assertRaisesRegex(ValueError, "changed or are missing"):
            ann.resolve_ann_test_set(self.model, dictionary)

    def test_unrelated_metadata_and_other_feature_types_do_not_change_experiment(self):
        dictionary = deepcopy(self.dictionary)
        dictionary[0]["note"] = "annotation only"
        dictionary.append({"label": "extra", "feature_type": "lpc", "lpc": {"frames": []}})
        original = ann.resolve_ann_test_set(self.model, self.dictionary)
        modified = ann.resolve_ann_test_set(self.model, dictionary)
        for a, b in zip(original, modified):
            np.testing.assert_array_equal(a, b)

    def test_exact_duplicates_are_kept_in_one_partition(self):
        dictionary = self.dictionary + deepcopy(self.dictionary)
        model, dataset, train, test = train_experiment(dictionary)
        self.assertEqual(len(train) + len(test), len(dictionary))
        self.assertTrue(set(dataset.sample_ids[i] for i in train).isdisjoint(dataset.sample_ids[i] for i in test))
        X, y = ann.resolve_ann_test_set(model, list(reversed(dictionary)))
        np.testing.assert_array_equal(X, dataset.X[test])
        np.testing.assert_array_equal(y, dataset.y[test])

    def test_duplicate_only_classes_have_no_holdout(self):
        dictionary = make_dictionary((1, 1, 0)) * 3
        model, dataset, train, test = train_experiment(dictionary)
        self.assertEqual(train.size, len(dictionary))
        self.assertEqual(test.size, 0)
        X, y = ann.resolve_ann_test_set(model, dictionary)
        self.assertEqual(X.shape, (0, dataset.X.shape[1]))
        self.assertEqual(y.size, 0)

    def test_save_load_restores_split_and_reproduces_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "experiment.ann.gz")
            ann.save_ann_model(self.model, path)
            model = ann.load_ann_model(path)
        self.assertEqual(model.evaluation_split, self.model.evaluation_split)
        self.assertEqual(model.idx_to_label, self.model.idx_to_label)
        self.assertEqual(ann.evaluate_ann(model, *ann.resolve_ann_test_set(model, self.dictionary)),
                         ann.evaluate_ann(self.model, self.dataset.X[self.test], self.dataset.y[self.test]))

    def test_legacy_model_classifies_but_cannot_invent_a_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "legacy.ann.gz")
            ann.save_ann_model(self.model, path)
            with gzip.open(path, "rb") as file:
                payload = pickle.load(file)
            del payload["evaluation_split"]
            with gzip.open(path, "wb") as file:
                pickle.dump(payload, file)
            model = ann.load_ann_model(path)
        self.assertIsNone(model.evaluation_split)
        np.testing.assert_allclose(model.predict_proba(self.dataset.X), self.model.predict_proba(self.dataset.X))
        with self.assertRaisesRegex(ValueError, "Retrain and save"):
            ann.resolve_ann_test_set(model, self.dictionary)

    def test_corrupt_split_metadata_is_rejected_on_load(self):
        split = self.model.evaluation_split
        for field, value in (("version", 99), ("test_ratio", np.nan), ("seed", np.inf), ("test_ids", split.train_ids),
                             ("train_ids", ()), ("test_ids", ("bad-fingerprint",))):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / "bad.ann.gz")
                ann.save_ann_model(self.model, path)
                with gzip.open(path, "rb") as file:
                    payload = pickle.load(file)
                payload["evaluation_split"][field] = value
                with gzip.open(path, "wb") as file:
                    pickle.dump(payload, file)
                with self.assertRaisesRegex(ValueError, "Invalid saved ANN evaluation split"):
                    ann.load_ann_model(path)

    def test_mixed_dimensions_and_nonfinite_features_are_rejected(self):
        mixed = deepcopy(self.dictionary)
        mixed[0]["mfcc"] = [[1, 2, 3]]
        nonfinite = deepcopy(self.dictionary)
        nonfinite[0]["mfcc"][0][0] = np.nan
        for dictionary in (mixed, nonfinite):
            with self.subTest(dictionary=dictionary), self.assertRaises(ValueError):
                ann.prepare_ann_dataset(dictionary, "mfcc")

    def test_legacy_and_structured_mfcc_have_same_fingerprint(self):
        dictionary = deepcopy(self.dictionary)
        dictionary[0]["feature_type"] = "mfcc"
        dictionary[0]["mfcc"] = {"frames": [{"coefficients": row} for row in dictionary[0]["mfcc"]]}
        self.assertEqual(ann.prepare_ann_dataset(dictionary, "mfcc").sample_ids, self.dataset.sample_ids)

    def test_other_feature_types_reuse_their_own_saved_records(self):
        for feature, field, row_key in (("bark", "bark_energies", "band_energies"),
                                        ("lpc", "lpc", "coefficients"),
                                        ("wavelet", "wavelet", "scale_energies")):
            with self.subTest(feature=feature):
                dictionary = [{"label": entry["label"], "feature_type": feature,
                               field: {"frames": [{row_key: row * 8 if feature == "bark" else row}
                                                   for row in entry["mfcc"]]}}
                              for entry in self.dictionary]
                dataset = ann.prepare_ann_dataset(dictionary, feature)
                split, train, test = ann.create_ann_evaluation_split(dataset)
                model, _ = ann.train_ann(dataset.X[train], dataset.y[train], dataset.idx_to_label,
                                         feature, hidden_dim=4, epochs=1)
                model.evaluation_split = split
                X, y = ann.resolve_ann_test_set(model, dictionary)
                np.testing.assert_array_equal(X, dataset.X[test])
                np.testing.assert_array_equal(y, dataset.y[test])


if __name__ == "__main__":
    unittest.main()
