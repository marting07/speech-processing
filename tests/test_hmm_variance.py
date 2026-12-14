"""Continuous-HMM moments must pool posterior-weighted frames across utterances."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from speech_hmm import _train_continuous_hmm, recognize_with_hmm_continuous
from speech_hmm_persist import (
    load_hmm_bundle,
    query_persisted_hmm,
    save_hmm_bundle,
    train_persisted_hmm_models,
)


def train_with_posteriors(sequences, posteriors):
    """Isolate the M-step using specified per-frame state occupancies."""
    with np.errstate(divide="ignore"):
        forwards = [
            (np.log(gamma), np.zeros(len(x)), np.zeros(gamma.shape), 0.0)
            for x, gamma in zip(sequences, posteriors)
        ]
    with patch("speech_hmm._continuous_forward", side_effect=forwards), patch(
        "speech_hmm._continuous_backward", side_effect=lambda b, a, c: np.zeros_like(b),
    ):
        return _train_continuous_hmm(sequences, n_states=2, n_iters=1)


def reference_moments(sequences, posteriors):
    frames = np.concatenate(sequences)
    weights = np.concatenate(posteriors)
    means, variances = [], []
    for state in range(weights.shape[1]):
        weight = np.sum(weights[:, state])
        mean = np.sum(weights[:, state, None] * frames, axis=0) / weight
        variance = np.sum(weights[:, state, None] * (frames - mean) ** 2, axis=0) / weight
        means.append(mean)
        variances.append(variance + 1e-3)
    return np.array(means), np.array(variances)


class ContinuousHMMVarianceTests(unittest.TestCase):
    def test_between_utterance_variance_survives_training(self):
        sequences = [np.full((20, 1), -5.0), np.full((20, 1), 5.0)]
        for iterations in (1, 5):
            with self.subTest(iterations=iterations):
                model = _train_continuous_hmm(sequences, n_states=2, n_iters=iterations)
                np.testing.assert_allclose(model["mu"], 0.0, atol=1e-10)
                np.testing.assert_allclose(model["var"], 25.001, rtol=1e-10)

    def weighted_example(self):
        sequences = [
            np.array([[-2., 1.], [0., 3.], [4., 2.]]),
            np.array([[5., -1.], [7., 2.], [10., 6.], [12., 9.], [14., 8.]]),
        ]
        posteriors = [
            np.array([[1., 0.], [.75, .25], [.25, .75]]),
            np.array([[1., 0.], [.5, .5], [.25, .75], [.125, .875], [0., 1.]]),
        ]
        return sequences, posteriors

    def test_weighted_m_step_matches_pooled_reference_for_unequal_lengths(self):
        sequences, posteriors = self.weighted_example()
        expected_mean, expected_variance = reference_moments(sequences, posteriors)
        model = train_with_posteriors(sequences, posteriors)
        np.testing.assert_allclose(model["mu"], expected_mean, rtol=1e-10)
        np.testing.assert_allclose(model["var"], expected_variance, rtol=1e-10)
        for x, before in zip(sequences, self.weighted_example()[0]):
            np.testing.assert_array_equal(x, before)

    def test_utterance_order_does_not_change_pooled_moments(self):
        sequences, posteriors = self.weighted_example()
        first = train_with_posteriors(sequences, posteriors)
        reversed_model = train_with_posteriors(sequences[::-1], posteriors[::-1])
        np.testing.assert_allclose(first["mu"], reversed_model["mu"], rtol=1e-10)
        np.testing.assert_allclose(first["var"], reversed_model["var"], rtol=1e-10)

    def test_fixed_posteriors_give_same_moments_with_or_without_utterance_boundaries(self):
        sequences, posteriors = self.weighted_example()
        separate = train_with_posteriors(sequences, posteriors)
        combined = train_with_posteriors([np.concatenate(sequences)], [np.concatenate(posteriors)])
        np.testing.assert_allclose(separate["mu"], combined["mu"], rtol=1e-10)
        np.testing.assert_allclose(separate["var"], combined["var"], rtol=1e-10)

    def test_utterances_with_zero_weight_for_a_state_are_ignored(self):
        sequences = [np.full((3, 1), -4.), np.full((5, 1), 9.)]
        posteriors = [np.tile([1., 0.], (3, 1)), np.tile([0., 1.], (5, 1))]
        model = train_with_posteriors(sequences, posteriors)
        np.testing.assert_allclose(model["mu"], [[-4.], [9.]], rtol=1e-10)
        np.testing.assert_allclose(model["var"], 1e-3, rtol=1e-10)

    def test_large_offsets_do_not_destroy_small_variance(self):
        center = np.array([1e12, -1e12])
        delta = np.array([5., 3.])
        sequences = [np.tile(center - delta, (20, 1)), np.tile(center + delta, (20, 1))]
        posteriors = [np.full((20, 2), .5), np.full((20, 2), .5)]
        model = train_with_posteriors(sequences, posteriors)
        np.testing.assert_allclose(model["mu"], np.tile(center, (2, 1)), rtol=0, atol=1e-4)
        np.testing.assert_allclose(model["var"], np.tile(delta ** 2 + 1e-3, (2, 1)), rtol=1e-10)

    def test_zero_occupancy_retains_existing_state_parameters(self):
        mu = np.array([[0., 0.], [7., 8.]])
        var = np.array([[1., 1.], [2., 3.]])
        sequences = [np.array([[1., 2.], [3., 4.], [5., 6.]])]
        posteriors = [np.tile([1., 0.], (3, 1))]
        with patch("speech_hmm._init_continuous_params", return_value=(mu.copy(), var.copy())):
            model = train_with_posteriors(sequences, posteriors)
        np.testing.assert_array_equal(model["mu"][1], mu[1])
        np.testing.assert_array_equal(model["var"][1], var[1])
        self.assertTrue(np.isfinite(model["var"]).all())

    def test_constant_frames_keep_existing_variance_regularization(self):
        model = _train_continuous_hmm([np.full((20, 2), 3.)], n_states=2, n_iters=3)
        np.testing.assert_allclose(model["mu"], 3., rtol=1e-10)
        np.testing.assert_allclose(model["var"], 1e-3, rtol=1e-10)

    def test_online_recognition_uses_corrected_trainer(self):
        grouped = {
            "seis": [np.full((20, 1), -5.), np.full((20, 1), 5.)],
            "siete": [np.full((20, 1), -7.), np.full((20, 1), 7.)],
        }
        trained = []

        def capture(*args, **kwargs):
            model = _train_continuous_hmm(*args, **kwargs)
            trained.append(model)
            return model

        with patch("speech_hmm._train_continuous_hmm", side_effect=capture):
            label, score = recognize_with_hmm_continuous(grouped, np.zeros((20, 1)), n_states=2, n_iters=3)
        self.assertEqual(label, "seis")
        self.assertTrue(np.isfinite(score))
        np.testing.assert_allclose(trained[0]["var"], 25.001, rtol=1e-10)
        np.testing.assert_allclose(trained[1]["var"], 49.001, rtol=1e-10)

    def test_persisted_training_and_roundtrip_preserve_corrected_variance(self):
        dictionary = [
            {"label": "seis", "mfcc": np.full((20, 1), value).tolist()}
            for value in (-5., 5.)
        ]
        bundle = train_persisted_hmm_models(dictionary, "mfcc", "continuous", n_states=2, n_iters=3)
        np.testing.assert_allclose(bundle["models"]["seis"]["var"], 25.001, rtol=1e-10)
        self.assertEqual(bundle["version"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.hmm.gz")
            save_hmm_bundle(bundle, path)
            restored = load_hmm_bundle(path)
        for key in ("pi", "a", "mu", "var"):
            np.testing.assert_array_equal(restored["models"]["seis"][key], bundle["models"]["seis"][key])
        label, score, ranking = query_persisted_hmm(restored, np.zeros((20, 1)))
        self.assertEqual(label, "seis")
        self.assertTrue(np.isfinite(score))
        self.assertEqual(len(ranking), 1)

    def test_legacy_bundle_parameters_are_not_implicitly_retrained_on_load(self):
        old_model = {
            "pi": np.array([1., 0.]), "a": np.array([[.6, .4], [0., 1.]]),
            "mu": np.zeros((2, 1)), "var": np.full((2, 1), 1e-3),
        }
        bundle = {
            "version": 1, "feature_type": "mfcc", "model_type": "continuous",
            "n_states": 2, "n_iters": 10, "models": {"seis": old_model},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "legacy.hmm.gz")
            save_hmm_bundle(bundle, path)
            restored = load_hmm_bundle(path)
        for key, value in old_model.items():
            np.testing.assert_array_equal(restored["models"]["seis"][key], value)


if __name__ == "__main__":
    unittest.main()
