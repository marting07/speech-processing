"""Independent path-enumeration and underflow regressions for continuous HMMs."""

import itertools
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import speech_hmm as hmm
from speech_hmm_persist import load_hmm_bundle, query_persisted_hmm, save_hmm_bundle, train_persisted_hmm_models


def identical_state_model(mean=0., variance=1e-3, dims=1):
    return {
        "pi": np.array([1., 0.]), "a": np.array([[.6, .4], [0., 1.]]),
        "mu": np.full((2, dims), mean), "var": np.full((2, dims), variance),
    }


def log_density(frame, mean, variance):
    return -.5 * (
        len(frame) * math.log(2 * math.pi)
        + math.fsum(math.log(v) for v in variance)
        + math.fsum((x - m) ** 2 / v for x, m, v in zip(frame, mean, variance))
    )


def enumerate_paths(frames, model):
    """Reference likelihood, gamma and xi without a forward/backward recurrence."""
    length, n_states = len(frames), len(model["pi"])
    paths = []
    for states in itertools.product(range(n_states), repeat=length):
        initial = model["pi"][states[0]]
        transitions = [model["a"][states[t], states[t + 1]] for t in range(length - 1)]
        if initial == 0 or any(value == 0 for value in transitions):
            continue
        score = math.log(initial) + math.fsum(math.log(value) for value in transitions)
        score += math.fsum(
            log_density(frame, model["mu"][state], model["var"][state])
            for frame, state in zip(frames, states)
        )
        paths.append((states, score))
    maximum = max(score for _, score in paths)
    mass = math.fsum(math.exp(score - maximum) for _, score in paths)
    likelihood = maximum + math.log(mass)
    gamma = np.zeros((length, n_states))
    xi = np.zeros((length - 1, n_states, n_states))
    for states, score in paths:
        probability = math.exp(score - maximum) / mass
        for t, state in enumerate(states):
            gamma[t, state] += probability
        for t in range(length - 1):
            xi[t, states[t], states[t + 1]] += probability
    return likelihood, gamma, xi


class ContinuousHMMLikelihoodTests(unittest.TestCase):
    def small_model(self):
        return {
            "pi": np.array([.8, .2]), "a": np.array([[.7, .3], [0., 1.]]),
            "mu": np.array([[-.5, .2], [1., -.3]]), "var": np.array([[.8, 1.1], [.6, .9]]),
        }

    def test_score_matches_independent_path_enumeration(self):
        frames = np.array([[-.1, .4], [.2, -.2], [1.1, -.5]])
        model = self.small_model()
        expected, _, _ = enumerate_paths(frames, model)
        self.assertAlmostEqual(hmm._score_continuous(frames, model), expected, places=10)

    def test_random_small_models_and_single_frame_match_enumeration(self):
        rng = np.random.default_rng(19)
        for states in (2, 3):
            for length in (1, 3, 5):
                with self.subTest(states=states, length=length):
                    pi = rng.uniform(.1, 1., size=states)
                    a = rng.uniform(.1, 1., size=(states, states))
                    model = {
                        "pi": pi / pi.sum(), "a": a / a.sum(axis=1, keepdims=True),
                        "mu": rng.normal(size=(states, 2)), "var": rng.uniform(.3, 2., size=(states, 2)),
                    }
                    frames = rng.normal(size=(length, 2))
                    expected, _, _ = enumerate_paths(frames, model)
                    self.assertAlmostEqual(hmm._score_continuous(frames, model), expected, places=10)

    def test_underflowing_emissions_do_not_collapse_distinct_scores(self):
        frames = np.array([[5.], [0.], [0.], [0.]])
        scores = []
        for mean in (0., 1.):
            model = identical_state_model(mean)
            expected = math.fsum(log_density(frame, model["mu"][0], model["var"][0]) for frame in frames)
            score = hmm._score_continuous(frames, model)
            self.assertAlmostEqual(score, expected, places=7)
            scores.append(score)
        self.assertGreater(scores[1], scores[0])

    def test_mfcc_sized_long_query_has_finite_accurate_score(self):
        frames = np.full((1500, 15), 5.)
        model = identical_state_model(mean=1., dims=15)
        expected = len(frames) * log_density(frames[0], model["mu"][0], model["var"][0])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            score = hmm._score_continuous(frames, model)
        self.assertTrue(np.isfinite(score))
        np.testing.assert_allclose(score, expected, rtol=1e-12)

    def test_very_large_gaussian_density_is_not_exponentiated(self):
        frames = np.zeros((4, 8))
        model = identical_state_model(variance=1e-300, dims=8)
        expected = len(frames) * log_density(frames[0], model["mu"][0], model["var"][0])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            score = hmm._score_continuous(frames, model)
        self.assertAlmostEqual(score, expected, places=8)
        self.assertGreater(score, 0.)

    def test_log_sum_exp_handles_all_impossible_states_and_axes(self):
        values = np.array([[-1000., -1001.], [-np.inf, -np.inf]])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = hmm._logsumexp(values, axis=1)
        self.assertAlmostEqual(result[0], -1000. + math.log1p(math.exp(-1)), places=12)
        self.assertEqual(result[1], -np.inf)
        self.assertEqual(hmm._logsumexp(values, axis=1, keepdims=True).shape, (2, 1))
        np.testing.assert_array_equal(hmm._normalize_log_weights(values, axis=1)[1], [0., 0.])

    def test_forward_backward_posteriors_match_enumerated_paths(self):
        frames = np.array([[-.1, .4], [.2, -.2], [1.1, -.5]])
        model = self.small_model()
        expected, expected_gamma, expected_xi = enumerate_paths(frames, model)
        log_alpha, log_c, log_b, score = hmm._continuous_forward(frames, **model)
        log_beta = hmm._continuous_backward(log_b, model["a"], log_c)
        gamma = hmm._normalize_log_weights(log_alpha + log_beta, axis=1)
        np.testing.assert_allclose(gamma, expected_gamma, rtol=1e-11)
        self.assertAlmostEqual(score, expected, places=10)
        log_a = hmm._log_probabilities(model["a"])
        for t in range(len(frames) - 1):
            log_xi = log_alpha[t, :, None] + log_a + log_b[t + 1, None, :] + log_beta[t + 1, None, :]
            xi = hmm._normalize_log_weights(log_xi)
            np.testing.assert_allclose(xi, expected_xi[t], rtol=1e-11)
            self.assertEqual(xi[1, 0], 0.)

    def test_extreme_emission_posteriors_remain_normalized(self):
        frames = np.array([[5.], [0.], [0.], [0.]])
        model = identical_state_model()
        log_alpha, log_c, log_b, score = hmm._continuous_forward(frames, **model)
        log_beta = hmm._continuous_backward(log_b, model["a"], log_c)
        gamma = hmm._normalize_log_weights(log_alpha + log_beta, axis=1)
        self.assertTrue(np.isfinite(score))
        np.testing.assert_allclose(gamma.sum(axis=1), 1., rtol=1e-12)
        self.assertEqual(gamma[0, 1], 0.)

    def test_underflowing_initialization_still_trains_from_real_frames(self):
        frames = np.array([[5.], [0.], [0.], [0.]])
        model = identical_state_model()
        _, expected_gamma, _ = enumerate_paths(frames, model)
        expected_mu = np.sum(expected_gamma[:, :, None] * frames[:, None, :], axis=0) / expected_gamma.sum(axis=0)[:, None]
        expected_var = np.sum(
            expected_gamma[:, :, None] * (frames[:, None, :] - expected_mu[None, :, :]) ** 2,
            axis=0,
        ) / expected_gamma.sum(axis=0)[:, None] + .001
        with patch("speech_hmm._init_continuous_params", return_value=(model["mu"].copy(), model["var"].copy())):
            trained = hmm._train_continuous_hmm([frames], n_states=2, n_iters=1)
        np.testing.assert_allclose(trained["mu"], expected_mu, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(trained["var"], expected_var, rtol=1e-10)
        self.assertEqual(trained["a"][1, 0], 0.)

    def test_m_step_matches_enumerated_gamma_and_xi(self):
        frames = np.array([[-.1, .4], [.2, -.2], [1.1, -.5]])
        mu, var = hmm._init_continuous_params([frames], 2)
        initial = {"pi": np.array([1., 0.]), "a": np.array([[.6, .4], [0., 1.]]), "mu": mu, "var": var}
        _, gamma, xi = enumerate_paths(frames, initial)
        trained = hmm._train_continuous_hmm([frames], n_states=2, n_iters=1)
        expected_mu = np.sum(gamma[:, :, None] * frames[:, None, :], axis=0) / gamma.sum(axis=0)[:, None]
        np.testing.assert_allclose(trained["mu"], expected_mu, rtol=1e-10)
        expected_a = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
        np.testing.assert_allclose(trained["a"], expected_a, rtol=1e-9, atol=1e-11)

    def test_online_recognition_ranks_underflowing_models_correctly(self):
        models = [identical_state_model(0.), identical_state_model(1.)]
        grouped = {"wrong": [np.zeros((4, 1))], "closest": [np.ones((4, 1))]}
        with patch("speech_hmm._train_continuous_hmm", side_effect=models):
            label, score = hmm.recognize_with_hmm_continuous(grouped, np.array([[5.], [0.], [0.], [0.]]))
        self.assertEqual(label, "closest")
        self.assertAlmostEqual(score, -9489.860243574854, places=7)

    def test_saved_legacy_bundle_uses_corrected_scoring_without_retraining(self):
        bundle = {
            "version": 1, "feature_type": "mfcc", "model_type": "continuous",
            "models": {"wrong": identical_state_model(0.), "closest": identical_state_model(1.)},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "legacy.hmm.gz")
            save_hmm_bundle(bundle, path)
            restored = load_hmm_bundle(path)
        label, score, ranking = query_persisted_hmm(restored, np.array([[5.], [0.], [0.], [0.]]))
        self.assertEqual(label, "closest")
        self.assertGreater(ranking[0][1], ranking[1][1])
        self.assertTrue(np.isfinite(score))

    def test_persisted_training_accepts_mfcc_sized_features(self):
        dictionary = [
            {"label": "seis", "mfcc": np.full((12, 15), value).tolist()}
            for value in (-5., 5.)
        ]
        bundle = train_persisted_hmm_models(dictionary, "mfcc", "continuous", n_states=2, n_iters=3)
        model = bundle["models"]["seis"]
        np.testing.assert_allclose(model["var"], 25.001, rtol=1e-10)
        label, score, _ = query_persisted_hmm(bundle, np.zeros((12, 15)))
        self.assertEqual(label, "seis")
        self.assertTrue(np.isfinite(score))

    def test_impossible_model_is_not_floored_or_selected(self):
        model = identical_state_model()
        model["pi"][:] = 0.
        frames = np.zeros((3, 1))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self.assertEqual(hmm._score_continuous(frames, model), -np.inf)
        bundle = {"model_type": "continuous", "models": {"impossible": model}}
        self.assertEqual(query_persisted_hmm(bundle, frames), (None, None, []))

    def test_nonfinite_model_scores_do_not_hide_valid_persisted_matches(self):
        impossible = identical_state_model()
        impossible["pi"][:] = 0.
        bundle = {"model_type": "continuous", "models": {"impossible": impossible, "seis": identical_state_model()}}
        label, score, ranking = query_persisted_hmm(bundle, np.zeros((3, 1)))
        self.assertEqual(label, "seis")
        self.assertTrue(np.isfinite(score))
        self.assertEqual(len(ranking), 1)

    def test_empty_queries_return_no_match(self):
        self.assertEqual(hmm.recognize_with_hmm_continuous({}, np.empty((0, 1))), (None, None))
        self.assertEqual(query_persisted_hmm({}, np.empty((0, 1))), (None, None, []))
        model = identical_state_model()
        log_alpha, log_c, log_b, score = hmm._continuous_forward(np.empty((0, 1)), **model)
        self.assertEqual(log_alpha.shape, (0, 2))
        self.assertEqual(score, -np.inf)
        self.assertEqual(hmm._continuous_backward(log_b, model["a"], log_c).shape, (0, 2))

    def test_discrete_scoring_and_persisted_ranking_are_unchanged(self):
        model = {
            "pi": np.array([1., 0.]), "a": np.array([[.6, .4], [0., 1.]]),
            "b": np.array([[.8, .2], [.1, .9]]),
        }
        observations = np.array([0, 1])
        # The two permitted paths have probabilities .8*.6*.2 and .8*.4*.9.
        self.assertAlmostEqual(hmm._score_discrete(observations, model), math.log(.384), places=9)
        bundle = {"model_type": "discrete", "codebook": np.array([[0.], [1.]]), "models": {"seis": model}}
        label, score, _ = query_persisted_hmm(bundle, observations[:, None])
        self.assertEqual(label, "seis")
        self.assertAlmostEqual(score, math.log(.384), places=9)

    def test_invalid_gaussian_parameters_are_rejected(self):
        for variance in (0., -1., np.nan, np.inf):
            with self.subTest(variance=variance), self.assertRaises(ValueError):
                hmm._score_continuous(np.zeros((2, 1)), identical_state_model(variance=variance))


if __name__ == "__main__":
    unittest.main()
