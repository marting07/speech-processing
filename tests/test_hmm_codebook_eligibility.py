"""The discrete codebook must use the same eligible utterances as HMM training."""
import unittest
from unittest.mock import patch

import numpy as np

from speech_hmm import recognize_with_hmm_discrete
from speech_hmm_persist import query_persisted_hmm, train_persisted_hmm_models


def sequence(*frames):
    return np.array(frames, dtype=float).reshape(-1, 1)


def entries(data):
    return [{"label": label, "mfcc": x.tolist()}
            for label, seqs in data.items() for x in seqs if x.size]


class HMMCodebookEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "bajo": [sequence(-.2, 0, .1), sequence(0, .1, .2)],
            "alto": [sequence(10, 10.1, 10.2), sequence(9.9, 10, 10.1)],
        }
        self.query = sequence(10, 10.1, 10.2)
        self.kw = {"n_states": 2, "codebook_size": 2, "n_iters": 5}

    def train(self, data):
        return train_persisted_hmm_models(entries(data), "mfcc", **self.kw)

    def online(self, data):
        return recognize_with_hmm_discrete(data, self.query, **self.kw)

    def test_short_utterance_does_not_change_online_prediction_or_score(self):
        baseline = self.online(self.data)
        self.assertEqual(baseline[0], "alto")
        for label in ("bajo", "no_entrenable"):
            data = self.data | {label: self.data.get(label, []) + [sequence(1000), sequence()]}
            with self.subTest(label=label):
                self.assertEqual(self.online(data), baseline)

    def test_short_utterance_does_not_change_saved_codebook_or_models(self):
        baseline = self.train(self.data)
        for label in ("alto", "no_entrenable"):
            data = self.data | {label: self.data.get(label, []) + [sequence(1000)]}
            with self.subTest(label=label):
                current = self.train(data)
                self.assertEqual(list(current["models"]), ["bajo", "alto"])
                np.testing.assert_array_equal(current["codebook"], baseline["codebook"])
                for word in baseline["models"]:
                    for key, parameter in baseline["models"][word].items():
                        np.testing.assert_array_equal(current["models"][word][key], parameter)
                prediction = query_persisted_hmm(current, self.query)
                self.assertEqual(prediction, query_persisted_hmm(baseline, self.query))
                self.assertEqual(prediction[:2], self.online(data))

    def test_all_short_utterances_do_not_fit_a_codebook(self):
        data = {"bajo": [sequence(-100), sequence()], "alto": [sequence(100)]}
        with patch("speech_hmm._kmeans_codebook", side_effect=AssertionError("unexpected fit")):
            self.assertEqual(self.online(data), (None, None))
        bundle = self.train(data)
        self.assertEqual(bundle["models"], {})
        self.assertNotIn("codebook", bundle)
        self.assertEqual(query_persisted_hmm(bundle, self.query), (None, None, []))

    def test_two_frames_are_enough_to_train(self):
        data = {"bajo": [sequence(0, 0.1)], "alto": [sequence(10, 10.1)]}
        bundle = self.train(data)
        self.assertEqual(list(bundle["models"]), ["bajo", "alto"])
        self.assertEqual(self.online(data)[0], "alto")
        self.assertEqual(query_persisted_hmm(bundle, self.query)[0], "alto")
