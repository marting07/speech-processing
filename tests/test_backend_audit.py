import itertools
import math
import unittest

import numpy as np

from speech_dsp import (detect_segments_energy, detect_segments_energy_zcr,
                        detect_segments_zcr, detect_segments_entropy)
from speech_hmm import _discrete_forward, _discrete_backward, _train_discrete_hmm
from speech_hmm_persist import query_persisted_hmm
from speech_proximity import BKTreeIndex, IndexedWord


class BackendAuditTests(unittest.TestCase):
    def test_segmentation_does_not_treat_digital_silence_as_voice(self):
        for detector in (detect_segments_energy, detect_segments_energy_zcr,
                         detect_segments_zcr, detect_segments_entropy):
            self.assertEqual(detector(np.zeros(8000), 8000), [])
            self.assertEqual(detector(np.full(8000, np.nan), 8000), [])
        audio = np.zeros(8000)
        audio[2000:5000] = .5 * np.sin(2*np.pi*440*np.arange(3000)/8000)
        for detect in (detect_segments_energy, detect_segments_energy_zcr):
            segments = detect(audio, 8000)
            self.assertTrue(any(lo <= 2000 < 5000 <= hi for lo, hi in segments), segments)

    def test_scaled_discrete_hmm_matches_enumerated_path_probability(self):
        pi = np.array([1., 0.])
        a = np.array([[.6, .4], [0., 1.]])
        b = np.array([[.8, .2], [.3, .7]])
        obs = np.array([0, 1, 1])
        total = 0.
        for states in itertools.product(range(2), repeat=len(obs)):
            v = pi[states[0]] * b[states[0], obs[0]]
            for i in range(1, len(obs)):
                v *= a[states[i-1], states[i]] * b[states[i], obs[i]]
            total += v
        alpha, c, ll = _discrete_forward(obs, pi, a, b)
        np.testing.assert_allclose((alpha * _discrete_backward(obs, a, b, c)).sum(axis=1), 1.)
        self.assertAlmostEqual(ll, math.log(total))
        impossible = {'pi': pi, 'a': np.eye(2), 'b': np.eye(2)}
        self.assertEqual(_discrete_forward(np.array([1]), **impossible)[2], -np.inf)
        bundle = {'model_type': 'discrete', 'codebook': [[0.], [1.]], 'models': {'impossible': impossible}}
        self.assertEqual(query_persisted_hmm(bundle, np.array([[1.]])), (None, None, []))

    def test_training_keeps_forbidden_hmm_transitions_zero(self):
        model = _train_discrete_hmm([np.array([0, 1, 1])], 3, 2, 3)
        a = model['a']
        for i, j in itertools.product(range(3), repeat=2):
            if j not in (i, i + 1):
                self.assertEqual(a[i, j], 0.)
        np.testing.assert_allclose(a.sum(axis=1), 1.)

    def test_bk_candidates_do_not_prune_true_dtw_winner(self):
        matrix = lambda xs: np.asarray(xs, dtype=float)[:, None]
        items = {i: IndexedWord(i, str(i), 'mfcc', matrix(a), np.zeros(2))
                 for i, a in enumerate(([1,1,0,1], [3,5,5]))}
        idx = BKTreeIndex()
        for item in items.values():
            idx.insert(item, items)
        self.assertEqual(set(idx.candidates(matrix([1,5]), items, 1, 1)), {0,1})
