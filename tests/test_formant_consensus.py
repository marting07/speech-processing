"""Synthetic verification of the local margin audit, stage 4.7.6."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_consensus import cohort, run, verify
from signal_lab.formant_consensus import compare, describe, leading
from signal_lab.formant_costs import components
from signal_lab.multiorder import Pool, pool


def fixture():
    triples = np.array([[0, 2, 3], [0, 1, 4], [0, 1, 3]])
    terms = np.zeros((5, 3, 5))
    terms[1, 1] = [1., -.5, .4, 0., -.2]
    terms[4, 2] = [0., 0., 0., 0., -.3]
    c = terms.sum(axis=-1)
    frame = Pool(np.array([350., 900., 1400., 2000., 2400.]),
                 np.full(5, 100.), np.full(5, 12), triples, c, c)
    return frame, terms


class TestConsensus(unittest.TestCase):
    def test_costs_by_role_and_alternative_not_dp(self):
        frame, terms = fixture()
        saved = terms.copy()
        result = compare(frame, terms, frame.triples[2], 800.)
        detail, roles = describe(frame, result)
        np.testing.assert_array_equal(terms, saved)
        np.testing.assert_array_equal(result.alternative, frame.triples[1])
        np.testing.assert_allclose(result.delta.sum(axis=0), [1., -.5, .4, 0., -.5])
        self.assertAlmostEqual(detail["gap"], .4)
        self.assertEqual(detail["leader"], "width")
        self.assertEqual((detail["dp_same_f2"], detail["dp_same_triple"]), (1, 0))
        self.assertEqual([r["changed"] for r in roles], [0, 1, 1])

    def test_tie_order_preserved(self):
        frame, terms = fixture()
        terms.fill(0.)
        frame.consensus.fill(0.)
        result = compare(frame, terms, frame.triples[0], 900.)
        np.testing.assert_array_equal(result.local, frame.triples[0])
        np.testing.assert_array_equal(result.alternative, frame.triples[1])
        self.assertEqual(leading(result.delta.sum(axis=0)), "none")
        self.assertEqual(leading(np.array([1., 1.+1e-10, 0., 0., 0.])), "tie")

    def test_rejects_impossible_comparisons(self):
        frame, terms = fixture()
        for target in (799.99, 1400., np.nan):
            with self.assertRaises(ValueError):
                compare(frame, terms, frame.triples[0], target)
        with self.assertRaises(ValueError):
            compare(frame, terms, np.array([0, 3, 4]), 900.)
        with self.assertRaises(ArithmeticError):
            compare(frame, terms+1., frame.triples[0], 900.)

    def test_support_cannot_double_vote_same_order(self):
        spectrum = np.ones(121)
        mdl = np.array([0., 20., 60., 100.])
        frame = pool([(350., 90., 6), (800., 45., 12), (875., 70., 10),
                      (890., 95., 10), (2400., 90., 8)], spectrum, mdl)
        terms = components(frame, spectrum, mdl)
        np.testing.assert_allclose(terms[1, 1], [.1, -.4, .8, 0., -.3])
        np.testing.assert_allclose(terms[1, 2], [.1, -.4, .8, 9., -.3])

    def test_cohort_does_not_include_endpoint_gain(self):
        row = dict(event="kept", failure="", after_local="0", after_dp="1")
        self.assertEqual(cohort(row), "rescued")
        self.assertIsNone(cohort(dict(row, event="gain")))
        self.assertIsNone(cohort(dict(row, event="loss", failure="dp_loss")))
        self.assertEqual(cohort(dict(row, event="loss", failure="local_and_dp",
                                     after_dp="0")), "missed")

    def test_protect_previous_work(self):
        verify()
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            run(Path(folder))
