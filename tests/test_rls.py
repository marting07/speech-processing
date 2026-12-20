"""Verify the streaming RLS implementation without using a library solver."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_rls as bench
from signal_lab.rls import RLS


def solve(a, b):
    """Independent small dense solve by pivoted elimination."""
    augmented = np.column_stack((a, b))
    for i in range(len(b)):
        pivot = i+int(np.argmax(abs(augmented[i:, i])))
        augmented[[i, pivot]] = augmented[[pivot, i]]
        augmented[i] /= augmented[i, i]
        for j in range(len(b)):
            if i != j:
                augmented[j] -= augmented[j, i]*augmented[i]
    return augmented[:, -1]


class RLSTests(unittest.TestCase):
    def test_first_update_then_predict(self):
        model = RLS()
        out = model.process([1., 0.], [2., 1.])
        first_weight = 2/(10*.9995+4)
        np.testing.assert_allclose(out.prediction, [0., first_weight], rtol=1e-14)
        np.testing.assert_allclose(out.samples, [1., -first_weight], rtol=1e-14)

    def test_each_prefix_matches_independent_weighted_fit(self):
        d = np.sin(.15*np.arange(48))
        x = np.cos(.31*np.arange(48))
        model = RLS()
        rows = []
        weights = np.zeros(12)
        for end in range(1, len(x)+1):
            rows.append([x[end-1-lag] if lag < end else 0. for lag in range(12)])
            out = model.process(d[end-1:end], x[end-1:end])
            self.assertAlmostEqual(out.prediction[0], weights @ rows[-1], places=12)
            a = 10*.9995**end*np.eye(12)
            b = np.zeros(12)
            for i, past in enumerate(rows):
                u = np.array(past)
                weight = .9995**(end-i-1)
                a += weight*u[:, None]*u
                b += weight*d[i]*u
            weights = solve(a, b)
            np.testing.assert_allclose(model.weights, weights, atol=1e-12, rtol=0)
            np.testing.assert_allclose(a @ model.inverse, np.eye(12), atol=1e-12, rtol=0)

    def test_irregular_blocks_restart_and_zero_reference(self):
        d = np.sin(.15*np.arange(1291))
        x = np.cos(.23*np.arange(1291))
        d.flags.writeable = x.flags.writeable = False
        whole = RLS()
        expected = whole.process(d, x)
        stream = RLS()
        edges = (0, 1, 4, 99, 917, 1291)
        blocks = [stream.process(d[i:j], x[i:j]) for i, j in zip(edges, edges[1:])]
        for field in ("samples", "prediction"):
            np.testing.assert_array_equal(np.concatenate([getattr(r, field) for r in blocks]),
                                          getattr(expected, field))
        for field in ("inverse", "weights", "history"):
            np.testing.assert_array_equal(getattr(whole, field), getattr(stream, field))
        np.testing.assert_array_equal(RLS().process(d, np.zeros_like(x)).samples, d)
        np.testing.assert_array_equal(RLS().process(d[:140], x[:140]).samples, expected.samples[:140])

    def test_rank_deficient_input_and_indefinite_matrix(self):
        d = np.sin(.3*np.arange(2560))
        for value in (0., 1e-15, 1.):
            y, audit = bench.audit_blocks(d, np.full_like(d, value))
            self.assertTrue(np.isfinite(y).all())
            self.assertGreater(audit["pivot"], 0.)
            self.assertGreaterEqual(audit["denominator"], .9995)
            self.assertLess(audit["normal"], 1e-8)
        with self.assertRaises(ArithmeticError):
            bench.smallest_pivot(np.array([[1., 2.], [2., 1.]]))

    def test_invalid_block_does_not_change_state(self):
        model = RLS()
        model.process([1.], [1.])
        fields = ("weights", "inverse", "history", "min_denominator")
        before = {key: np.copy(getattr(model, key)) for key in fields}
        for bad in ([], [1, 2], [1j], [np.inf], [np.nan], [[1.]], ["1"]):
            with self.assertRaises(ValueError):
                model.process([1.], bad)
            with self.assertRaises(ValueError):
                model.process(bad, [1.])
        with self.assertRaises(ArithmeticError):
            model.process([1., 1.], [1., 1e250])
        for key in fields:
            np.testing.assert_array_equal(before[key], getattr(model, key))

    def test_replay_and_non_overwrite(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        for name in ("nlms_64.csv", "nlms_pairs_64.csv"):
            with (bench.ROOT/"docs"/name).open() as stream:
                rows = list(csv.DictReader(stream))
            bench.check_replay(name, rows)
            with self.assertRaises(ValueError):
                bench.check_replay(name, rows[:-1])
            with self.assertRaises(ArithmeticError):
                bench.check_replay(name, [{**rows[0], "signals": 0}, *rows[1:]])
        with TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                bench.run(Path(root))
