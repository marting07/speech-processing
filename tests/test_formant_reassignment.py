"""Controlled path tests for 4.7.5; no audio files required."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_reassignment import run, summary, verify
from signal_lab.formant_assignment import costs
from signal_lab.formant_reassignment import constrained, event
from signal_lab.formant_tracking import best_path
from signal_lab.multiorder import Pool


def pool(rows, f2_cost=1., f3_cost=0.):
    hz = np.array([300., 800., 1200., 1300., 2300.])
    c = np.zeros((5, 3))
    c[2, 1] = f2_cost
    c[3, 2] = f3_cost
    return Pool(hz, np.full(5, 50.), np.full(5, 12), np.array(rows), c, c)


BASE = (0, 1, 3)
OTHER = (0, 2, 4)
FIXED = (0, 1, 4)


class TestReassignment(unittest.TestCase):
    def test_four_events(self):
        self.assertEqual([event(a, b) for a, b in product((False, True), repeat=2)],
                         ["miss", "gain", "loss", "kept"])

    def test_f3_blocks_feasible_f2(self):
        pools = [pool([BASE, OTHER])]
        result = constrained(pools, best_path(pools), 0, 1200.)
        self.assertEqual(result["lock"], "blocked")
        self.assertEqual(result["locked_gap"], "")
        self.assertEqual(result["gap"], 1.)

    def test_lock_adds_cost(self):
        pools = [pool([BASE, FIXED, OTHER], -1., 2.)]
        path = best_path(pools)
        result = constrained(pools, path, 0, 800.)
        self.assertEqual(result["lock"], "equal")
        self.assertEqual(result["extra"], 0.)
        # Swapping the order of the F3 preferences favors changing F3
        # when F2 is restricted to the lower position.
        c = pool([BASE, FIXED, OTHER], -3., -2.)
        result = constrained([c], best_path([c]), 0, 800.)
        self.assertEqual(result["lock"], "extra")
        self.assertEqual(result["gap"], 1.)
        self.assertEqual(result["extra"], 2.)

    def test_both_directions_against_enumeration(self):
        pools = [pool([BASE, FIXED, OTHER], -3., -2.) for _ in range(3)]
        path = best_path(pools)
        original = [p.triples.copy() for p in pools]
        result = constrained(pools, path, 1, 800.)

        def score(picks):
            a, b = costs(pools, picks)
            return a.sum()+b.sum()

        paths = [p for p in product(*(x.triples for x in pools)) if p[1][1] == 1]
        locked = [p for p in paths if all(a[2] == b[2] for a, b in zip(p, path))]
        self.assertAlmostEqual(result["gap"], min(map(score, paths))-score(path))
        self.assertAlmostEqual(result["locked_gap"], min(map(score, locked))-score(path))
        self.assertAlmostEqual(result["gap"], sum(result[k] for k in
                               ("local", "edge_f1", "edge_f2", "edge_f3")))
        for x, prev in zip(pools, original):
            np.testing.assert_array_equal(x.triples, prev)

    def test_boundaries_ties_and_gaps(self):
        p = pool([FIXED, OTHER], 0.)
        pools = [None, p, None, pool([BASE])]
        path = best_path(pools)
        change = constrained(pools, path, 1, 1300.)
        self.assertEqual(change["reason"], "tie")
        self.assertEqual(change["lock"], "equal")
        for target in (800., 1300.1):
            with self.assertRaises(ValueError):
                constrained(pools, path, 1, target)

    def test_summary_rejects_duplicate_frames(self):
        with self.assertRaises(ArithmeticError):
            summary([dict(config=1, frame=16)]*672, [])

    def test_manifest_and_output_protection(self):
        verify()
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            run(Path(folder))
