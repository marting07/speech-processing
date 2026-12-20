"""Tests for 4.5.2, independent of recordings and annotations."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.audit_formant_context import aggregate, run, verify
from scripts.vowel_agreement import Reading
from signal_lab.formant_context import analyze, decisions, events, loss_cost, paths, sweeps
from signal_lab.formant_tracking import best_path
from signal_lab.multiorder import Pool


def frame(weight):
    # Switching state changes F2 and F3 by >450 Hz each, hence costs exactly 6.
    hz = np.array([400., 1200., 2000., 2900.])
    score = np.zeros((4, 3))
    score[2, 1] = weight
    return Pool(hz, np.full(4, 70.), np.full(4, 8),
                np.array([[0, 1, 2], [0, 2, 3]]), score, score)


def fixture():
    pools = [frame(w) for w in [-.9, -.9, 1., 1., 1., -1.2, -1.2, -1.2]]
    full = best_path(pools)
    hz = np.array([p.hz[t] for p, t in zip(pools, full)])
    local = hz.copy()
    local[2:5] = [400, 1200, 2000]
    fit = SimpleNamespace(times=(119.5+80*np.arange(len(hz)))/8000,
                          local=local, measured=hz)
    return fit, pools, full, Reading(20, 70, (400, 1200, 2000))


class ContextTests(unittest.TestCase):
    def test_asymmetric_context_and_exhaustion(self):
        fit, pools, full, ref = fixture()
        results = list(analyze(fit, pools, full, ref))
        self.assertEqual([group for _, group, _ in results], ["lost"]*3)
        joint = results[-1][2]
        self.assertEqual([joint[k][1]["loss"] for k in ("left", "right", "both")],
                         [None, 3, 2])
        self.assertEqual(joint["right_given_left"][1]["loss"], 2)
        self.assertIsNone(joint["left_given_right"][1]["loss"])
        self.assertAlmostEqual(joint["right"][2]["gap"], .6)
        self.assertAlmostEqual(joint["both"][2]["gap"], 1.2)
        self.assertEqual(sweeps(2, 3)["both"], [(0, 0), (1, 1), (2, 2), (2, 3)])
        self.assertEqual(sweeps(0, 0)["left"], [(0, 0)])
        tables = aggregate(results)
        self.assertEqual(tables["paired"], [dict(group="lost", left=0, right=3, both=2, nuclei=1)])

    def test_frozen_path_and_boundaries(self):
        _, pools, full, _ = fixture()
        separated = [pools[0], None]+pools[2:6]+[None, pools[-1]]
        runs = paths(separated, best_path(separated), 2, 5)
        self.assertEqual(len(runs["left"]), 1)
        self.assertEqual(len(runs["right"]), 2)
        with self.assertRaises(ValueError):
            paths(separated, best_path(separated), 1, 5)
        with self.assertRaises(ValueError):
            paths(pools, [p.triples[0] for p in pools], 2, 5)
        np.testing.assert_equal(best_path(pools), full)

    def test_margins_vs_enumeration(self):
        weights = [-8., 2., 1., 1., 1., -2., -9.]
        pools = [frame(w) for w in weights]
        for steps in paths(pools, best_path(pools), 2, 5).values():
            for prev, point in zip(steps, steps[1:]):
                left, right = point.left, point.right
                w = weights[2-left:5+right]
                def objective(s):
                    return (sum(a*b for a, b in zip(w, s))
                            + 6*sum(i != j for i, j in zip(s, s[1:])))
                states = list(product(range(2), repeat=len(w)))
                fixed = tuple(prev.picks[:, 1]-1)
                constrained = min(objective(s) for s in states if s[left:left+3] == fixed)
                delta = loss_cost(pools, 2, prev, point)
                self.assertAlmostEqual(delta["gap"], constrained-min(map(objective, states)))

    def test_recovery_and_late_relapse(self):
        def timing(flags):
            return events([dict(changed=i == 1, ok=f) for i, f in enumerate(flags)])
        self.assertEqual(timing([1, 1, 0, 1, 0, 0]),
                         dict(change=1, loss=2, recovery=3, persistent=4))
        self.assertIsNone(timing([1, 0, 1])["persistent"])
        self.assertIsNone(timing([0, 0])["loss"])
        self.assertIsNone(timing([1])["change"])

    def test_inclusive_tolerance_and_missing_labels(self):
        fit, pools, full, _ = fixture()
        steps = paths(pools, full, 2, 5)["right"]
        self.assertEqual(decisions(steps, (1,), [1300])[0]["ok"], 1)
        self.assertEqual(decisions(steps, (1,), [1301])[0]["ok"], 0)
        ref = Reading(20, 60, (400, 1200, None))
        self.assertEqual(list(analyze(fit, pools, full, ref)), [("F2", "abstain", {})])

    def test_controls_and_changing_support(self):
        fit, pools, full, ref = fixture()
        pools = [frame(1.)]*len(pools)
        fit.measured[:] = [400, 1200, 2000]
        full = best_path(pools)
        records = list(analyze(fit, pools, full, ref))
        self.assertEqual([r[1] for r in records], ["control"]*3)
        pools[6] = None
        records.extend(analyze(fit, pools, best_path(pools), ref))
        rows = aggregate(records)["curves"]
        right = [r for r in rows if r["role"] == "joint" and r["direction"] == "right"]
        self.assertEqual([r["nuclei"] for r in right], [2, 2, 1, 1])
        self.assertFalse(any(r["loss"] for r in right))

    def test_protected_inputs_and_outputs(self):
        verify()
        with TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                run(Path(temp))
