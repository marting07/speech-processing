"""Small oracles for the 4.5.1 audit. No corpus required."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.audit_formant_assignment import run, verify
from scripts.vowel_agreement import Reading
from signal_lab.formant_assignment import classify, contrast, explain, inspect, joint_loss
from signal_lab.formant_tracking import best_path
from signal_lab.multiorder import Pool


def frame(a, b):
    hz = np.array([400., 1200., 2000., 2900.])
    score = np.zeros((4, 3))
    score[1:3, 1] = a, b
    return Pool(hz, np.full(4, 70.), np.full(4, 8),
                np.array([[0, 1, 2], [0, 2, 3]]), score, score)


def example():
    pools = [frame(0, 12)] + [frame(1, 0) for _ in range(3)] + [frame(0, 12)]
    path = best_path(pools)
    hz = np.array([p.hz[t] for p, t in zip(pools, path)])
    local = hz.copy()
    local[1:4] = [400, 2000, 2900]
    fit = SimpleNamespace(times=(119.5+80*np.arange(5))/8000, measured=hz,
                          local=local, smoothed=hz.copy())
    return fit, pools, path, Reading(10, 60, (400, 2000, 2900))


class AssignmentTests(unittest.TestCase):
    def test_roles_and_inclusive_threshold(self):
        p = frame(0, 1)
        def status(target):
            return classify(p, p.triples[0], 1, target)[0]
        self.assertEqual(status(1300), "hit")
        self.assertEqual(status(1301), "absent")
        self.assertEqual(status(2900), "blocked")
        self.assertEqual(status(2000), "omitted")

    def test_exhaustive_margins_and_isolation(self):
        weights = [(0, 9), (2, 0), (0, 1), (4, 0), (9, 0)]
        pools = [None]+[frame(*w) for w in weights]+[None, frame(0, 1)]
        path = best_path(pools)
        # Each switch costs 3 for F2 and 3 for F3. No frozen scoring helper.
        def total(states):
            return (sum(w[s] for w, s in zip(weights, states)) +
                    6*sum(a != b for a, b in zip(states, states[1:])))
        paths = list(product((0, 1), repeat=len(weights)))
        for i in range(len(weights)):
            for s in (0, 1):
                allowed = np.array([s == 0, s == 1])
                expected = min(total(p) for p in paths if p[i] == s)-min(map(total, paths))
                actual = explain(pools, path, i+1, allowed)
                self.assertAlmostEqual(actual["gap"], expected)
                self.assertEqual(len(pools[i+1].triples), 2)
        with self.assertRaises(ValueError):
            contrast(pools, path, {1: allowed, 7: allowed})
        with self.assertRaises(ValueError):
            explain(pools, path, 1, np.zeros(2, bool))

    def test_loose_tie_and_singleton(self):
        pools = [frame(0, 0)]
        result = explain(pools, best_path(pools), 0, np.array([False, True]))
        self.assertEqual(result["reason"], "tie")
        self.assertEqual(result["gap"], 0)

    def test_joint_vs_point_and_edges(self):
        fit, pools, path, ref = example()
        result = list(inspect(fit, pools, path, ref))
        self.assertEqual([r[:3] for r in result], [(2, "lost", 0), (3, "lost", 0)])
        for row in result[0][3]:
            self.assertTrue(row["local_hit"] and row["in_f3"])
            self.assertEqual(row["reason"], "continuity")
        stats, margin = joint_loss(fit, pools, path, ref)
        self.assertEqual(stats["joint_possible"], 3)
        self.assertEqual(stats["both_below"], 3)
        self.assertEqual(stats["isolated_hits"], 3)
        self.assertEqual(stats["isolated_nuclei"], 1)
        self.assertEqual(margin["boundary"], 12)
        self.assertEqual(margin["local_inside"], -3)
        self.assertEqual(margin["gap"], 9)
        self.assertEqual(margin["inner"]+margin["outer"]+margin["local_outside"], 0)
        self.assertIsNone(joint_loss(fit, pools, path, Reading(10, 60, (400, 2000, 3300)))[1])

    def test_abstention_and_missing_label(self):
        fit, pools, path, _ = example()
        ref = Reading(10, 50, (400, 2000, None))
        self.assertEqual(list(inspect(fit, pools, path, ref)), [(2, "abstain", None, [])])

    def test_freeze_and_output_protection(self):
        verify()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"docs").mkdir()
            (root/"docs/formant_tracking_45.sha256").write_text("changed")
            with self.assertRaises(ValueError):
                verify(root)
            with self.assertRaises(FileExistsError):
                run(root)
