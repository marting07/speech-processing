"""4.9.7: controlled amplitude trajectories with known links and crossings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_ramp as audit
from signal_lab.f3_ramp import follow, inspect
from tests.test_f3_roots import pole


def sample(changes, hz=3000.):
    groups = [(pole(hz),) for _ in range(9)]
    for i, group in changes.items():
        groups[i] = group
    return inspect(groups, [True]*9, 3000.)


class TestF3Ramp(unittest.TestCase):
    def test_identity_at_limits(self):
        r = sample({1: (pole(3100., 600.),)})
        self.assertEqual(r["fine_first"], "none")
        self.assertEqual(r["fine_uninterrupted"], 1)
        self.assertIsNone(r["fine_movement"])
        self.assertEqual(r["fine_direct"], "same")

    def test_reference_exit_is_not_motion_from_anchor(self):
        r = sample({1: (pole(3110.),)}, 3080.)
        self.assertEqual(r["fine_first"], "frequency")
        self.assertEqual(r["fine_frequency"], 1)
        self.assertIsNone(r["fine_movement"])
        self.assertEqual(r["fine_reentry"], 2)
        self.assertEqual(r["fine_uninterrupted"], 0)
        self.assertEqual(r["fine_retained"], 1)
        self.assertEqual(r["coarse_first"], "none")
        self.assertEqual(audit.sensitivity([r])["cross_changed_same_end"], 1)

    def test_order_of_crossings(self):
        r = sample({1: (pole(3090., 601.),), 2: (pole(3130., 700.),)})
        self.assertEqual((r["fine_first"], r["fine_frequency"], r["fine_width"]), ("width", 2, 1))
        self.assertEqual(r["coarse_first"], "same_step")
        self.assertEqual(r["fine_movement"], 2)
        self.assertEqual(r["fine_reentry"], 3)

    def test_unmatched_is_censored_and_not_reconnected(self):
        r = sample({1: (pole(2990.), pole(3010.))})
        self.assertEqual((r["fine_stop"], r["fine_first"]), ("ambiguous", "censored"))
        self.assertEqual(r["fine_break"], 1)
        self.assertIsNone(r["hz8"])
        self.assertIsNone(r["fine_retained"])
        self.assertEqual(r["state8"], "accepted")
        self.assertEqual(r["fine_direct"], "second_only")
        self.assertEqual(audit.progress([r], 2)["linked"], 0)

    def test_prebreak_evidence_survives(self):
        r = sample({1: (pole(3120.),), 2: ()})
        self.assertEqual((r["fine_first"], r["fine_stop"]), ("frequency", "empty"))
        self.assertEqual(r["coarse_first"], "censored")
        self.assertEqual(r["fine_break"], 2)
        r = sample({1: None})
        self.assertEqual(r["fine_stop"], "unresolved")
        path = follow([(pole(3000),), None]+[(pole(3000),)]*7, [True, False]+[True]*7, 3000)
        self.assertEqual(path.stop, "gate")

    def test_endpoint_can_depend_on_stride(self):
        changes = {i: (pole(3000.+i*35),) for i in range(1, 8)}
        changes[8] = (pole(3020.), pole(3280.))
        r = sample(changes)
        self.assertEqual(r["fine_direct"], "different")
        self.assertEqual(r["fine_coarse"], "same")
        self.assertEqual(r["fine_replacement"], 8)
        self.assertEqual((r["state8"], r["valid8"]), ("accepted", 0))

    def test_no_anchor_and_grid(self):
        a = sample({0: ()})
        b = sample({0: (pole(2975), pole(3025))})
        self.assertEqual(b["fine_stop"], "source_tie")
        self.assertEqual(audit.totals([a, b], "fine")["anchors"], 0)
        with self.assertRaises(ValueError):
            follow([], [], 3000.)
        with self.assertRaises(ArithmeticError):
            audit.ramp(np.zeros(2), np.ones(2), np.zeros(2), None)

    def test_frozen_inputs_and_exclusive_output(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
