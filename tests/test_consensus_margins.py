"""Unit and frozen-replay controls for 4.8.8."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_consensus_margins as audit
from signal_lab.consensus_margins import contrast, describe, grids, paired, rank
from signal_lab.formant_costs import TERMS, components
from signal_lab.multiorder import pool

REF = np.array([400., 1300., 2400.])


def ranking(scores):
    # Two correct and two incorrect F3 choices, fixed F1 and F2.
    frame = pool([(f, 100., 8) for f in (400., 1300., 2300., 2500., 2650., 2800.)],
                 np.ones(121), np.zeros(4))
    terms = np.zeros((6, 3, len(TERMS)))
    terms[2:, 2, 0] = scores
    frame = replace(frame, consensus=terms.sum(axis=2),
                    triples=np.array([[0, 1, i] for i in range(2, 6)]))
    return rank(frame, terms)


def inspect(r, target=REF):
    return contrast(r, target, r.frame.triples[1], REF)


class TestConsensusMargins(unittest.TestCase):
    def test_inclusive_correct_pair_and_wrong_winner(self):
        r = ranking([3., 2., 0., 1.])
        c = inspect(r)
        self.assertEqual((c.correct, c.incorrect, c.count, c.hit), (1, 2, 2, False))
        self.assertTrue(c.dp_hit)
        row, roles = describe(r, c, REF)
        self.assertEqual((row["gap"], row["local_gap"], row["leader"]), (2., 2., "width"))
        self.assertEqual((row["correct_rank"], row["outside"]), (3, "F3"))
        self.assertEqual([item["gap"] for item in roles], [0., 0., 2.])

    def test_hit_margin_is_negative(self):
        r = ranking([-1., 2., 0., 1.])
        row, _ = describe(r, inspect(r), REF)
        self.assertEqual((row["local_hit"], row["local_gap"], row["gap"]), (1, 0., -1.))
        self.assertEqual(row["leader"], "width")

    def test_original_order_breaks_ties_not_eps(self):
        r = ranking([0., 1., 0., 5.])
        self.assertTrue(inspect(r).hit)
        r = ranking([0., 1., -1e-10, 5.])
        self.assertFalse(inspect(r).hit)
        row, _ = describe(r, inspect(r), REF)
        self.assertEqual((row["leader"], row["at_correct_cost"]), ("none", 2))

    def test_all_correct_has_no_fictitious_gap(self):
        r = ranking([0., 1., 2., 3.])
        r = rank(replace(r.frame, triples=r.frame.triples[:2]),
                 np.pad(r.frame.consensus[:, :, None], ((0, 0), (0, 0), (0, 4))))
        c = inspect(r)
        row, roles = describe(r, c, REF)
        self.assertEqual(row["gap"], "")
        self.assertEqual(roles[0]["incorrect_hz"], "")
        self.assertEqual(paired(r, r, c, c)["total"], "")

    def test_requires_all_three_and_admissible_dp(self):
        r = ranking([1., 0., 2., 3.])
        with self.assertRaises(ValueError):
            inspect(r, REF+[120., 0., 0.])
        with self.assertRaises(ValueError):
            contrast(r, REF, np.array([0, 2, 3]), REF)

    def test_fixed_pair_and_switched_minima(self):
        a = ranking([2., 3., 0., 1.])
        b = ranking([5., 0., 4., 2.])
        result = paired(a, b, inspect(a), inspect(b))
        self.assertEqual(result["event"], "gain")
        self.assertEqual((result["fixed"], result["correct_switch"], result["incorrect_switch"]),
                         (-1., -5., 2.))
        self.assertEqual(result["total"], -4.)

    def test_five_terms_reproduce_all_costs_and_no_mutation(self):
        spectrum = np.linspace(.1, 1., 121)
        mdl = np.array([1., 8., 2., 4.])
        frame = pool([(401., 40., 6), (440., 80., 10), (1150., 70., 8),
                      (1950., 170., 12), (3001., 310., 12)], spectrum, mdl)
        terms = components(frame, spectrum, mdl)
        terms.setflags(write=False)
        d, values = grids(frame, terms, spectrum)["D"]
        np.testing.assert_array_equal(values[:, :, 2:4], terms[:, :, 2:4])
        self.assertFalse(np.array_equal(d.consensus, frame.consensus))
        rank(d, values)
        with self.assertRaises(ArithmeticError):
            rank(d, values+1.)

    def test_bin_boundary_never_silently_changes_contrast(self):
        # Frozen pool uses k*Fs/N, while components uses linspace. At exactly
        # 400 Hz the upper 100 Hz endpoint can fall on opposite sides of a bin.
        spectrum = np.linspace(.1, 1., 121)
        mdl = np.zeros(4)
        frame = pool([(400., 40., 6), (1150., 70., 8), (1950., 170., 12)], spectrum, mdl)
        try:
            terms = components(frame, spectrum, mdl)
        except ArithmeticError as exc:
            self.assertIn("Mismatch with frozen cost", str(exc))
        else:
            np.testing.assert_allclose(terms.sum(axis=2), frame.consensus, atol=1e-8, rtol=0)

    def test_frozen_chain_and_exclusive_output(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
