"""4.5.3: deterministic checks, no recordings needed."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_costs import aggregate, run, verify
from signal_lab.formant_context import paths
from signal_lab.formant_costs import acoustic, compare, components, region, term_bank
from signal_lab.formant_assignment import replay
from signal_lab.formant_tracking import best_path
from signal_lab.multiorder import Pool, pool
from signal_lab.vocal_tract import VOWELS, synthesize


def fixture():
    # State B replaces F2 and F3, both moves exceed 450 Hz. The first
    # right frame alone does not flip the core; the second makes B win.
    pools, bank = [], {}
    for j, weight in enumerate((1., 1., 1., -2., -10.)):
        hz = np.array([400., 1200., 1800., 2600.])
        score = np.zeros((4, 3))
        score[2, 1] = weight
        pools.append(Pool(hz, np.full(4, 80.), np.full(4, 8),
                          np.array([[0, 1, 2], [0, 2, 3]]), score, score))
        bank[j] = np.zeros((4, 3, 5))
        bank[j][:, :, 0] = score
    return pools, bank


class CostTests(unittest.TestCase):
    def test_all_five_terms_and_mismatch(self):
        spectrum = np.ones(121)
        mdl = np.array([0., 20., 60., 100.])
        p = pool([(400., 45., 6), (475., 90., 8), (1400., 100., 10),
                  (3000., 135., 12)], spectrum, mdl)
        parts = components(p, spectrum, mdl)
        np.testing.assert_allclose(parts[0, 0], [.1, -.4, 0., 0., -.3])
        np.testing.assert_allclose(parts[3, 1], [.3, -.4, .8, 2., 0.])
        with self.assertRaises(ArithmeticError):
            components(replace(p, consensus=p.consensus+.01), spectrum, mdl)

    def test_replay_synthetic_vowel(self):
        audio, _ = synthesize(VOWELS["a"], VOWELS["i"], seconds=.3)
        fit, pools, _ = replay(audio.samples)
        bank = term_bank(audio.samples, fit, pools)
        self.assertGreater(len(bank), 0)
        for i, values in bank.items():
            np.testing.assert_allclose(values.sum(axis=2), pools[i].consensus)

    def test_exterior_and_cap_in_both_directions(self):
        pools, bank = fixture()
        for direction in ("right", "left"):
            start = 0 if direction == "right" else 2
            if start:
                pools = pools[::-1]
                bank = {4-j: v for j, v in bank.items()}
            points = paths(pools, best_path(pools), start, start+3)[direction]
            totals, roles, trace = compare(pools, bank, start, *points[1:])
            # AAAAA costs 0, AAABB costs -6, AAAAB costs -4;
            # the free BBBBB costs -9. Retaining AAA therefore costs 3.
            self.assertAlmostEqual(totals["gap"], 3.)
            self.assertAlmostEqual(totals[direction+"_cross"], 6.)
            self.assertEqual([r[direction+"_cross"] for r in roles], [0., 3., 3.])
            np.testing.assert_equal(trace[0][-1], [0., 600., 800.])
            self.assertEqual(totals["outer_edges"], 0.)
            self.assertEqual(totals["local_inside"], -3.)
            self.assertEqual(totals["local_outside"], 0.)

    def test_no_change_and_bad_pick(self):
        pools, bank = fixture()
        prev, cur = paths(pools, best_path(pools), 0, 3)["right"][:2]
        totals, _, _ = compare(pools, bank, 0, prev, cur)
        self.assertTrue(all(v == 0 for v in totals.values()))
        with self.assertRaises(ValueError):
            compare(pools, bank, 0, replace(prev, picks=prev.picks+5), cur)

    def test_spectral_and_temporal_controls(self):
        tv, db = acoustic([[0., 1., 0.], [0., 2., 0.]])
        self.assertEqual(tv, 0.)
        self.assertAlmostEqual(db, 20*np.log10(2))
        tv, db = acoustic([[1., 0., 1.], [0., 1., 0.]])
        self.assertEqual((tv, db), (1., 0.))
        with self.assertRaises(ValueError):
            acoustic(np.zeros((2, 5)))
        marks = {"u": (10, 40), "n": (50, 90)}
        self.assertEqual(region(10, marks), "u")
        self.assertIsNone(region(40, marks))
        self.assertEqual(region(50, marks), "n")

    def test_locked_inputs_and_incomplete_schedule(self):
        verify()
        with self.assertRaises(ValueError):
            list(aggregate([], {("right", 3): {"nuclei": "1"}}, {}))
        key = ("right", 3)
        row = dict.fromkeys(("local_inside", "inner", "left_cross", "right_cross",
                             "local_outside", "outer_edges", "gap"), 0.)
        with self.assertRaisesRegex(ValueError, "Control coverage"):
            list(aggregate([("margins", (*key, "lost"), row)],
                           {key: dict(row, nuclei=1)}, {key: dict(nuclei=6)}))
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
