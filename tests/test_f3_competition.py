"""4.8.9: controls for the paired diagnostic, independent of the study cohort."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import audit_f3_competition as audit
from signal_lab.f3_competition import (
    GRID, acoustic_features, classify, continuity, fixed_lower, votes,
)
from signal_lab.formant_costs import TERMS


class TestF3Competition(unittest.TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(
            hz=np.array([400., 1200., 2110., 2200., 2300., 2900.]),
            order=np.array([6, 8, 10, 12, 6, 8]),
            triples=np.array([[0, 1, 3], [0, 1, 4], [0, 1, 5], [0, 2, 5]]))

    def test_f2_reassignment_requires_identical_index(self):
        c = [0, 2, 5]
        self.assertEqual(classify(c, [0, 1, 2], "F2+F3", False), "reassigned")
        self.assertEqual(classify(c, [0, 1, 3], "F2+F3", False), "other_double")
        self.assertEqual(classify(c, [0, 1, 2], "F2+F3", True), "control")
        self.assertEqual(classify(c, [0, 2, 4], "F3", False), "only_f3")
        self.assertIsNone(classify(c, [0, 1, 5], "F2", False))

    def test_role_eligibility_excludes_lower_only_votes(self):
        a = votes(self.pool, 3, "4.5")
        b = votes(self.pool, 3, "D")
        self.assertEqual((a["eligible"], a["backing"]), (3, 2))
        self.assertEqual((b["eligible"], b["backing"]), (2, 1))
        self.assertAlmostEqual(a["vote"], .4+1/3)
        self.assertAlmostEqual(b["vote"], 1/6)

    def test_missing_neighbor_and_wrong_role(self):
        pools = [self.pool, self.pool, None]
        covered = continuity(pools, [True]*3, 1, 2200., 12)
        self.assertEqual(covered, dict(neighbors=2, same_order=1, any_order=1))
        # Pole 2 is near 2110 but never appears as F3.
        covered = continuity(pools, [True, True, False], 1, 2110., 10)
        self.assertEqual(covered, dict(neighbors=1, same_order=0, any_order=1))
        self.assertEqual(continuity(pools, [True]*3, 0, 1200., 8)["any_order"], 0)

    def test_fixed_lower_uses_only_compatible_indices(self):
        values = np.zeros((4, 3, len(TERMS)))
        scores = np.array([3., 1., 0., -1.])
        values[:, 2, 0] = scores
        ranking = SimpleNamespace(frame=self.pool, scores=scores, values=values)
        fixed = fixed_lower(ranking, 2, 2200.)
        self.assertEqual(fixed, dict(replacements=2, replacement_pole=4, replacement_gap=1.))
        self.assertEqual(fixed_lower(ranking, 3, 2200.)["replacements"], 0)

    def test_spectral_subtraction_precedes_energy(self):
        clean = np.ones(len(GRID), complex)
        mixture = clean*(1+2j)
        result = acoustic_features(clean, mixture, 2500.)
        self.assertAlmostEqual(result["noise_power"], 4*result["clean_power"])
        self.assertAlmostEqual(result["local_snr_db"], -10*np.log10(4))
        for k in ("contrast_db", "clean_contrast", "noise_contrast"):
            self.assertAlmostEqual(result[k], 0.)

    def test_shared_pairs_match_both_poles_and_frame(self):
        row = dict(config=1, frame=8, c_pole=3, i_pole=2, group="only_f3", f3_gap=.2)
        for prefix in ("c_", "i_"):
            for k in (*audit.METRICS, "order"):
                row[prefix+k] = 1
        for t in TERMS:
            row["cost_"+t] = .04
        a = dict(row, path="4.5")
        b = dict(row, path="D", cost_support=.02, f3_gap=.18)
        self.assertEqual(audit.same_pairs([a, dict(b, i_pole=4)]), [])
        self.assertEqual(audit.same_pairs([a, dict(b, frame=9)]), [])
        self.assertAlmostEqual(audit.same_pairs([a, b])[0]["support"], -.02)
        with self.assertRaises(ArithmeticError):
            audit.same_pairs([a, dict(b, i_hz=100.)])

    def test_frozen_chain_and_output_protection(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
