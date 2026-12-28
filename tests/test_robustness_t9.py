"""Synthetic-only tests for noise and paired scoring."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments import robustness_t9 as audit


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.x = np.pad(np.random.default_rng(17).normal(size=3200), 800)

    def test_levels_and_shared_noise(self):
        mixes = dict(audit.mixtures(self.x, 11))
        self.assertEqual(len(mixes), 6)
        for kind in ("white", "colored"):
            unit = mixes[kind+"_0"]-self.x
            for level in (0, 10, 20):
                noise = mixes[f"{kind}_{level}"]-self.x
                self.assertAlmostEqual(10*np.log10(np.sum(self.x**2)/np.sum(noise**2)), level)
                np.testing.assert_allclose(noise*10**(level/20), unit, atol=1e-12)
        self.assertFalse(np.array_equal(mixes["white_0"], mixes["colored_0"]))
        with self.assertRaises(ValueError):
            list(audit.mixtures(np.zeros(100), 0))

    def test_fixed_bounds_same_mixture(self):
        with patch.object(audit.dev.corpus.profile, "energy_cut",
                          side_effect=lambda x: (x[23:-99], "accepted")):
            rows = dict(audit.cuts(self.x, 4))
        self.assertEqual(len(rows), 13)
        for key, wave in audit.mixtures(self.x, 4):
            np.testing.assert_array_equal(rows["fixed_"+key], wave[23:-99])
            np.testing.assert_array_equal(rows["redetect_"+key], wave[23:-99])

    def test_recovered_and_rejected(self):
        with patch.object(audit.dev.corpus.profile, "energy_cut",
                          side_effect=[(None, "none")]+[(self.x, "accepted")]*6):
            rows = dict(audit.cuts(self.x, 2))
        self.assertIsNone(rows["fixed_white_0"])
        self.assertIsNotNone(rows["redetect_white_0"])
        with patch.object(audit.dev.corpus.profile, "energy_cut", return_value=(self.x.copy(), "accepted")):
            with self.assertRaises(ValueError):
                list(audit.cuts(self.x, 2))

    def test_speaker_weighting(self):
        stats = audit.speaker_stats(np.array([1, -1, 0, 0, 0]), np.array([0, 1, 1, 1, 2]))
        self.assertAlmostEqual(stats["mean"], (1-1/3)/3)
        self.assertAlmostEqual(stats["std"], np.std([1, -1/3, 0]))
        self.assertEqual([stats[k] for k in ("improved", "tied", "worsened")], [1, 1, 1])

    def test_paired_scoring_and_parity_gate(self):
        truth = np.arange(10)
        base = truth[:9]
        reference = audit.dev.score(truth, base, base)[1]["confusion"]
        pred = dict(original=(base, base), fixed_white_0=(base, np.zeros(9, dtype=int)),
                    redetect_white_0=(truth[1:], truth[1:]))
        result = audit.compare(truth, truth, pred, reference)
        row = result["redetect_white_0"]
        self.assertEqual([row[k] for k in ("gained", "lost", "vs_fixed_gained", "vs_fixed_lost")],
                         [1, 1, 9, 1])
        self.assertEqual(row["confusion"][0][10], 1)
        self.assertEqual(row["top1"], .9)
        with self.assertRaises(ValueError):
            audit.compare(truth, truth, pred, [])

    def test_references_and_panel(self):
        self.assertEqual(len(audit.references()), 17)
        self.assertEqual(len(audit.prepare([self.x])), 13)
        with patch.object(audit, "T72", "0"*64), self.assertRaises(ValueError):
            audit.references()
