"""Controls for the paired, read-only Burg root audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import audit_burg_geometry as audit
from signal_lab.burg_geometry import (
    acoustic, continuity, correspondence, count_pairs, coverage, extract, topology,
)
from signal_lab.formant_energy import GRID
from signal_lab.formant_motion import Pole, motion


def pole(f, b=120.):
    return Pole(f, b, np.exp(-np.pi*b/8000), 10 <= b <= 600)


class TestBurgGeometry(unittest.TestCase):
    def test_pair_count_conjugacy_and_real_tolerance(self):
        roots = np.array([.2+.3j, .2-.3j, .8+1e-7j, .8-1e-7j, 1.1j, -1.1j])
        self.assertEqual(count_pairs(roots), 2)
        self.assertEqual(count_pairs(np.array([.1, -.2])), 0)
        self.assertIsNone(count_pairs(np.full(6, np.nan+1j*np.nan)))
        with self.assertRaises(ValueError):
            count_pairs(np.array([np.nan, .2]))
        with self.assertRaises(ArithmeticError):
            count_pairs(np.array([.1j, -.2j]))
        with self.assertRaises(ArithmeticError):
            count_pairs(np.array([.1j, .2]))

    def test_gate_and_solver_are_not_pair_loss(self):
        def bank(n, periodic=True):
            return SimpleNamespace(periodic=[periodic], pairs=[{6: n}])
        old = bank(3)
        for new, outcome in ((bank(None, False), "gate"), (bank(None), "unresolved"),
                             (bank(3), "same"), (bank(1), "fewer")):
            self.assertEqual(topology(old, new, 0, 6)[outcome], 1)
        self.assertEqual(topology(old, bank(1), 0, 6)["removed"], 2)
        self.assertEqual(topology(bank(1), old, 0, 6)["added"], 2)

    def test_displacement_and_angular_radial_limits(self):
        src = pole(950.)
        for f, b, label in ((1100., 600., "neither"), (1101., 600., "angle_only"),
                            (1100., 601., "width_only"), (1101., 601., "both")):
            dst = pole(f, b)
            stats = correspondence([src], [dst], src, 1000.)
            self.assertEqual(stats[label], 1)
            self.assertLess(stats["delta_r"], 0.)
            for k, v in motion([src], [dst], src).items():
                self.assertAlmostEqual(stats[k], v)

    def test_ties_and_nonreciprocal_are_unpaired(self):
        src = pole(900.)
        self.assertEqual(correspondence([src], [pole(800.), pole(1000.)], src, 900.)["unpaired"], 1)
        stats = correspondence([src, pole(1100.)], [pole(1090.)], src, 900.)
        self.assertEqual(stats["unpaired"], 1)
        self.assertEqual(correspondence([src], None, src, 900.)["unpaired"], 1)

    def test_retention_can_be_a_different_pole(self):
        src = pole(1000.)
        noisy = [pole(1001., 750.), pole(1090.)]
        stats, source = coverage([src], noisy, 1000., True)
        self.assertEqual(stats["retained"], 1)
        self.assertEqual(correspondence([src], noisy, source, 1000.)["width_only"], 1)

    def test_complex_noise_subtracted_before_squaring(self):
        clean = np.ones(len(GRID), complex)
        stats = acoustic(clean, clean*(1+2j), 1200.)
        self.assertAlmostEqual(stats["local_snr_db"], -10*np.log10(4))
        self.assertAlmostEqual(stats["contrast_db"], 0.)
        self.assertEqual(stats["supported"], 1)
        mixture = clean*.001
        mixture[0] = 1.
        self.assertEqual(acoustic(clean, mixture, 1200.)["supported"], 0)

    def test_neighbor_role_and_transition_boundary(self):
        rows = [{6: [pole(1200.)]}, {6: [pole(1350.)]}, {6: [pole(1500., 650.)]}]
        ref = np.array([[300., 1200., 2500.], [300., 1350., 2500.], [300., 1500., 2500.]])
        self.assertEqual(continuity(rows, ref, [False, True, True], 1, 6, 1),
                         {"neighbors": 1, "covered": 1})
        self.assertEqual(continuity(rows, ref, [True]*3, 1, 6, 2)["covered"], 0)

    def test_union_representatives_not_pooled_duplicates(self):
        row = dict(group="wide", role="F3", bw=810., radius=.73, support_db=-9.,
                   contrast_db=-1., local_snr_db=-3., neighbors=2, covered=1, supported=1)
        rows = [dict(row, order=p, representative=int(p == 8)) for p in (8, 10)]
        summary = audit.acoustic_summary(rows)
        union, = [r for r in summary if r["order"] == "union" and r["role"] == "all"]
        self.assertEqual((union["poles"], union["noise_dominant"], union["neighbors"]), (1, 1, 2))

    def test_frozen_inputs_and_no_overwrite(self):
        audit.verify()
        bank = extract(next(audit.prior.stimuli())[2])
        self.assertEqual(len(bank.times), 30)
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
