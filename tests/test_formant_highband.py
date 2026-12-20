"""Controls for the synthetic high-band intervention, 4.7.4."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_highband import aggregate, paired, run, verify
from signal_lab.formant_highband import CELLS, GEOMETRY, contrast, mixtures
from signal_lab.vocal_tract import FS


def row(candidate=True, hit=True, shift=0., local=0.):
    values = dict(candidate=candidate, detected=True, hit=hit, raw_f2=0., pre_f2=local,
                  raw_high=0., pre_high=0., noise=np.array([1+1j]))
    if shift is not None:
        values.update(dict.fromkeys(GEOMETRY, shift))
    return values


class TestHighBand(unittest.TestCase):
    def test_cutoff_and_nyquist_preserve_phase(self):
        t = np.arange(2560)/FS
        voice = .2*np.sin(2*np.pi*2650*t)
        low = .02*np.cos(2*np.pi*1996.875*t+.15)
        high = .01*np.sin(2*np.pi*2000*t+.7)+.015*np.cos(2*np.pi*4000*t)
        noise = low+high
        cells = dict(mixtures(voice, voice+noise, voice+np.sqrt(10)*noise))
        self.assertEqual(tuple(cells), CELLS)
        for (a, b), x in cells.items():
            expected = voice+10**((20-a)/20)*low+10**((20-b)/20)*high
            np.testing.assert_allclose(x, expected, atol=1e-12, rtol=0)
            self.assertFalse(x.flags.writeable)

    def test_endpoint_identity_and_unpaired_rejection(self):
        x = np.linspace(-.02, .02, 240)
        y, z = x+x, x+x*np.sqrt(10)
        cells = dict(mixtures(x, y, z))
        np.testing.assert_array_equal(cells[20, 20], y)
        np.testing.assert_array_equal(cells[10, 10], z)
        self.assertTrue(y.flags.writeable and z.flags.writeable)
        with self.assertRaises(ValueError):
            list(mixtures(x, y, z+.001))
        with self.assertRaises(ArithmeticError):
            list(mixtures(x, y+2, z))

    def test_missing_geometry_not_imputed(self):
        first = contrast(row(shift=-4.), row(False, False, shift=11.), 1)
        lost = contrast(row(), row(False, False, shift=None), 2)
        got = paired([first, lost])
        self.assertEqual((got["frames"], got["pairs"], got["positive"]), (2, 1, 1))
        self.assertEqual(got["delta_hz"], 15.)
        self.assertEqual((got["candidate_loss"], got["hit_loss"]), (2, 2))
        self.assertEqual(paired([lost])["delta_hz"], "")
        self.assertEqual(paired([])["max_abs_pre_f2"], "")

    def test_sign_per_configuration_not_per_frame(self):
        rows = [contrast(row(False, False), row(shift=d), i)
                for i, d in [(1, 10.), (1, -30.), (2, 10.), (3, 0.)]]
        result = paired(rows)
        self.assertEqual([result[k] for k in ("positive", "negative", "zero")], [1, 1, 1])
        self.assertEqual(result["hit_gain"], 4)

    def test_local_mask_uses_f2_for_both_roles(self):
        groups, comparisons = defaultdict(list), defaultdict(list)
        for i, d in enumerate((-.1, .10001)):
            cells = {key: {role: row(local=d if key[1] == 10 else 0.)
                           for role in ("F2", "F3")} for key in CELLS}
            aggregate(groups, comparisons, "steady", cells, i)
        for role in ("F2", "F3"):
            key = "steady", role, (20, 20), (20, 10)
            self.assertEqual(len(comparisons[key+("all",)]), 2)
            self.assertEqual(len(comparisons[key+("local",)]), 1)

    def test_relative_complex_perturbation_is_not_power_change(self):
        a = row()
        change = contrast(a, dict(a, noise=-a["noise"]), 0)
        self.assertEqual(change["relative"], 2.)
        self.assertEqual(change["pre_f2"], 0.)

    def test_frozen_inputs_and_existing_output(self):
        verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
