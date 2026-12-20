"""Paired noise calibration, reference identity and estimand checks."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_entry as audit
from signal_lab.controlled_speech import Condition, ONSET, STEADY, synthesize
from signal_lab.f3_entry import (attenuate, decisions, global_snr, local_snr, paired_mix,
                                 paired_motion)
from signal_lab.f3_noise import mix, noise_seed
from signal_lab.formant_energy import GRID


class TestF3Entry(unittest.TestCase):
    def setUp(self):
        self.condition = Condition("i", "burst", 1., 115, 1., 0)
        self.zero = synthesize(self.condition, 470097)
        self.seed = noise_seed(97, 1)

    def test_only_entry_changes(self):
        expected = synthesize(replace(self.condition, entry_db=-12), 470097)
        dry = self.zero.copy()
        weak = attenuate(dry)
        # The original synthesizer multiplies by the fade after the entry envelope.
        np.testing.assert_allclose(weak, expected, rtol=4*np.finfo(float).eps, atol=0)
        np.testing.assert_array_equal(dry, self.zero)
        np.testing.assert_array_equal(weak[:ONSET], dry[:ONSET])
        np.testing.assert_array_equal(weak[STEADY:], dry[STEADY:])
        self.assertFalse(weak.flags.writeable)

    def test_identical_additive_noise_without_weak_recalibration(self):
        waves, noise = paired_mix(self.zero, self.seed)
        weak = attenuate(self.zero)
        np.testing.assert_array_equal(waves["zero"], mix(self.zero, self.seed))
        np.testing.assert_array_equal(waves["zero"], self.zero+noise)
        np.testing.assert_array_equal(waves["weak"], weak+noise)
        self.assertAlmostEqual(global_snr(self.zero, noise), 10.)
        self.assertLess(global_snr(weak, noise), 10.)
        self.assertFalse(noise.flags.writeable)
        self.assertFalse(np.array_equal(waves["weak"], mix(weak, self.seed)))
        for bad in (np.zeros_like(weak), weak[:-1], weak*np.nan):
            with self.assertRaises(ValueError):
                paired_mix(bad, self.seed)

    def test_power_not_amplitude_and_local_band(self):
        noise = np.ones((2, len(GRID)), dtype=complex)
        clean = noise.copy()
        clean[0] *= 2j
        clean[1, abs(GRID-3000) <= 180] *= 10j
        values = local_snr(clean, noise, 3000.)
        self.assertAlmostEqual(values["local_db"], 10*np.log10(4))
        self.assertAlmostEqual(values["band_db"], 20.)
        self.assertTrue(0 < values["pre_db"] < values["band_db"])

    def test_gaps_and_smoothing_without_available_f3(self):
        gap = dict(detected=0, available=0, viable=0, local_f3=0, dp_f3=0,
                   final_f3=0, final_joint=0)
        result = decisions({"4.5": gap, "D": gap})
        self.assertEqual((result["base_recovered"], result["d_lost"]), (0, 0))
        a = dict(gap, detected=1, final_f3=1)
        b = dict(a, final_f3=0)
        result = decisions({"4.5": a, "D": b})
        self.assertEqual((result["base_recovered"], result["base_without"]), (1, 1))
        with self.assertRaises(ArithmeticError):
            decisions({"4.5": a, "D": gap})

    def test_common_motion_requires_two_matches(self):
        hit = dict(match="paired", agree=1, **dict.fromkeys(audit.MOVEMENT, -.2))
        miss = dict(match="other_root", agree=0, **dict.fromkeys(audit.MOVEMENT, ""))
        row = paired_motion(miss, hit)
        self.assertEqual((row["both"], row["agree_both"], row["weak_abs_r"]), (0, 0, ""))
        row = paired_motion(hit, dict(hit, agree=0))
        self.assertEqual((row["both"], row["agree_both"], row["zero_abs_r"]), (1, 0, .2))

    def test_paired_changes_not_difference_of_medians(self):
        rows = [dict(weak_x=x, zero_x=y) for x, y in [(0, 5), (3, 4), (4, 0)]]
        self.assertEqual(audit.differences(rows, "x"), dict(weak=3, zero=4, delta=1))
        rows[-1]["zero_x"] = 9
        self.assertEqual(audit.differences(rows, "x"), dict(weak=3, zero=5, delta=5))
        binary = [dict(weak_x=x, zero_x=y) for x, y in [(0, 1), (1, 0), (1, 1), (0, 1)]]
        self.assertEqual(audit.binary(binary, "x"), dict(weak=2, zero=3, gain=2, loss=1, net=1))

    def test_frozen_chain_and_protection(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
