"""Independent arithmetic checks for 4.7.3 spectral diagnostics."""
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_energy import difference, run, summary, verify
from signal_lab.controlled_speech import stimuli
from signal_lab.formant_energy import (BANDS, FRAME, GRID, HOP, correlation, db,
                                       measure, power, shape, spectra)
from signal_lab.pole_models import prepare
from signal_lab.transforms import window
from signal_lab.vocal_tract import FS


class TestFormantEnergy(unittest.TestCase):
    def test_frame_energy_and_continuous_filter(self):
        x = np.zeros(FRAME+HOP)
        x[HOP-1] = 1.
        original = x.copy()
        z = spectra(x)
        impulse = np.zeros(FRAME)
        impulse[0] = -.97
        expected = (impulse-impulse.mean())*window("Hamming", FRAME)
        self.assertAlmostEqual(power(z)[1, 1].sum(), expected @ expected)
        self.assertEqual(power(z)[0, 1].sum(), 0.)
        np.testing.assert_array_equal(original, x)
        for bad in (x[:10], x[:, None], x+np.nan):
            with self.assertRaises(ValueError):
                spectra(bad)

    def test_exact_decibel_and_flank_masks(self):
        offsets = GRID-1000
        energy = np.ones_like(GRID)
        energy[(offsets > 100) & (offsets <= 300)] = 4.
        energy[offsets == -100] = 25.
        energy[offsets > 300] = 1000.
        contrast, tilt = shape(energy, offsets)
        self.assertAlmostEqual(contrast, 10.)
        self.assertAlmostEqual(tilt, 10*np.log10(4))
        with self.assertRaises(ValueError):
            shape(energy, GRID)
        with self.assertRaises(ValueError):
            db(0., 1.)

    def test_nonadditive_power_and_equal_snr(self):
        wave = np.sin(np.arange(FRAME)*np.pi/6)
        clean = spectra(wave)
        mixed = 1.1*clean
        metrics = measure(clean, mixed, np.array([[500., 1000., 2500.]]),
                          np.array([0]), abs(mixed[1]))
        for band in BANDS:
            self.assertAlmostEqual(metrics[band]["pre_snr"][0], 20.)
            self.assertAlmostEqual(metrics[band]["snr_change"][0], 0.)
        self.assertAlmostEqual(power(mixed).sum()/power(clean).sum(), 1.21)

    def test_noise_pair_and_frozen_grid(self):
        (condition, _, x), (_, _, y), (_, _, z) = islice(stimuli(), 3)
        ref = prepare(x, FS)
        dry = spectra(x)
        np.testing.assert_allclose(abs(dry[1]), ref.magnitude, atol=1e-11)
        data = []
        for wave in (y, z):
            mixed = spectra(wave)
            np.testing.assert_allclose(mixed-dry, spectra(wave-x), atol=1e-11)
            data.append(measure(dry, mixed, condition.reference(ref.times),
                                np.r_[8:14, 16:30], prepare(wave, FS).magnitude))
        for band in BANDS:
            a, b = (d[band] for d in data)
            np.testing.assert_allclose(a["pre_snr"]-b["pre_snr"], 10, atol=1e-8)
            np.testing.assert_allclose(a["signal_gain"]-a["noise_gain"], a["snr_change"], atol=1e-9)
        with self.assertRaises(ValueError):
            measure(dry, mixed, condition.reference(ref.times), np.array([8]), ref.magnitude)

    def test_correlations(self):
        x = np.arange(5.)
        self.assertAlmostEqual(correlation(x, 100-3*x), -1)
        self.assertAlmostEqual(correlation(x, 2*x), 1)
        self.assertIsNone(correlation(x[:2], x[:2]))
        self.assertIsNone(correlation(x, x*0))
        with self.assertRaises(ValueError):
            correlation(x, x+np.nan)

    def test_missing_pairs_are_not_zeros(self):
        first = dict(raw_mix_contrast=1., pre_mix_contrast=5., raw_mix_tilt=0.,
                     pre_mix_tilt=2., pre_snr=11., pre_clean_tilt=0.)
        second = dict(first, pre_snr=-1., pre_mix_tilt=4., delta_hz=-6.,
                      abs_hz=6., delta_r=-.1, delta_bw=5.)
        row = summary([first, second])
        self.assertEqual((row["frames"], row["pairs"], row["pre_snr"]), (2, 1, 5.))
        self.assertEqual(row["delta_hz"], -6.)
        self.assertEqual(row["r_snr_abs"], "")
        change = difference(first, second)
        self.assertNotIn("delta_hz", change)
        self.assertEqual(change["pre_mix_tilt"], 2.)
        self.assertEqual(summary([change], changes=True)["delta_hz"], "")
        self.assertEqual(difference(second, dict(second, delta_hz=3.))["delta_hz"], 9.)

    def test_frozen_inputs_and_fresh_path(self):
        verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
