"""Independent arithmetic and paired evaluation checks for 6.2."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_wiener as bench
from signal_lab import controlled_speech as speech, enhancement_panel, wiener


class WienerTests(unittest.TestCase):
    def test_mask_with_explicit_dft_and_replicated_neighbors(self):
        x = np.sin(.19*np.arange(561))+.15*np.cos(.45*np.arange(561))
        noise = .25*np.cos(.2*np.arange(421))
        n = np.arange(240)
        basis = np.exp(-2j*np.pi*np.outer(n[:121], n)/240)*(.54-.46*np.cos(2*np.pi*n/239))
        # 421 samples give only two complete calibration frames.
        background = sum(abs(basis @ noise[i:i+240])**2 for i in (40, 120))/2
        padded = np.pad(x, 120)
        powers = [abs(basis @ padded[i:i+240])**2 for i in range(0, 561, 80)]
        result = wiener.enhance(x, noise)
        self.assertEqual(result.gain.shape, (8, 121))
        for i, power in enumerate(powers):
            local = .25*powers[max(0, i-1)] + .5*power + .25*powers[min(7, i+1)]
            expected = np.maximum(.1, 1-background/local)
            np.testing.assert_allclose(result.gain[i], expected, atol=1e-8, rtol=0)

    def test_analytic_gain_is_not_square_root_and_handles_zero_bins(self):
        power = np.array([[4., 0., 0., 10.]])
        noise = np.array([3., 1., 0., 10.])
        np.testing.assert_allclose(wiener._gain(power, noise), [[.25, .1, 1., .1]])

    def test_partial_tail_dc_nyquist_and_silent_calibration(self):
        for n in (1, 240, 241, 809):
            x = .2+(-1.)**np.arange(n)
            x.flags.writeable = False
            result = wiener.enhance(x, np.zeros(400))
            np.testing.assert_allclose(result.samples, x, atol=1e-12)
            np.testing.assert_array_equal(result.gain, 1.)
            silent = wiener.enhance(np.zeros(n), np.ones(400))
            self.assertTrue(np.isfinite(silent.gain).all())
            np.testing.assert_array_equal(silent.samples, 0.)

    def test_common_scaling_changes_only_output_amplitude(self):
        pair = enhancement_panel.panel(0, next(speech.conditions()))["colored", 10]
        a = wiener.enhance(pair.mixture, pair.calibration)
        b = wiener.enhance(-2*pair.mixture, 2*pair.calibration)
        np.testing.assert_allclose(a.gain, b.gain, atol=1e-12)
        np.testing.assert_allclose(-2*a.samples, b.samples, atol=1e-12)
        self.assertLess(bench.measure(pair, 10)["additive"], 1e-12)

    def test_input_contract(self):
        for bad in ([], [1j], [np.nan], np.ones((2, 2)), np.zeros(240001), [17]):
            with self.assertRaises(ValueError):
                wiener.enhance(bad, np.zeros(400))
        for noise in (np.zeros(399), np.full(400, np.inf)):
            with self.assertRaises(ValueError):
                wiener.enhance([1.], noise)

    def test_paired_comparison_counts_ties_and_direction(self):
        cases = [{"power": (delta, voice)} for delta, voice in ((0., 1.), (-3., -2.), (4., -4.))]
        self.assertEqual(bench.paired(cases, "power"),
                         dict(median_advantage_db="0", wins=1, ties=1, losses=1,
                              median_voice_diff_pp="-2"))

    def test_replay_and_protocol_fail_closed(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        with (bench.ROOT/"docs/enhancement_61.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        bench.check_replay(rows)
        with self.assertRaises(ValueError):
            bench.check_replay(rows[:-1])
        for field in ("improved", "median_delta_db", "max_identity"):
            with self.subTest(field=field), self.assertRaises(ArithmeticError):
                bench.check_replay([{**rows[0], field: "1"}, *rows[1:]])
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                bench.run(Path(folder))
