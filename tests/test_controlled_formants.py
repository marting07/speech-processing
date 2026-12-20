"""Synthetic and arithmetic controls for stage 4.7; no private panel required."""
from collections import defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_controlled_formants import (METHODS, Totals, accumulate, infer,
                                                   masks, measure, run, tables, verify)
from signal_lab.controlled_speech import (FS, LENGTH, LOCI, ONSET, STEADY, Condition,
                                          conditions, resonator, stimuli, synthesize)
from signal_lab.vocal_tract import VOWELS, WIDTHS


def centers():
    return (np.arange(30)*80+119.5)/FS


class ControlledTests(unittest.TestCase):
    def test_factorial_design_and_bounds(self):
        items = list(conditions())
        self.assertEqual(len(set(items)), 240)
        for c in items:
            hz, widths = c.parameters(np.arange(ONSET, LENGTH))
            self.assertTrue((np.diff(hz, axis=1) >= 180).all())
            self.assertTrue(((hz > 100) & (hz < FS/2)).all())
            self.assertTrue((widths > 0).all())
            np.testing.assert_allclose(hz[0], np.array(LOCI[c.onset])/c.length_ratio)
            np.testing.assert_allclose(hz[-1], np.array(VOWELS[c.vowel])/c.length_ratio)
            np.testing.assert_allclose(widths[-1], np.array(WIDTHS)*c.width_ratio)
        with self.assertRaises(ValueError):
            Condition("x", "burst", 1., 115, 1., 0)

    def test_resonator_against_closed_form_impulse(self):
        n = np.arange(400)
        theta = 2*np.pi*1234/FS
        radius = np.exp(-np.pi*95/FS)
        expected = radius**n*np.sin((n+1)*theta)/np.sin(theta)
        actual = resonator((n == 0).astype(float), np.full(len(n), 1234), np.full(len(n), 95))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_frame_truth_and_exclusions(self):
        c = Condition("i", "burst", 1., 205, 1., 0)
        hz = c.reference(np.array([.02, .08, .12, .16, .32]))
        self.assertTrue(np.isnan(hz[[0, 4]]).all())
        np.testing.assert_allclose(hz[2], (np.array(LOCI["burst"])+VOWELS["i"])/2)
        times = centers()
        parts = masks(times)
        np.testing.assert_equal(np.sum(list(parts.values()), axis=0), np.ones(30))
        np.testing.assert_equal(np.flatnonzero(parts["mixed"]), [6, 7, 14, 15])
        np.testing.assert_equal(np.flatnonzero(parts["transition"]), np.arange(8, 14))
        expected = .5-.5*np.cos(np.pi*119.5/640)
        np.testing.assert_allclose(c.reference(times)[8], hz[1]*(1-expected)+hz[3]*expected)
        with self.assertRaises(ValueError):
            masks(times+.5/FS)

    def test_noise_pairing_and_reproducibility(self):
        clean, medium, noisy = list(islice(stimuli(), 3))
        np.testing.assert_equal(clean[2], next(stimuli())[2])
        np.testing.assert_allclose((medium[2]-clean[2])*np.sqrt(10), noisy[2]-clean[2],
                                   atol=1e-12, rtol=0)
        for spec, snr, signal in (medium, noisy):
            self.assertEqual(spec, clean[0])
            self.assertLessEqual(abs(signal).max(), .900000001)
            x = clean[2][ONSET:]
            noise = signal[ONSET:]-x
            self.assertAlmostEqual(20*np.log10(np.linalg.norm(x)/np.linalg.norm(noise)), snr)

    def test_intensity_and_consonant(self):
        def audio(level):
            return synthesize(Condition("o", "burst", 1., 115, 1., level), 79)
        first, second = audio(0), audio(-12)
        self.assertFalse(first[:480].any())
        self.assertTrue(first[480:ONSET].any())
        np.testing.assert_equal(first[STEADY:], second[STEADY:])
        mid = (ONSET+STEADY)//2
        self.assertAlmostEqual(second[mid]/first[mid], 10**(-6/20))

    def test_abstentions_and_paired_changes(self):
        truth = np.tile([400., 1100., 2300.], (5, 1))
        y = truth.copy()
        y[0] += 100
        y[1, 0] += 101
        y[2] = np.nan
        y[3, 2] += 400
        item = measure(y, truth, np.ones(5, bool), np.array([0, 1, 0, 0, 1], bool))
        self.assertEqual((item.frames, item.detected, item.joint100, item.upper100), (5, 4, 2, 3))
        self.assertEqual((item.gains, item.losses, item.jumps, item.adjacent), (1, 1, 1, 2))
        self.assertEqual(item.row(True)["mae_f3"], 125.)
        self.assertEqual(item.row(True)["percent"], 40.)

    def test_aggregate_separates_regions_and_checks_masks(self):
        c = next(conditions())
        times = centers()
        y = np.tile([400., 1100., 2300.], (30, 1))
        series = {key: y.copy() for key in METHODS}
        groups = defaultdict(Totals)
        accumulate(groups, c, None, times, series)
        total = groups["all", "all", "voiced", "4.5"]
        self.assertEqual((total.frames, total.clips, total.adjacent), (20, 1, 18))
        self.assertNotIn("joint100", tables(groups)["coverage"][0])
        series["A"][10] = np.nan
        with self.assertRaises(ValueError):
            accumulate(groups, c, None, times, series)

    def test_audio_only_and_freeze(self):
        verify()
        c, _, audio = next(stimuli())
        saved = audio.copy()
        times, predictions = infer(audio)
        self.assertEqual(set(predictions), set(METHODS))
        self.assertEqual(c.reference(times).shape, (30, 3))
        np.testing.assert_equal(saved, audio)
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
