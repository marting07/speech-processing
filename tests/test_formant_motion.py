"""Synthetic controls for the paired 4.7.2 pole analysis."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.audit_formant_motion import compare, run, verify
from signal_lab.controlled_speech import FS, stimuli
from signal_lab.formant_motion import (ORDERS, Pole, anchor, barrier, convergence, describe,
                                       extract, motion, nearest)
from signal_lab.formant_origins import replay


def pole(f, bw=100., kept=True):
    return Pole(f, bw, float(np.exp(-np.pi*bw/FS)), kept)


class TestMotion(unittest.TestCase):
    def test_root_conversion_and_missing_solutions(self):
        z = np.exp(np.pi*(-90+2j*1200)/FS)
        spectrum = np.ones(121)
        result, = describe(np.array([z, z.conjugate(), 0.5, z*2]), spectrum)
        self.assertAlmostEqual(result.hz, 1200)
        self.assertAlmostEqual(result.bw, 90)
        self.assertTrue(result.admitted)
        self.assertIsNone(describe(np.full(6, np.nan+0j), spectrum))
        with self.assertRaises(ValueError):
            describe(np.array([z, np.nan]), spectrum)

    def test_separate_barriers(self):
        self.assertEqual(barrier(None, 900, False), "gate")
        self.assertEqual(barrier(None, 900, True), "unresolved")
        self.assertEqual(barrier((), 900, True), "absent")
        self.assertEqual(barrier((pole(3800, kept=False),), 3750, True), "frequency")
        for widths, why in [([601], "wide"), ([9], "narrow"), ([4, 700], "mixed"),
                            ([10, 600], "support")]:
            row = tuple(pole(800, b, False) for b in widths)
            self.assertEqual(barrier(row, 900, True), why)
        with self.assertRaises(ValueError):
            barrier((pole(800),), 900, True)

    def test_anchor_is_not_nearest_raw_root(self):
        low = pole(800)
        row = (pole(900, 700, False), pole(1000), low)
        self.assertIs(anchor(row, 900), low)
        self.assertIsNone(anchor(row, 699))

    def test_signed_motion_and_ambiguous_neighbors(self):
        x, y = pole(800), pole(600, 700, False)
        counts = motion((x,), (y,), x)
        self.assertEqual(counts["delta_deg"], -9.)
        self.assertEqual(counts["abs_hz"], 200)
        self.assertEqual(counts["delta_bw"], 600)
        self.assertAlmostEqual(counts["delta_r"], y.radius-x.radius)
        self.assertEqual(counts["crossed"], 1)
        self.assertIsNone(nearest((pole(600), pole(1000)), x))
        self.assertEqual(motion((x, pole(610)), (y,), x)["unpaired"], 1)
        self.assertEqual(motion((x,), None, x)["unpaired"], 1)

    def test_convergence_controls(self):
        a, b = pole(400), pole(800)
        mid = pole(600, 400)
        self.assertEqual(convergence(a, b, (mid,)), (True, True, True))
        self.assertEqual(convergence(a, b, (pole(600),)), (True, True, False))
        self.assertEqual(convergence(a, b, (mid, pole(900))), (True, False, False))
        self.assertEqual(convergence(a, b, (pole(850),)), (True, False, False))
        self.assertFalse(convergence(a, a, (mid,))[0])
        self.assertFalse(convergence(a, b, None)[0])

    def test_one_order_saves_union_and_final_loss_is_separate(self):
        row = (pole(300), pole(900), pole(2500))
        clean = dict.fromkeys((*ORDERS, "union"), row)
        noisy = dict.fromkeys(ORDERS, ())
        noisy[10] = noisy["union"] = (pole(950), pole(2500, 810, False))
        items = {(t, k): v for t, k, v in compare(clean, noisy, [300, 900, 2500],
                                                   True, [False, False, True])}
        self.assertEqual(items["availability", ("F2", 10)]["exclusive"], 1)
        self.assertEqual(items["availability", ("F2", "union")]["lost"], 0)
        self.assertEqual(items["availability", ("F2", 6)]["absent"], 1)
        self.assertEqual(items["linked", ("F3",)]["wide"], 1)
        self.assertEqual(items["motion", ("F3", 10, "lost")]["crossed"], 1)

    def test_frozen_parity_and_no_overwrite(self):
        verify()
        _, _, audio = next(stimuli())
        _, frames = replay(audio)
        self.assertEqual(len(extract(audio, frames)), 30)
        frames[8] = replace(frames[8], admitted=np.array([-1.]))
        with self.assertRaises(ValueError):
            extract(audio, frames)
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            run(Path(tmp))
