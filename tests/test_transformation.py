"""Independent checks for resampling inside voiced grains and PSOLA parity."""
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_transformation as bench
from signal_lab import psola, voice_transform as vt


class TransformationTests(unittest.TestCase):
    def test_subsample_sinusoid_and_alias_attenuation(self):
        n = np.arange(2048)
        offsets = np.arange(40, 1800)
        for factor in (.9, 1.1):
            where, taps = vt._kernel(offsets, factor)
            actual = vt._interpolate(np.sin(2*np.pi*440*n/8000), where, taps)
            expected = np.sin(2*np.pi*440*factor*offsets/8000)
            np.testing.assert_allclose(actual, expected, atol=.001)
        # At 1.10, a 3950 Hz component would fold back below Nyquist.
        high = vt._interpolate(np.sin(2*np.pi*3950*n/8000), where, taps)
        self.assertLess(np.sqrt(np.mean(high**2)), .15)

    def test_endpoint_dc_and_no_wraparound(self):
        for factor in (.9, 1.1):
            offsets = np.arange(-10, 11)
            indices, taps = vt._kernel(offsets, factor)
            for center in (0, 49):
                valid = (center+offsets*factor >= 0) & (center+offsets*factor <= 49)
                where = indices[valid]+center
                actual = vt._interpolate(np.ones(50), where, taps[valid])
                np.testing.assert_allclose(actual, 1., atol=1e-14)
                x = np.zeros(50)
                x[49-center] = 1.
                np.testing.assert_array_equal(vt._interpolate(x, where, taps[valid]), 0.)

    def test_pitch_and_length_independent_of_local_scale(self):
        for hz in (115, 205):
            x = np.sin(2*np.pi*hz*np.arange(4017)/8000)
            x.flags.writeable = False
            for p, d, f in bench.ROUTES:
                base = psola.transform(x, pitch=p, duration=d)
                result = vt.transform(x, pitch=p, duration=d, formants=f)
                bench.check(x, result, base, (p, d, f))
                y = result.samples[400:-400]
                crossings = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
                self.assertAlmostEqual(8000/np.mean(np.diff(crossings))/(hz*p), 1., delta=.02)
                if f == 1.:
                    np.testing.assert_array_equal(result.samples, base.samples)

    def test_no_marks_silence_and_impulse_fallback(self):
        for x in (np.zeros(321), np.r_[1., np.zeros(819), -1.]):
            for f in (.9, 1.1):
                r = vt.transform(x, pitch=1.25, duration=.8, formants=f)
                self.assertEqual(len(r.synthesis), 0)
                self.assertEqual(len(r.samples), round(.8*len(x)))
                np.testing.assert_array_equal(r.samples, psola.transform(x, duration=.8).samples)

    def test_input_contract(self):
        for factor in (False, True, np.inf, np.nan, .89, 1.11, "1", 1j):
            with self.assertRaises(ValueError):
                vt.transform(np.ones(400), formants=factor)
        for x in ([], [1]*319, [1j]*320, [17]*320, [np.nan]*320, [[1]*320]):
            with self.assertRaises(ValueError):
                vt.transform(x, formants=.9)
        for bad in (dict(pitch=False), dict(duration=1.26), dict(pitch=.79), dict(duration=np.nan)):
            with self.assertRaises(ValueError):
                vt.transform(np.zeros(400), formants=1.1, **bad)

    def test_missing_formants_do_not_inflate_goals(self):
        row = dict(hits=1, windows=1, missing=0, early_windows=0, false_voiced=0, no_marks=0,
                   over=0, peak=.7, rms_db=0., error=np.ones(3), baseline=np.full(3, 3.),
                   shift=np.ones(3), deviation=np.zeros(3))
        missing = dict(row, shift=np.full(3, np.nan))
        groups = defaultdict(lambda: [row]*35+[missing]*13)
        with patch.object(bench, "ROUTES", ((1., 1., 1.1),)):
            total = next(bench.summarize(groups))
        self.assertEqual(total["pairs"], 175)
        self.assertEqual(total["direction_f1"], 175)
        self.assertEqual(total["goal_f1"], 0)

    def test_frozen_chain_and_output_guard(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""), self.assertRaises(ValueError):
            bench.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(Path(tmp))
        with self.assertRaises(ValueError):
            bench.check_replay([])

    def test_published_counts_and_frozen_reference(self):
        def read(name):
            with (bench.ROOT/"docs"/name).open(newline="") as stream:
                return list(csv.DictReader(stream))

        rows = read("transformation_71.csv")
        self.assertEqual(len(rows), 198)
        unchanged = [row for row in rows if float(row["formants"]) == 1.]
        for row, original in zip(unchanged, read("psola_57.csv"), strict=True):
            for key in ("panel", "pitch", "duration", "vowel", "signals", "hits", "windows",
                        "missing", "early_windows", "false_voiced", "no_marks", "over", "pairs"):
                self.assertEqual(row[key], original[key])
            for i in (1, 2, 3):
                # 5.7 compared to the input. In 7.1 shift compares to the PSOLA output.
                self.assertEqual(row[f"deviation_f{i}_hz"], original[f"shift_f{i}_hz"])
                self.assertEqual(float(row[f"shift_f{i}_hz"]), 0.)
        groups = defaultdict(dict)
        for row in rows:
            key = tuple(row[field] for field in ("panel", "pitch", "duration", "formants"))
            groups[key][row["vowel"]] = row
        self.assertEqual(len(groups), 33)
        for group in groups.values():
            total = group.pop("all")
            self.assertEqual(set(group), set("aeiou"))
            for key in ("hits", "windows", "missing", "early_windows", "false_voiced",
                        "no_marks", "over", "signals", "pairs",
                        *(f"{metric}_f{i}" for metric in ("direction", "improved") for i in (1, 2, 3))):
                self.assertEqual(int(total[key] or 0), sum(int(r[key] or 0) for r in group.values()))
