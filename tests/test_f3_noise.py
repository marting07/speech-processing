import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import audit_f3_noise as audit
from signal_lab.f3_noise import (
    CONFIGS, DRAWS, GRID, LENGTH, ONSET, anchor_fields, contrast_delta, mix,
    noise_seed, reversal,
)
from signal_lab.sources import _noise


class TestF3Noise(unittest.TestCase):
    def test_non_overlapping_blocks(self):
        seeds = [noise_seed(c, d) for d in DRAWS for c in CONFIGS]
        self.assertEqual(len(set(seeds)), 960)
        self.assertEqual(seeds[0], 4810001)
        self.assertLessEqual(LENGTH, 4096)
        continuous = _noise(4096+LENGTH, seeds[0])
        np.testing.assert_array_equal(continuous[4096:], _noise(LENGTH, seeds[1]))
        for cfg, draw in ((96, 1), (145, 1), (97, 0), (97, 21)):
            with self.assertRaises(ValueError):
                noise_seed(cfg, draw)

    def test_snr_excludes_onset_and_keeps_dry(self):
        dry = np.linspace(-.15, .15, LENGTH)
        dry[:ONSET] = 0
        copy = dry.copy()
        audio = mix(dry, noise_seed(97, 1))
        np.testing.assert_array_equal(dry, copy)
        np.testing.assert_array_equal(audio, mix(dry, noise_seed(97, 1)))
        self.assertFalse(np.array_equal(audio, mix(dry, noise_seed(97, 2))))
        self.assertFalse(audio.flags.writeable)
        self.assertAlmostEqual(np.mean(audio-dry), 0)
        ratio = np.mean(dry[ONSET:]**2)/np.mean((audio-dry)[ONSET:]**2)
        self.assertAlmostEqual(10*np.log10(ratio), 10)
        self.assertGreater(mix(np.ones(LENGTH), 123).max(), 1)
        for invalid in (dry[:-1], np.zeros(LENGTH), dry*np.nan):
            with self.assertRaises((ValueError, ArithmeticError)):
                mix(invalid, 123)

    def test_fixed_contrast_survives_gap_and_proximity_is_inclusive(self):
        dry = np.ones(len(GRID), complex)
        mixture = dry.copy()
        dry[abs(GRID-3000) < 80] = 4j
        mixture[abs(GRID-2000) < 80] = 3j
        delta = contrast_delta(dry, 3000, 2000)
        anchor = dict(group="only_f3", c_hz=3000, i_hz=2000, c_clean_contrast=delta,
                      i_clean_contrast=0, c_contrast_db=0, i_contrast_db=1)
        gap = anchor_fields(anchor, dry, mixture, False, "")
        self.assertEqual((gap["near"], gap["fixed_flip"], gap["original_flip"]), (0, 1, 1))
        for selected, expected in ((2100., 1), (1899.9, 0)):
            self.assertEqual(anchor_fields(anchor, dry, mixture, True, selected)["near"], expected)
        self.assertEqual(anchor_fields(None, dry, mixture, True, 2000.)["near"], "")
        self.assertEqual(reversal(0, -1), 0)
        self.assertEqual(reversal(1, 0), 0)
        with self.assertRaises(ArithmeticError):
            anchor_fields(anchor, mixture, dry, True, 2000.)

    def test_frozen_case_and_new_denominators(self):
        anchor = next(r for r in audit.read("formant_f3_cases_489.csv") if r["group"] == "reassigned")
        idx = int(anchor["frame"])
        for j, (condition, level, x) in enumerate(audit.prior.stimuli()):
            if j//3+1 != int(anchor["config"]):
                continue
            if level is None:
                dry = x
            elif level == 10:
                data = audit.previous.infer(dry, x)
                break
        row = audit.measure(data, condition.reference(data[0])[idx], idx, anchor["path"], anchor)
        self.assertEqual((row["case"], row["near"], row["reassigned"]), (1, 1, 1))
        self.assertEqual(row["flip"], row["fixed_flip"])
        self.assertAlmostEqual(row["f3_gap"], float(anchor["f3_gap"]))
        rows = [dict(row, config=98, frame=idx, path="4.5", draw=d) for d in DRAWS]
        for r in rows[10:]:
            r.update(viable=0, case=0, reassigned="", flip="", f3_gap="")
        detail, summary, _ = audit.summarize(rows)
        self.assertEqual((detail[0]["wrong"], detail[0]["case"]), (20, 10))
        errors = next(r for r in summary if r["group"] == "errors")
        self.assertEqual((errors["n"], errors["case_half"], errors["reassigned"]), (20, 1, 10))
        with self.assertRaises(ArithmeticError):
            audit.summarize(rows[:-1])

    def test_pairs_require_same_signal_and_availability(self):
        a = dict(path="4.5", seed=7, config=97, frame=8, draw=1, detected=1,
                 available=1, viable=1, **dict.fromkeys(audit.OUTCOMES, 0))
        b = dict(a, path="D", final_f3=1)
        final = next(r for r in audit.paired([a, b]) if r["outcome"] == "final_f3")
        self.assertEqual((final["gain"], final["loss"]), (1, 0))
        for field in ("seed", "frame", "draw", "viable", "available"):
            with self.assertRaises(ArithmeticError):
                audit.paired([a, dict(b, **{field: 0})])

    def test_protect_output_and_chain(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
