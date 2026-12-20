import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import audit_f3_kalman as audit
from scripts import summarize_f3_kalman as summary
from signal_lab import f3_kalman as lab
from signal_lab.controlled_speech import Condition, synthesize
from signal_lab.formant_tracking import smooth
from signal_lab.smoothing_context import DT


class KalmanTests(unittest.TestCase):
    def setUp(self):
        self.hz = np.array([[400., 1700., f] for f in (2400., 2500., 2700., 2650.)])
        self.bw = np.full_like(self.hz, 120.)

    def test_identity_and_nonmutation(self):
        hz, bw = self.hz.copy(), self.bw.copy()
        original, swapped = lab.common_replay(hz, bw, bw[:, 2])
        np.testing.assert_array_equal(original, smooth(hz, bw, DT)[:, 2])
        np.testing.assert_array_equal(original, swapped)
        _, changed = lab.common_replay(hz, bw, np.array([30., 30., 500., 30.]))
        self.assertFalse(np.array_equal(original, changed))
        np.testing.assert_array_equal(hz, self.hz)
        np.testing.assert_array_equal(bw, self.bw)

    def test_jump_in_non_f3_channel_and_gap(self):
        hz = self.hz.copy()
        hz[1, 1] += 350
        lab.common_replay(hz, self.bw, self.bw[:, 2])
        for value in (2050.01, np.nan):
            hz[1, 1] = value
            with self.assertRaises(ValueError):
                lab.common_replay(hz, self.bw, self.bw[:, 2])
        with self.assertRaises(ValueError):
            lab.common_replay(self.hz, self.bw, np.zeros(4))

    def test_single_frame_and_joint_guard(self):
        original, swapped = lab.common_replay(self.hz[:1], self.bw[:1], np.array([580.]))
        self.assertEqual(original[0], self.hz[0, 2])
        np.testing.assert_array_equal(original, swapped)
        hz = self.hz.copy()
        hz[:, 2] = [3400., 3750., 3750., 3750.]
        original, _ = lab.common_replay(hz, self.bw, self.bw[:, 2])
        np.testing.assert_array_equal(original, smooth(hz, self.bw, DT)[:, 2])

    def test_symmetric_effects(self):
        for bf, ef, bb, be, ee, eb in product((0, 1), repeat=6):
            b = dict(detected=1, final=bf, common_error=101-bb, swapped_error=101-be)
            e = dict(detected=1, final=ef, common_error=101-ee, swapped_error=101-eb)
            row, reverse = lab.partition(b, e), lab.partition(e, b)
            for k in ("context", "widths", "receiver"):
                self.assertEqual(row[k], -reverse[k])
            self.assertEqual(row["context"]+row["widths"]+row["receiver"], ef-bf)
            if bb == be and ee == eb:
                self.assertEqual(row["widths"], 0)

    def test_missing_pair_not_imputed(self):
        b = dict(detected=0, final=0, common_error="", swapped_error="")
        e = dict(b, detected=1, final=1)
        self.assertEqual(lab.partition(b, e)["unpaired"], 1)
        with self.assertRaises(ValueError):
            lab.partition(b, dict(e, common_error=0))

    def test_full_signal_and_silence(self):
        c = Condition("i", "burst", 1., 115, 1., 0)
        for wave in (synthesize(c, 33), np.zeros(2560)):
            times, models = lab.infer(wave)
            _, controls = audit.benchmark.infer(wave)
            for selector in audit.benchmark.SELECTORS:
                diagnostics = lab.paired(models, selector)
                for name, model in models.items():
                    np.testing.assert_array_equal(model.paths[selector].final,
                                                  controls[name].paths[selector].final)
                    for i in lab.CENTERS:
                        x = diagnostics[name]
                        row = lab.observation(model, selector, x, i, c.reference(times)[i, 2])
                        score = summary.metrics(row)
                        if row["detected"]:
                            self.assertEqual(score["past"], i-x.history.start[i])
                            self.assertEqual(score["future"], x.history.stop[i]-i-1)
                            self.assertEqual(row["gain"] == "", row["past"] == 0)
                            shift = sum(score[k+"_shift"] for k in ("direct", "back", "guard"))
                            self.assertAlmostEqual(shift, row["final_error"]-row["dp_error"])
                        else:
                            self.assertEqual(row["forward_error"], "")
                            self.assertNotIn("gain", score)

    def test_archives_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp), 1)
        with self.assertRaises(ValueError):
            summary.summarize([])
