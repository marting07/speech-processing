"""Controls for the 4.9.2 frozen F3 width-only intervention."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import audit_f3_width as audit
from signal_lab.f3_regressions import reconstruct
from signal_lab.f3_width import DT, exchange, replay, score, transplant
from signal_lab.formant_tracking import smooth


def track(third, widths):
    hz = np.array([[400., 1500., z] if z else [np.nan]*3 for z in third])
    bw = np.array([[80., 120., b] if z else [np.nan]*3 for z, b in zip(third, widths, strict=True)])
    pools = [SimpleNamespace(hz=h, bw=w) if z else None for h, w, z in zip(hz, bw, third, strict=True)]
    picks = np.tile(np.arange(3), (len(third), 1))
    trace = SimpleNamespace(measured=hz, path=picks, final=smooth(hz, bw, DT))
    return trace, reconstruct(trace, pools)


class TestF3Width(unittest.TestCase):
    def test_window_and_modes_preserve_input(self):
        widths = np.full((6, 3), 90.)
        donor = np.array([170., 200., 240.])
        for mode, expected in (("center", [90, 200, 90]), ("neighbors", [170, 90, 240]),
                               ("shared", [170, 200, 240])):
            changed = transplant(widths, donor, 2, 3, 5, mode)
            np.testing.assert_array_equal(changed[:, 2], [90, 90, *expected, 90])
            np.testing.assert_array_equal(changed[:, :2], 90.)
        np.testing.assert_array_equal(widths, 90.)
        with self.assertRaises(ValueError):
            transplant(widths, donor, 2, 1, 5, "shared")

    def test_donor_cuts_and_gap(self):
        trace, own = track([2400, 2450, 2500, 2550, 2600], [100]*5)
        _, donor = track([2000, 2351, 2400, None, 2600], [300]*5)
        trials = exchange(trace, own, donor, 2)
        r = trials[0]
        self.assertEqual((r["start"], r["stop"], r["shared_start"], r["shared_stop"]), (0, 5, 1, 3))
        self.assertEqual((r["changed_r"], r["changed_initial"]), (2, 0))
        with self.assertRaises(ValueError):
            exchange(trace, own, donor, 3)

    def test_future_cannot_change_forward(self):
        trace, own = track([2400, 2470, 2750], [100]*3)
        _, donor = track([2400, 2470, 2750], [100, 100, 500])
        audit.protect(trace, own)
        r = exchange(trace, own, donor, 1)[0]
        self.assertEqual(r["own_forward"], r["trial_forward"])
        self.assertNotEqual(r["own_backward"], r["trial_backward"])
        self.assertEqual(r["lower_changed"], 0)
        self.assertFalse(own.bw.flags.writeable)

    def test_initial_covariance_and_singleton(self):
        trace, own = track([2400, 2550, None, 2700], [80]*4)
        _, donor = track([2400, 2550, None, 2700], [500]*4)
        r = exchange(trace, own, donor, 0)[1]
        self.assertEqual(r["changed_initial"], 1)
        self.assertEqual(r["own_forward"], r["trial_forward"])
        self.assertNotEqual(r["own_final"], r["trial_final"])
        for r in exchange(trace, own, donor, 3):
            self.assertEqual(r["own_final"], r["trial_final"])

    def test_variance_clipping_and_identity(self):
        trace, own = track([2300, 2450], [15, 25])
        _, donor = track([2300, 2450], [30, 50])
        for other in (own, donor):
            for r in exchange(trace, own, other, 1):
                self.assertEqual(r["changed_r"], 0)
                self.assertEqual(r["own_final"], r["trial_final"])
        with self.assertRaises(ValueError):
            replay(trace.measured, np.zeros_like(own.bw), 1)

    def test_paired_threshold_and_flow(self):
        item = dict(dp=2800., own_guard=0, trial_guard=0, own_forward=2800.,
                    own_backward=2900., own_final=2900., trial_forward=2900.,
                    trial_backward=2899., trial_final=2899.)
        row = score(item, 3000.)
        self.assertEqual(audit.stage_metrics([row], "final")["net"], -1)
        self.assertEqual(audit.flow([row], "own")["back_gain"], 1)
        self.assertEqual(audit.flow([row], "trial")["back_loss"], 1)
        with self.assertRaises(ValueError):
            score(item, 2900.)

    def test_chain_and_protection(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
        with self.assertRaises(ArithmeticError):
            audit.validate([])
