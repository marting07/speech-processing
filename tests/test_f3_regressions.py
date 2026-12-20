"""4.9.1: path identities and endpoint replay on controlled trajectories."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import audit_f3_regressions as audit
from signal_lab.f3_regressions import compare, describe, reconstruct
from signal_lab.formant_tracking import smooth
from signal_lab.smoothing_context import DT


def row(code):
    a, l, p, f = map(int, code)
    return dict(detected=1, available=a, local=l, dp=p, final=f, forward=p,
                backward=f, fallback=0, past=1, future=1)


class TestRegressions(unittest.TestCase):
    def test_recovery_lost_without_either_candidate(self):
        pair = compare(row("0001"), row("0000"))
        self.assertEqual((pair["event"], pair["dp_pair"], pair["group"]), ("loss", "00", "00"))
        self.assertEqual([pair[k] for k in audit.PARTS], [0, 0, 0, -1])

    def test_dp_advantage_reversed_in_smoothing(self):
        pair = compare(row("1101"), row("1010"))
        self.assertEqual(pair["dp_pair"], "01")
        self.assertEqual([pair[k] for k in audit.PARTS], [0, -1, 2, -2])
        self.assertEqual(audit.totals([pair])["net"], -1)
        self.assertEqual(audit.transitions([pair], "base")["dp_to_final_gain"], 1)
        self.assertEqual(audit.transitions([pair], "new")["dp_to_final_loss"], 1)

    def test_available_but_unselected_and_gap(self):
        pair = compare(dict(row("0000"), detected=0), row("1000"))
        self.assertEqual((pair["supply"], pair["selection"], pair["event"]), (1, -1, "miss"))
        self.assertEqual(audit.transitions([pair], "base")["gaps"], 1)
        for impossible in ("0010", "0100"):
            with self.assertRaises(ArithmeticError):
                compare(row(impossible), row("1111"))
        with self.assertRaises(ArithmeticError):
            compare(row("1111"), dict(row("0001"), detected=0))

    def test_gross_counts_not_just_net(self):
        rows = [compare(row(a), row(b)) for a, b in
                (("1111", "1000"), ("1000", "1111"), ("1101", "1001"))]
        stats = audit.totals(rows)
        self.assertEqual((stats["gain_final"], stats["loss_final"], stats["net"]), (1, 1, 0))
        self.assertEqual(stats["loss_local"], 2)
        self.assertEqual(stats["gain_dp"], 1)

    def test_shared_resets_and_inclusive_boundary(self):
        hz = np.array([[400., 1400., 2500.], [400., 1750., 2600.],
                       [400., 2101., 2700.], [np.nan]*3, [400., 1600., 2600.]])
        bw = np.full_like(hz, 100.)
        bw[3] = np.nan
        picks = np.tile(np.arange(3), (5, 1))
        picks[3] = -1
        pools = [SimpleNamespace(hz=h, bw=b, triples=np.array([[0, 1, 2]])) if j != 3 else None
                 for j, (h, b) in enumerate(zip(hz, bw, strict=True))]
        trace = SimpleNamespace(local=picks, path=picks, measured=hz, final=smooth(hz, bw, DT))
        history = reconstruct(trace, pools)
        r = describe(trace, pools, history, 2, 2800.)
        self.assertEqual((r["past"], r["future"], r["left"], r["right"]), (0, 0, "F2", "gap"))
        self.assertEqual((r["correct"], r["local"], r["final"]), (1, 1, 1))
        self.assertEqual(describe(trace, pools, history, 1, 2600.)["past"], 1)
        gap = describe(trace, pools, history, 3, 2600.)
        self.assertEqual((gap["detected"], gap["nearest_error"], gap["final"]), (0, "", 0))
        trace.final[0, 2] += .1
        with self.assertRaises(ArithmeticError):
            reconstruct(trace, pools)

    def test_protection_and_completeness(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
        with self.assertRaises(ArithmeticError):
            audit.replay([])
