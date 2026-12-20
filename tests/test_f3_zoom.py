"""Checks for the 0–25% nested noise grids of 4.9.8."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np

from scripts import audit_f3_zoom as audit
from signal_lab.f3_zoom import check_original, inspect
from tests.test_f3_roots import pole


def sample(changes):
    groups = [changes.get(i, (pole(3000.),)) for i in range(9)]
    return inspect(groups, [True]*9, 3000.)


class TestF3Zoom(unittest.TestCase):
    def test_actual_amplitude_is_not_power(self):
        clean = np.array([2., 1.])
        noise = np.array([-1., 3.])
        panel = type("Panel", (), {"times": np.arange(2)})()
        with patch.object(audit.roots, "analyze", return_value=(panel, {})) as analyze:
            audit.levels(clean, noise, clean+noise, (panel, {}))
            self.assertEqual(analyze.call_count, 8)
            for k, call in enumerate(analyze.call_args_list, 1):
                np.testing.assert_array_equal(call.args[0], clean+(k/32)*noise)
            with self.assertRaises(ArithmeticError):
                audit.levels(clean, noise, clean, (panel, {}))

    def test_extra_step_resolves_tie(self):
        row, old = sample({3: (pole(3030.),), 4: (pole(2950.), pole(3050.)),
                           5: (pole(3040.),), 6: (pole(3020.),)})
        self.assertEqual(old.stop, "ambiguous")
        self.assertEqual(row["fine_original4"], "first_only")
        self.assertEqual(audit.agreement([row], 4, "fine", "original")["resolved"], 1)
        self.assertEqual(row["fine_original8"], "first_only")

    def test_later_break_does_not_censor_first_checkpoint(self):
        row, _ = sample({5: (pole(2950.), pole(3050.))})
        self.assertEqual(row["fine_original4"], "same")
        self.assertEqual(row["fine_original8"], "second_only")
        result = audit.agreement([row], 8, "fine", "original")
        self.assertEqual((result["introduced"], result["resolved"]), (1, 0))
        self.assertIsNone(row["hz8"])
        self.assertEqual(row["state8"], "accepted")

    def test_coarse_grid_misses_reentry(self):
        row, _ = sample({1: (pole(3100., 600.),), 2: (pole(3110., 650.),)})
        self.assertEqual(row["fine_first"], "same_step")
        self.assertEqual(row["fine_lost"], 2)
        self.assertEqual(row["fine_reentry"], 3)
        self.assertEqual(row["original_first"], "none")
        self.assertEqual(audit.agreement([row], 8, "fine", "original")["changed_same_end"], 1)

    def test_truncated_archive_checks(self):
        row, old = sample({})
        frozen = {"fine_stop": "ambiguous", "fine_break": "3"}
        for event in ("frequency", "width", "movement", "lost", "reentry", "replacement"):
            frozen["fine_"+event] = "5"
        for j in range(3):
            for field in ("state", "hz", "bw", "valid"):
                frozen[field+str(j)] = str(row[field+str(4*j)])
        check_original(row, old, frozen, 3000.)
        with self.assertRaises(ArithmeticError):
            check_original(row, old, dict(frozen, fine_frequency="2"), 3000.)
        with self.assertRaises(ArithmeticError):
            check_original(row, old, dict(frozen, hz2="3001."), 3000.)

    def test_net_zero_hides_both_directions(self):
        rows = [dict(state0="accepted", state1="wide"), dict(state0="absent", state1="accepted")]
        result = audit.coverage(rows, 1)
        self.assertEqual((result["losses"], result["gains"], result["net_loss"]), (1, 1, 0))
        self.assertEqual(result["always_available"], 0)

    def test_no_anchor_and_no_overwrite(self):
        row, _ = sample({0: ()})
        self.assertEqual(row["fine_original8"], "no_anchor")
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
