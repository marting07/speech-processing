import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import audit_f3_transitions as audit
from signal_lab.f3_transitions import Hits, compare, reconcile


class TransitionTests(unittest.TestCase):
    def test_all_binary_paths(self):
        paths = [Hits(a, l, p, s, 0, 0) for a, l, p, s in product(range(2), repeat=4)
                 if max(l, p) <= a]
        for b, v in product(paths, repeat=2):
            row = compare(b, v)
            reconcile(row)
            self.assertEqual(row["available"]+row["delta_local"]+row["delta_dp"]+row["delta_smooth"],
                             v.final_f3-b.final_f3)
            self.assertEqual(row["delta_smooth"], (v.final_f3-v.dp_f3)-(b.final_f3-b.dp_f3))
            self.assertEqual(row["gain_reversed"], int((b.dp_f3, v.dp_f3, b.final_f3, v.final_f3)
                                                        == (1, 0, 0, 1)))

    def test_reversal_is_one_gain_not_two(self):
        row = compare(Hits(1, 1, 1, 0, 1, 0), Hits(1, 0, 0, 1, 0, 0))
        self.assertEqual((row["gain_reversed"], row["final_f3_gain"], row["delta_smooth"]), (1, 1, 2))
        self.assertEqual(row["f2_down_f3_up"], 1)
        with self.assertRaises(ArithmeticError):
            reconcile(dict(row, gain_reversed=0))
        with self.assertRaises(ArithmeticError):
            reconcile(dict(row, delta_dp=1))

    def test_smooth_can_hit_without_available_pole(self):
        row = dict(available=0, local_f3=0, dp_f3=0, final_f3=1, final_f2=1,
                   final_f1=1, final_joint=1, detected=1)
        hit = Hits.read(row)
        pair = compare(Hits(0, 0, 0, 0, 0, 0), hit)
        self.assertEqual((pair["variant_without"], pair["gain_both_missed"]), (1, 1))
        for change in (dict(detected=0), dict(local_f3=1), dict(dp_f3=1),
                       dict(final_f2=2), dict(final_joint=0)):
            with self.assertRaises(ValueError):
                Hits.read(dict(row, **change))

    def test_dp_advantage_or_avoided_loss(self):
        winner = Hits(1, 1, 1, 1, 0, 0)
        for dp, key in ((1, "both_hit"), (0, "retained")):
            loser = Hits(1, 1, dp, 0, 1, 0)
            self.assertEqual(compare(winner, loser)["loss_"+key], 1)
            self.assertEqual(compare(loser, winner)["gain_"+key], 1)
            self.assertEqual(compare(winner, loser)["f2_up_f3_down"], 1)

    def test_corrupt_or_missing_pairs(self):
        r = next(audit.read("frames"))
        for rows in ([], [r], [r, r], [dict(r, split="contrast")]):
            with self.assertRaises(ValueError):
                list(audit.pairs(rows))
        with self.assertRaises(ArithmeticError):
            audit.check_reference([], audit.read("paired"))

    def test_frozen_manifest_and_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            audit.run(Path(folder))
