"""4.9.3: disjoint temporal uncertainty and paired correctness controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_context as audit
from signal_lab.f3_context import PARTS, isolate, regions
from tests.test_f3_width import track


class TestF3Context(unittest.TestCase):
    def test_partition_including_singletons(self):
        for lo in range(2, 7):
            for hi in range(lo+1, 8):
                for i in range(lo, hi):
                    parts = regions(2, lo, i, hi, 7)
                    spans = {k: list(range(v.start, v.stop)) for k, v in parts.items()}
                    self.assertEqual(sum(spans.values(), []), list(range(lo, hi)))
                    self.assertEqual(spans["initial"], [2] if lo == 2 else [])
                    self.assertEqual(spans["current"], [] if i == 2 else [i])
                    self.assertTrue(all(2 < t < i for t in spans["past"]))
                    self.assertTrue(all(t > i for t in spans["future"]))
        with self.assertRaises(ValueError):
            regions(1, 2, 1, 3, 4)

    def test_four_effects_and_future_causality(self):
        hz = [2200, 2380, 2420, 2590, 2820]
        trace, own = track(hz, [100]*5)
        _, donor = track(hz, [400]*5)
        saved = own.bw.copy()
        pieces, joint = isolate(trace, own, donor, 2)
        self.assertEqual([pieces[k]["changed_r"] for k in PARTS], [1, 1, 1, 2])
        future = pieces["future"]
        self.assertEqual(future["trial_forward"], own.filtered[2])
        self.assertNotEqual(future["trial_backward"], own.raw[2, 2])
        self.assertEqual(pieces["current"]["trial_final"], joint["center"]["trial_final"])
        np.testing.assert_array_equal(saved, own.bw)

    def test_overlap_start_is_not_p0(self):
        trace, own = track([2400, 2450, 2490, 2600], [120]*4)
        _, donor = track([1850, 2300, 2390, None], [400]*4)
        pieces, _ = isolate(trace, own, donor, 2)
        self.assertEqual([pieces[k]["changed_r"] for k in PARTS], [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            isolate(trace, own, donor, 3)

    def test_restart_is_not_an_update(self):
        hz = [1800, 2400, 2550]
        trace, own = track(hz, [120]*3)
        _, donor = track(hz, [400]*3)
        pieces, joint = isolate(trace, own, donor, 1)
        self.assertEqual([pieces[k]["changed_r"] for k in PARTS], [1, 0, 0, 1])
        self.assertEqual(pieces["initial"]["trial_forward"], hz[1])
        self.assertEqual(pieces["initial"]["trial_final"], joint["center"]["trial_final"])
        self.assertNotEqual(pieces["initial"]["trial_final"], trace.final[1, 2])

    def test_clipped_identity(self):
        trace, own = track([2200, 2450], [10, 15])
        _, donor = track([2400, 2460], [40, 50])
        pieces, _ = isolate(trace, own, donor, 1)
        for trial in pieces.values():
            self.assertEqual(trial["changed_r"], 0)
            self.assertEqual(trial["trial_final"], trace.final[1, 2])

    def test_safety_cohort_independent_of_final(self):
        pair = dict(base_detected=1, new_detected=1, new_dp=1, group="01", new_final=0)
        self.assertEqual(audit.cohort(pair), "dp_hit")
        pair.update(new_dp=0, new_final=1)
        self.assertEqual(audit.cohort(pair), "other_miss")
        pair.update(group="00")
        self.assertEqual(audit.cohort(pair), "00")
        pair.update(base_detected=0)
        self.assertEqual(audit.cohort(pair), "excluded")

    def test_threshold_and_inactive_controls(self):
        def case(before, after, changed):
            return dict(target_hz=3000., own_final=before, past_final=after,
                        past_changes=changed, own_guard=0, past_guard=0)
        items = [case(2899, 2900, 1), case(3100, 3101, 2), case(3000, 3000, 0)]
        result = audit.measure(items, "past", "final")
        self.assertEqual([result[k] for k in ("n", "active", "gain", "loss", "net")], [3, 2, 1, 1, 0])
        with self.assertRaises(ArithmeticError):
            audit.measure([case(2899, 2900, 0)], "past", "final")

    def test_frozen_files_and_output_protection(self):
        audit.verify()
        with TemporaryDirectory() as dst, self.assertRaises(FileExistsError):
            audit.run(Path(dst))
