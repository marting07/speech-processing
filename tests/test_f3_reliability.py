"""Controls for the frozen 4.9.4 reliability audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import audit_f3_reliability as audit
from signal_lab.f3_reliability import discrimination, indicators, upper_quartile
from tests.test_f3_width import track


def frame(value):
    return SimpleNamespace(hz=np.array([400., 1500., value, value+75, value+80, value+150]),
                           order=np.array([6, 6, 8, 10, 10, 12]))


class TestF3Reliability(unittest.TestCase):
    def test_nonduplicated_votes_and_cuts(self):
        hz = [2000, 2450, 2500, 2650, None, 2700]
        trace, own = track(hz, [120]*6)
        r = indicators(trace, own, frame(2450), 1)
        self.assertEqual((r["stratum"], r["innovation"], r["discrepancy"]), ("restart", None, 50))
        self.assertEqual(r["lack_support"], 2.5)
        r = indicators(trace, own, frame(2500), 2)
        self.assertEqual((r["stratum"], r["neighbors"], r["discrepancy"]), ("update", 2, 50))
        self.assertGreater(r["innovation"], 0.)
        r = indicators(trace, own, frame(2650), 3)
        self.assertEqual((r["neighbors"], r["discrepancy"]), (1, 150))
        r = indicators(trace, own, frame(2700), 5)
        self.assertEqual((r["stratum"], r["innovation"], r["discrepancy"]), ("singleton", None, None))
        with self.assertRaises(ValueError):
            indicators(trace, own, None, 4)

    def test_future_affects_only_offline_discrepancy(self):
        def observe(next_hz):
            t, h = track([2300, 2450, next_hz], [150]*3)
            return indicators(t, h, frame(2450), 1)
        a, b = observe(2600), observe(2450)
        self.assertEqual(a["innovation"], b["innovation"])
        self.assertEqual(a["discrepancy"], 0.)
        self.assertEqual(b["discrepancy"], 75.)
        self.assertEqual(a["lack_support"], b["lack_support"])

    def test_score_direction_and_ties(self):
        self.assertEqual(discrimination([2, 1], [1, 0]), (1., 1.))
        self.assertEqual(discrimination([2, 1], [0, 1]), (0., .5))
        self.assertEqual(discrimination([1, 1], [0, 1]), (.5, .5))
        a, p = discrimination([3, 2, 2, 1], [1, 0, 1, 0])
        self.assertEqual(a, .875)
        self.assertAlmostEqual(p, .5+1/3)
        self.assertEqual(discrimination([1, 2], [1, 1]), (None, None))
        with self.assertRaises(ValueError):
            discrimination([1, 2], [0])
        with self.assertRaises(ValueError):
            discrimination([float("nan")], [0])

    def test_quartile_and_flags(self):
        self.assertEqual(upper_quartile([4, 2, 3, 1]), 3)
        self.assertEqual(upper_quartile([4, 2, 3, 1, 5]), 4)
        with self.assertRaises(ValueError):
            upper_quartile([])
        items = [dict(score=s, error=y, common=d is not None, center_delta=d)
                 for s, y, d in [(1, 0, 1), (2, 0, -1), (2, 1, None), (3, 1, 1)]]
        result = audit.metrics(items, "score", 2)
        self.assertEqual((result["alerts"], result["tp"], result["fp"]), (3, 2, 1))
        self.assertEqual((result["gains"], result["flagged_gains"], result["flagged_losses"]),
                         (2, 1, 1))

    def test_calibration_uses_only_exploration(self):
        samples = [dict(selector="D", bank="LPC-C", stratum="singleton", error=i % 2,
                        common=False, lack_support=s, split="explore" if i < 4 else "contrast",
                        config=i) for i, s in enumerate([1, 1.5, 2, 3, .1, .2])]
        for value in (.3, 3.):
            samples[-1]["lack_support"] = value
            summary = audit.summarize(samples)["summary"]
            self.assertEqual([r["cutoff"] for r in summary], [2., 2.])

    def test_split_and_duplicates(self):
        tasks = [(k, SimpleNamespace(vowel="i", entry_db=0, length_ratio=length), None, None)
                 for k, length in zip(range(97, 145, 2), [.9, 1., 1.1]*8, strict=True)]
        audit.check_panel(tasks)
        self.assertEqual(audit.split(tasks[1][1]), "contrast")
        tasks[-1] = tasks[2]
        with self.assertRaises(ValueError):
            audit.check_panel(tasks)

    def test_freeze_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as root, self.assertRaises(FileExistsError):
            audit.run(Path(root))
