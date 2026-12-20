"""4.9.5: small exact trajectories and supply gates for the F3 audit."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_f3_paths as audit
from signal_lab.f3_paths import alternative, coherent, diagnose, episodes, supply
from signal_lab.formant_tracking import best_path
from signal_lab.formant_tradeoffs import trace
from signal_lab.multiorder import Pool
from signal_lab.vocal_tract import FS


def roots(hz, width=80.):
    pole = np.exp((-np.pi*width+2j*np.pi*hz)/FS)
    return {p: np.array([pole, pole.conjugate()]) for p in (6, 8, 10, 12)}


def frame(penalty):
    hz = np.array([400., 1300., 2400., 2700.])
    local = np.zeros((4, 3))
    local[3, 2] = penalty
    return Pool(hz, np.full(4, 100.), np.array([6, 6, 8, 10]),
                np.array([[0, 1, 2], [0, 1, 3]]), local, local.copy())


def row(i, offset, start=0, neighbors=2):
    return dict(frame=i, offset=offset, error=int(abs(offset) > 100), start=start,
                neighbors=neighbors, discrepancy=100., eligible=int(i % 2 == 0))


class TestF3Paths(unittest.TestCase):
    def test_constrained_cost_by_enumeration(self):
        penalties = [2., 1., -2., 3., 5.]
        pools = [frame(v) for v in penalties]
        path = trace(pools, best_path(pools))
        def cost(seq):
            return (sum(p*s for p, s in zip(penalties, seq, strict=True))
                    + 2*sum(a != b for a, b in zip(seq, seq[1:])))
        paths = list(product((0, 1), repeat=5))
        best = min(map(cost, paths))
        for i in range(5):
            forced = min(cost(seq) for seq in paths if seq[i])
            r = alternative(pools, path, i, np.array([False, True]))
            self.assertAlmostEqual(r["gap"], forced-best)
            self.assertAlmostEqual(r["gap"], sum(r[k] for k in
                                   ("point", "exterior", "edge_f1", "edge_f2", "edge_f3")))
        self.assertTrue(np.all(path.measured[:, 2] == 2400))

    def test_local_and_dp_loss(self):
        for penalty, cause in ((-1., "dp_loss"), (1., "local_miss"), (-4., "dp_loss")):
            pools = [frame(5), frame(penalty), frame(5)]
            path = trace(pools, best_path(pools))
            result = diagnose(pools, roots(2700), path, 1, 2700)
            self.assertEqual(result["cause"], cause)
            self.assertEqual(result["gap"], penalty+4.)
            self.assertEqual(result["edge_f3"], 4.)

    def test_supply_filter_and_unknown(self):
        pools = [frame(2.)]
        path = trace(pools, best_path(pools))
        def inspect(z, target=3200):
            return diagnose(pools, z, path, 0, target)
        self.assertEqual(inspect(roots(2400))["cause"], "absent")
        failed = roots(2400)
        failed[12][:] = np.nan
        self.assertEqual(inspect(failed)["cause"], "unresolved")
        self.assertEqual(inspect(roots(3200, 650))["gate"], "bandwidth")
        mixed = roots(3200, 650)
        mixed[6] = roots(3200, 5)[6]
        self.assertAlmostEqual(inspect(mixed)["min_bw"], 5.)
        self.assertAlmostEqual(inspect(mixed)["max_bw"], 650.)
        self.assertIsNone(inspect(roots(2400))["min_bw"])
        self.assertEqual(inspect(roots(3200))["gate"], "spectrum")
        self.assertEqual(inspect(roots(3800), 3750)["gate"], "frequency")
        self.assertEqual(inspect(roots(1300), 1300)["cause"], "blocked")
        self.assertEqual(inspect(roots(2400), 2500)["cause"], "hit")
        with self.assertRaises(ValueError):
            supply({}, pools[0], 3000.)

    def test_disjoint_episodes(self):
        data = [row(8, 110, neighbors=1), row(9, 351), row(10, 120), row(11, -110),
                row(12, -101, start=12), row(13, 100), row(14, -350), row(16, -350)]
        blocks = episodes(data)
        self.assertEqual([r["length"] for r in blocks], [3, 1, 1, 1, 1])
        self.assertEqual([r["large"] for r in blocks], [1, 0, 0, 0, 0])
        self.assertEqual((blocks[0]["centers"], blocks[0]["available"]), (2, 2))
        self.assertEqual(data[2]["run_start"], 8)
        with self.assertRaises(ValueError):
            episodes(data[::-1])

    def test_boundary_and_gaps(self):
        r = row(9, 101)
        self.assertTrue(coherent(r))
        self.assertFalse(coherent(dict(r, discrepancy=100.01)))
        self.assertFalse(coherent(dict(r, neighbors=0, discrepancy=None)))
        self.assertFalse(episodes([row(8, 101, neighbors=1)]))

    def test_integrity_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
            audit.run(Path(directory))
