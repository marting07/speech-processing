from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import audit_smoothing_context as audit
from signal_lab.formant_tracking import _smooth_run, smooth
from signal_lab.smoothing_context import (
    BLOCKS, DT, EPS, analyze, forward, guard, segment, shapley, variance,
)


class SmoothingContextTests(unittest.TestCase):
    def setUp(self):
        self.hz = np.tile([400., 1200., 2300.], (7, 1))
        self.hz[:, 1] += np.arange(7)*30
        self.bw = np.full_like(self.hz, 100.)

    def compare(self, hz, bw):
        a = segment(self.hz, self.bw, 3)
        b = segment(hz, bw, 3)
        final = np.stack([smooth(s.hz, s.bw, DT)[3] for s in (a, b)])
        filtered, shared, effects = analyze(a, b, 3, final)
        delta = final[1]-final[0]
        for names in (BLOCKS, ("forward", "backward")):
            np.testing.assert_allclose(sum(effects[k] for k in names)+effects["guard"],
                                       delta, atol=EPS, rtol=0)
        return filtered, shared, effects, delta

    def test_strict_cut_and_missing_frame(self):
        self.hz[0, 2] += 350
        self.hz[5] = np.nan
        s = segment(self.hz, self.bw, 3)
        self.assertEqual((s.start, s.stop, s.left, s.right), (0, 5, "edge", "gap"))
        self.hz[0, 2] += .01
        s = segment(self.hz, self.bw, 3)
        self.assertEqual((s.start, s.left), (1, "F3"))
        with self.assertRaises(ValueError):
            segment(self.hz, self.bw, 5)

    def test_independent_forward_pass_and_variance(self):
        self.bw[1] = [25., 100., 800.]
        np.testing.assert_allclose(variance(self.bw[1]), [100., 400., 14400.])
        for stop in range(1, 8):
            hz, bw = self.hz[:stop], self.bw[:stop]
            np.testing.assert_allclose(forward(hz, bw), _smooth_run(hz, bw, DT)[-1],
                                       atol=EPS, rtol=0)

    def test_shapley_interaction(self):
        grid = np.array([[6.*(m & 3 == 3), 2.*(m & 1), 0.] for m in range(64)])
        parts = shapley(grid)
        np.testing.assert_allclose(parts[:2], [[3., 2., 0.], [3., 0., 0.]])
        np.testing.assert_array_equal(parts[2:], 0)
        with self.assertRaises(ValueError):
            shapley(grid[:-1])
        grid[0, 0] = np.nan
        with self.assertRaises(ValueError):
            shapley(grid)

    def test_future_only(self):
        hz = self.hz.copy()
        hz[4, 2] += 100
        f, _, effects, delta = self.compare(hz, self.bw)
        np.testing.assert_array_equal(f[0], f[1])
        self.assertGreater(delta[2], 1.)
        np.testing.assert_allclose(effects["future_hz"], delta, atol=EPS)

    def test_past_width_only_and_clipping(self):
        bw = self.bw.copy()
        bw[1, 1] = 400.
        _, _, effects, delta = self.compare(self.hz, bw)
        self.assertGreater(abs(delta[1]), EPS)
        np.testing.assert_allclose(effects["past_r"], delta, atol=EPS)
        self.bw[1, 1], bw[1, 1] = 25., 45.
        np.testing.assert_array_equal(self.compare(self.hz, bw)[3], 0)

    def test_f3_cut_changes_f2_via_shared_boundary(self):
        hz = self.hz.copy()
        hz[0, 2] += 400.
        _, shared, effects, delta = self.compare(hz, self.bw)
        self.assertGreater(abs(delta[1]), EPS)
        np.testing.assert_array_equal(shared[0], shared[1])
        np.testing.assert_allclose(effects["left_extent"], delta, atol=EPS)

    def test_mixed_context_and_wrong_center(self):
        hz, bw = self.hz.copy(), self.bw.copy()
        hz[[0, 6], 2] += 500.
        hz[[1, 5], 1] += 40.
        bw[[2, 4], 1] += 100.
        self.compare(hz, bw)
        bw[3, 2] += 1.
        with self.assertRaises(ValueError):
            self.compare(hz, bw)

    def test_guard_and_event_threshold(self):
        center = self.hz[3]
        np.testing.assert_array_equal(guard(np.array([400., 500., 2300.]), center), center)
        self.assertEqual(audit.outcome(np.stack((center-100., center+100.01)), center), "loss")
        self.assertEqual(audit.largest({"a": -1., "b": 1.}), "tie")

    def test_frozen_chain_and_no_overwrite(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp))
