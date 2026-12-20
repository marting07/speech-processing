import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import benchmark_innovation_kalman as audit
from signal_lab.formant_tracking import smooth
from signal_lab.innovation_kalman import DT, POLICIES, track


class Innovations(unittest.TestCase):
    def setUp(self):
        t = np.arange(20.)[:, None]
        self.y = [400., 1450., 2550.]+np.sin(t*[.4, .85, .57])*[75., 185., 255.]
        self.bw = 110.+np.cos(t*[.5, .3, .2])*80.

    def test_parity_and_no_mutation(self):
        y, bw = self.y.copy(), self.bw.copy()
        result = track(y, bw)
        np.testing.assert_array_equal(result.final[0], smooth(y, bw, DT))
        np.testing.assert_array_equal(y, self.y)
        np.testing.assert_array_equal(bw, self.bw)
        self.assertTrue(all(not np.allclose(result.raw[0], x) for x in result.raw[1:]))

    def test_delayed_updates(self):
        x = track(self.y, self.bw)
        h = .75+.25*x.innovation_z[1, 1]**2
        base = np.clip((self.bw/5)**2, 100., 14400.)
        np.testing.assert_allclose(x.measurement_variance[1, 2], np.clip(h*base[2], 100., 14400.))
        np.testing.assert_array_equal(x.measurement_variance[2], base)
        self.assertTrue((x.process_scale[:2] == 1).all())
        self.assertTrue((x.process_scale[:, :3] == 1).all())
        for i in (2, 3):
            lag = x.innovation_z[i, 1]*x.innovation_z[i, 2]
            np.testing.assert_allclose(x.process_scale[i, 3], np.clip(1+lag, .25, 16.))
        self.assertTrue(np.isnan(x.innovation_z[:, 0]).all())

    def test_forward_has_no_future_access(self):
        a = track(self.y, self.bw)
        b = track(self.y[:8], self.bw[:8])
        for field in ("filtered", "process_scale", "measurement_variance", "innovation_z"):
            np.testing.assert_array_equal(getattr(a, field)[:, :8], getattr(b, field))
        np.testing.assert_array_equal(b.filtered[:, -1], b.raw[:, -1])
        self.assertFalse(np.allclose(a.raw[:, 7], b.raw[:, -1]))

    def test_independent_scalar_replay(self):
        # Separate 2x2 matrix oracle using the actual time-varying noise sequence.
        out = track(self.y, self.bw)
        f = np.array([[1., DT], [0., 1.]])
        g = np.array([DT**2/2, DT])
        for policy in range(len(POLICIES)):
            r = out.measurement_variance[policy, :, 2]
            states = [np.array([self.y[0, 2], 0.])]
            p = np.diag([r[0], 1e6])
            weights = []
            for i in range(1, len(r)):
                pred = f @ p @ f.T+4e9*out.process_scale[policy, i, 2]*np.outer(g, g)
                a, b, d = pred[0, 0], pred[0, 1], pred[1, 1]
                weights.append(p @ f.T @ (np.array([[d, -b], [-b, a]])/(a*d-b*b)))
                k = pred[:, 0]/(a+r[i])
                prior = f @ states[-1]
                states.append(prior+k*(self.y[i, 2]-prior[0]))
                h = np.eye(2)-np.outer(k, [1., 0.])
                p = h @ pred @ h.T+r[i]*np.outer(k, k)
            for i in reversed(range(len(weights))):
                states[i] += weights[i] @ (states[i+1]-f @ states[i])
            np.testing.assert_allclose(np.array(states)[:, 0], out.raw[policy, :, 2],
                                       atol=1e-8, rtol=0)

    def test_shared_cuts_and_gaps(self):
        # 2050 isolates a valid point; 2200 violates the F2/F3 separation.
        for value in (np.nan, 2050., 2200.):
            y = self.y.copy()
            y[8, 1] = value
            a, b = track(y, self.bw), track(y[9:], self.bw[9:])
            np.testing.assert_array_equal(a.final[:, 9:], b.final)
            self.assertTrue(np.isnan(a.innovation_z[:, 9]).all())
            self.assertTrue((a.process_scale[:, 9] == 1).all())
            if value != 2050.:
                self.assertTrue(np.isnan(a.final[:, 8]).all())
            else:
                self.assertTrue((a.final[:, 8] == y[8]).all())

    def test_bounds_independence_and_invalid_input(self):
        bw = self.bw.copy()
        bw[:, 0], bw[:, 1] = .1, 900.
        a = track(self.y, bw)
        self.assertTrue(((a.process_scale >= .25) & (a.process_scale <= 16)).all())
        r = a.measurement_variance
        self.assertTrue(((r >= 100.) & (r <= 14400.)).all())
        self.assertTrue((abs(a.innovation_z[:, 1:]) <= 3).all())
        np.testing.assert_array_equal(a.raw[:, :, 2], track(self.y, self.bw).raw[:, :, 2])
        with self.assertRaises(ValueError):
            track(self.y, bw[1:])
        with self.assertRaises(ValueError):
            track(self.y, bw, 0.)
        self.assertEqual(track(self.y[:0], bw[:0]).final.shape, (4, 0, 3))

    def test_no_jump_across_draws_and_gaps(self):
        rows = []
        for offset in (0., 500.):
            y = np.full((4, 6, 3), offset)
            y[:, 2] = np.nan
            y[:, 3:] += 400
            errors = np.zeros_like(y)
            errors[:, 2] = np.nan
            errors[1, 0, 2] = 100.01
            errors[1, 1, 2] = 100.
            rows.append((y, errors, np.zeros((4, 6), bool)))
        fixed, r, *_ = audit.metrics(rows, "all")
        self.assertEqual((r["n"], r["detected"], r["adjacent"], r["jumps"]), (12, 10, 6, 0))
        self.assertEqual((r["joint_loss"], r["f3_delta"]), (2, -2))
        self.assertEqual(audit.failures(fixed, fixed, True), ["f3", "joint"])
        self.assertFalse(audit.failures(fixed, fixed, False))

    def test_no_overwrite_and_hashes(self):
        audit.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            audit.run(Path(tmp), 1)
