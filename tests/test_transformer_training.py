"""T.5: scalar Adam oracle, rejected steps and synthetic training gates."""
from math import fsum, log, sqrt
import unittest

import numpy as np

from experiments.transformer_adam import Adam
from scripts.benchmark_transformer_t5 import run


class AdamTests(unittest.TestCase):
    def test_explicit_weighted_history(self):
        params = {"x": np.array([1.]), "y": np.array([0.])}
        opt = Adam(params)
        expected = 1.
        history = []
        for t, g in enumerate((0., 1e-10, -1., 2., -.3, 0.), 1):
            history.append(g)
            opt.step({"x": np.array([g]), "y": np.zeros(1)})
            m = .1*fsum(v*.9**i for i, v in enumerate(reversed(history)))
            v = .001*fsum(v**2*.999**i for i, v in enumerate(reversed(history)))
            expected -= .003*(m/(1-.9**t))/(sqrt(v/(1-.999**t))+1e-8)
            self.assertEqual(t, opt.steps)
            for actual, target in ((opt.m["x"][0], m), (opt.v["x"][0], v),
                                   (params["x"][0], expected), (params["y"][0], 0.)):
                self.assertAlmostEqual(actual, target, delta=1e-12)

    def test_zero_betas_and_distinct_states(self):
        params = {"x": np.zeros(2)}
        opt = Adam(params, rate=.1, beta1=0., beta2=0., epsilon=1.)
        g = np.array([-1., 3.])
        opt.step({"x": g})
        np.testing.assert_allclose(params["x"], [.05, -.075], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(g, [-1., 3.])
        self.assertEqual(Adam(params).steps, 0)

    def test_no_partial_step_and_recovery(self):
        params = {"x": np.ones(2), "y": np.ones(1)}
        opt = Adam(params)
        good = {"x": np.ones(2), "y": np.ones(1)}
        opt.step(good)
        before = [{k: v.copy() for k, v in d.items()} for d in (params, opt.m, opt.v)]
        for bad in (np.zeros(2), np.array([np.nan]), np.array([np.inf]),
                    np.array([1]), np.array([1e300])):
            with self.assertRaises((ValueError, FloatingPointError)):
                opt.step(dict(good, y=bad))
            self.assertEqual(opt.steps, 1)
            for actual, expected in zip((params, opt.m, opt.v), before, strict=True):
                for name in expected:
                    np.testing.assert_array_equal(actual[name], expected[name])
        for invalid in ({"x": good["x"]}, dict(good, extra=np.zeros(2))):
            with self.assertRaises(ValueError):
                opt.step(invalid)
        opt.step(good)
        self.assertEqual(opt.steps, 2)
        np.testing.assert_allclose(params["x"], 1-.006/(1+1e-8), atol=1e-12, rtol=0)

    def test_invalid_configuration(self):
        for kwargs in (dict(rate=0), dict(rate=True), dict(beta1=1), dict(beta2=-1),
                       dict(epsilon=0), dict(rate=np.inf), dict(beta2=np.nan)):
            with self.assertRaises(ValueError):
                Adam({"x": np.ones(1)}, **kwargs)
        for params in ({}, {"x": np.zeros(0)}, {"x": np.array([np.inf])}):
            with self.assertRaises(ValueError):
                Adam(params)


class TrainingTests(unittest.TestCase):
    def test_exhaustive_small_model_and_six_trials(self):
        result = run()
        rows = result["coordinates"]
        self.assertEqual(len(rows), 30)
        self.assertEqual(rows["frames"]["coordinates"], 24)
        self.assertEqual(sum(row["coordinates"] for row in rows.values()), 317)
        self.assertLessEqual(max(row["max_error"] for row in rows.values()), 1e-7)
        self.assertEqual([(r["features"], r["seed"]) for r in result["trials"]],
                         [(f, s) for f in ("log_mel", "mfcc") for s in (17, 29, 47)])
        for trial in result["trials"]:
            curve = trial["curve"]
            self.assertEqual([p["step"] for p in curve], [0, 1, 10, 50, 100, 200])
            self.assertEqual(curve[-1]["correct"], 10)
            self.assertLessEqual(curve[-1]["loss"], .05)
            self.assertGreaterEqual(trial["conflict_loss"], log(2)-1e-12)
