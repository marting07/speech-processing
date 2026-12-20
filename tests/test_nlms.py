"""6.4: independent checks of normalized updates and paired comparisons."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_nlms as bench
from signal_lab.nlms import NLMS


class NLMSTests(unittest.TestCase):
    def test_manual_update_uses_whole_delay_line_before_prediction_feedback(self):
        model = NLMS()
        result = model.process([1., 0., 1.], [2., 1., 0.])
        a = .012*2/(4+1e-6)
        b = -.012*a/(5+1e-6)
        c = .012*(1-2*b)/(5+1e-6)
        np.testing.assert_allclose(result.prediction, [0., a, 2*b], rtol=1e-14)
        np.testing.assert_allclose(result.samples, [1., -a, 1-2*b], rtol=1e-14)
        np.testing.assert_allclose(model.weights[:3], [a+b, 2*b+c, 2*c], rtol=1e-14)
        np.testing.assert_array_equal(model.weights[3:], 0.)

    def test_zero_and_very_small_reference(self):
        model = NLMS()
        d = np.sin(.021*np.arange(321))
        np.testing.assert_array_equal(model.process(d, np.zeros_like(d)).samples, d)
        np.testing.assert_array_equal(model.weights, 0.)
        out = model.process([1., 1.], [1e-12, 1e-12])
        self.assertTrue(np.isfinite(out.samples).all())
        self.assertAlmostEqual(out.prediction[1], .012*1e-24/(1e-6+1e-24), delta=1e-32)
        self.assertLess(np.max(abs(model.weights)), 1e-7)

    def test_causality_and_irregular_blocks(self):
        d = np.sin(.13*np.arange(1281))
        x = np.cos(.27*np.arange(1281))
        d.flags.writeable = x.flags.writeable = False
        model = NLMS()
        result = model.process(d, x)
        stream = NLMS()
        edges = [0, 1, 5, 33, 99, 741, len(x)]
        chunks = [stream.process(d[a:b], x[a:b]) for a, b in zip(edges, edges[1:])]
        np.testing.assert_array_equal(stream.weights, model.weights)
        np.testing.assert_array_equal(stream.history, model.history)
        for field in ("samples", "prediction"):
            joined = np.concatenate([getattr(r, field) for r in chunks])
            np.testing.assert_array_equal(joined, getattr(result, field))
        np.testing.assert_array_equal(NLMS().process(d[:501], x[:501]).samples, result.samples[:501])
        np.testing.assert_allclose(result.samples+result.prediction, d, atol=1e-15)

    def test_bad_block_is_atomic(self):
        stream = NLMS()
        stream.process([1.], [1.])
        state = stream.weights.copy(), stream.history.copy()
        for bad in ([], [1, 2], [1j], [np.inf], [np.nan], [[1.]], ["1"]):
            with self.assertRaises(ValueError):
                stream.process([1.], bad)
            with self.assertRaises(ValueError):
                stream.process(bad, [1.])
        with self.assertRaises(ArithmeticError):
            stream.process([1., 1.], [1., 1e250])
        np.testing.assert_array_equal(stream.weights, state[0])
        np.testing.assert_array_equal(stream.history, state[1])

    def test_winning_and_recovering_are_different(self):
        def row(delta):
            return dict(delta=delta, change=1., attenuation=2., distortion=3.)
        cases = [(row(a), row(b)) for a, b in [(-3, -2), (-1, 1), (1, -2), (0, 0)]]
        result = bench.paired(cases)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (2, 1, 1))
        for key in ("worse_to_improved", "worse_to_worse", "improved_to_worse", "tied_to_tied"):
            self.assertEqual(result[key], 1)

    def test_aggregates_match_or_fail_closed(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", ""):
            with self.assertRaises(ValueError):
                bench.verify()
        with (bench.ROOT/"docs/lms_63.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        bench.check_replay(rows)
        with self.assertRaises(ValueError):
            bench.check_replay(rows[:-1])
        for key in ("improved", "median_delta_db", "snr_goal", "reduction_0_40_ms_db"):
            with self.assertRaises(ArithmeticError):
                bench.check_replay([{**rows[0], key: "99"}, *rows[1:]])
        with TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                bench.run(Path(root))
