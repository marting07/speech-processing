"""Small, independent 8.6.1 checks without private recordings."""
import csv
from itertools import product
from math import exp, log, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from experiments import connected_mixture_861 as mix
from scripts import benchmark_connected_background as prior
from scripts import benchmark_connected_mixture as bench
from scripts.benchmark_connected_hmm import models_for, observations
from speech_processing.recognition.connected_hmm import Segment


PROFILE = {"uno": (1.2, .45), "tres": (.7, .25)}


def fixture(kind):
    bank = models_for(kind, True, False)
    bg = bank["sil"].copy()
    if kind == "discrete":
        bg["b"] = np.array([[.03, .97]])
    else:
        bg.update(mu=np.array([[1.1]]), var=np.array([[.02]]))
    return bank, bg


def oracle(bank, bg, x):
    """Enumerate segments and every split between the two word states in linear space."""
    def density(model, j, value):
        if "b" in model:
            return float(model["b"][j, value])
        v = model["var"][j, 0]
        return exp(-.5*(value[0]-model["mu"][j, 0])**2/v)/sqrt(2*pi*v)

    paths = {"control": {}, "C": {}}

    def visit(t, segments, score, costs):
        if t == len(x):
            total = log(score*.4*.25)
            paths["control"][segments] = total
            paths["C"][segments] = total-costs
            return
        choices = [w for w in bank if not (w == "sil" and segments and segments[-1].label == "sil")]
        entry = score*(.4*.75 if t else 1.)/len(choices)
        for word in choices:
            model = bank[word]
            for stop in range(t+1, len(x)+1):
                d = stop-t
                sequence = segments+(Segment(word, t, stop),)
                if word == "sil":
                    mass = .6**(d-1)
                    for y in x[t:stop]:
                        mass *= (density(model, 0, y)+density(bg, 0, y))/2
                    visit(stop, sequence, entry*mass, costs)
                elif d >= 2:
                    best = 0.
                    for split in range(t+1, stop):
                        p = model["a"][0][0]**(split-t-1)*model["a"][0][1]*.6**(stop-split-1)
                        for i in range(t, stop):
                            p *= density(model, int(i >= split), x[i])
                        best = max(p, best)
                    mu, sigma = PROFILE[word]
                    penalty = log(1000.)+.5*((log(d)-mu)/sigma)**2
                    visit(stop, sequence, entry*best, costs+penalty)
    visit(0, (), 1., 0.)
    return paths


class MixtureTests(unittest.TestCase):
    def test_underflow_zero_and_invalid(self):
        x = np.array([-np.inf, -np.inf, -10000., -2.])
        y = np.array([-np.inf, 0., -10000., -4.])
        with np.errstate(invalid="raise"):
            values = mix.log_mixture(x, y)
        np.testing.assert_allclose(values, [-np.inf, -log(2), -10000., log((exp(-2)+exp(-4))/2)])
        np.testing.assert_array_equal(values, mix.log_mixture(y, x))
        for bad in ([1], [0, 0, 0, np.nan], [0, 0, 0, np.inf]):
            with self.assertRaises(ValueError):
                mix.log_mixture(x, bad)

    def test_exhaustive_paths_and_both_frozen_endpoints(self):
        for kind in ("discrete", "continuous"):
            bank, bg = fixture(kind)
            for n in range(1, 6):
                for bits in product(range(2), repeat=n):
                    x = observations(kind, bits)
                    expected = oracle(bank, bg, x)
                    for name, result in mix.paths(bank, bg, x, PROFILE).items():
                        self.assertAlmostEqual(max(expected[name].values()), result.log_score)
                        self.assertAlmostEqual(expected[name][result.segments], result.log_score)
                    for endpoint in (bank, dict(bank, sil=bg)):
                        original = prior.paths(endpoint, x, PROFILE)
                        result = mix.paths(endpoint, endpoint["sil"], x, PROFILE)
                        for name, path in original.items():
                            self.assertAlmostEqual(result[name].log_score, path.log_score)
                            self.assertEqual(result[name].segments, path.segments)

    def test_repeated_words_and_impossible_path(self):
        bank = models_for("discrete", True, True)
        for path in mix.paths(bank, bank["sil"], [0, 1, 0, 1, 4], PROFILE).values():
            self.assertEqual(path.segments, (Segment("tres", 0, 2), Segment("tres", 2, 4), Segment("sil", 4, 5)))
        self.assertEqual(mix.paths(bank, bank["sil"], [0], PROFILE), {"control": None, "C": None})

    def test_frozen_tie_breaks_for_identical_words(self):
        bank = models_for("discrete", True, True)
        bank["uno"] = bank["tres"]
        profile = dict.fromkeys(PROFILE, (.7, .25))
        x = np.array([0, 1, 0, 1])
        original = prior.paths(bank, x, profile)
        for name, path in mix.paths(bank, bank["sil"], x, profile).items():
            self.assertEqual(path.segments, original[name].segments)
            self.assertTrue(all(s.label == "tres" for s in path.segments))

    def test_gates_compare_mixed_to_digital_not_learned(self):
        with (bench.DOCS/prior.OUTPUT).open() as f:
            rows = [dict(r) for r in csv.DictReader(f) if r["kind"] == "continuous" and r["variant"] == "C"]
        for row in rows:
            for key, value in row.items():
                if value.isdigit():
                    row[key] = int(value)
        mixed = [dict(r, source="mixed") for r in rows if r["source"] == "digital"]
        alarm = next(r for r in mixed if r["panel"] == "recorded_background")
        alarm["quiet_false"] -= 1
        self.assertFalse(bench.failures(rows+mixed, "continuous", "C"))
        mixed[0]["onset_silence"] += 2
        self.assertEqual(bench.failures(rows+mixed, "continuous", "C"), ["onset_silence"])

    def test_incompatible_emissions_or_topology(self):
        bank, bg = fixture("discrete")
        for invalid in (dict(bg, b=[[.2, .3, .5]]), dict(bg, a=[[.5]]), fixture("continuous")[1]):
            with self.assertRaises(ValueError):
                mix.paths(bank, invalid, [0], PROFILE)

    def test_one_matrix_and_no_mutation(self):
        bank, bg = fixture("discrete")
        acoustic = Mock(models={"discrete": bank})
        x = np.array([0, 1, 0, 1])
        acoustic.observations.return_value = {"discrete": x}
        original = bank["sil"]["b"].copy()
        learned = {"discrete": dict(bank, sil=bg)}
        examples = [(np.ones(800), [Segment("uno", 0, 4)], {})]
        rows = list(bench.measure(acoustic, learned, PROFILE, examples, 0, "mock"))
        acoustic.observations.assert_called_once()
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["source"] for row in rows}, set(bench.SOURCES))
        np.testing.assert_array_equal(original, bank["sil"]["b"])
        np.testing.assert_array_equal(x, [0, 1, 0, 1])

    def test_controls_and_exclusive_output(self):
        bench.verify()
        with (bench.DOCS/prior.OUTPUT).open() as f:
            rows = list(csv.DictReader(f))
        with (bench.DOCS/prior.SELECTION).open() as f:
            stats = list(csv.DictReader(f))
        bench.parity(rows, stats)
        rows[3]["onset_silence"] = "999"
        with self.assertRaises(ValueError):
            bench.parity(rows, stats)
        with self.assertRaises(ValueError):
            bench.parity(rows, stats[:1])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp))
