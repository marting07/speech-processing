"""8.7: exhaustive path checks and synthetic protocol guards, no corpus."""
import csv
from itertools import product
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from experiments import connected_grammar_87 as grammar
from scripts import benchmark_connected_background as base
from scripts import benchmark_connected_grammar as bench
from scripts.benchmark_connected_hmm import models_for, observations

if __package__:
    from .test_connected_duration import enumerate_paths
else:
    from test_connected_duration import enumerate_paths


PROFILE = {"uno": (1.3, .45), "tres": (.7, .25)}
LENGTHS = {"wide": range(7), "short": (0, 2, 3, 4), "pairs": (0, 2, 4)}


class GrammarTests(unittest.TestCase):
    def test_exact_product_and_traceback(self):
        for kind in ("discrete", "continuous"):
            models = models_for(kind, True, False)
            for n in range(1, 7):
                for values in product(range(2), repeat=n):
                    x = observations(kind, values)
                    actual = grammar.bounded(models, x, PROFILE)
                    paths = list(enumerate_paths(models, x, "sil"))
                    for name, lengths in LENGTHS.items():
                        for variant, result in actual[name].items():
                            expected = {}
                            for raw, segments in paths:
                                words = [s for s in segments if s.label != "sil"]
                                if len(words) not in lengths:
                                    continue
                                score = raw
                                if variant == "C":
                                    for s in words:
                                        mu, sigma = PROFILE[s.label]
                                        score -= log(1000.)+.5*((log(s.stop-s.start)-mu)/sigma)**2
                                expected[segments] = max(score, expected.get(segments, -float("inf")))
                            self.assertAlmostEqual(result.log_score, max(expected.values()))
                            self.assertAlmostEqual(result.log_score, expected[result.segments])

    def test_repetition_silence_and_final_masks(self):
        models = models_for("discrete", True, True)
        for n in range(8):
            x = [4]+[0, 1, 4]*n
            original = base.paths(models, x, PROFILE)
            actual = grammar.search(models, x, PROFILE)
            self.assertEqual(actual["free"], original)
            product_paths = grammar.bounded(models, x, PROFILE)
            for name, lengths in LENGTHS.items():
                for variant, result in actual[name].items():
                    if n in lengths:
                        self.assertEqual(bench.words(result), ("tres",)*n)
                        self.assertEqual(result, original[variant])
                        self.assertEqual(product_paths[name][variant].segments, result.segments)
                        self.assertAlmostEqual(product_paths[name][variant].log_score, result.log_score)
                    else:
                        self.assertIsNone(result)
                        self.assertIsNone(product_paths[name][variant])

    def test_complete_alternative_not_truncation(self):
        models = models_for("continuous", True, False)
        x = observations("continuous", [0, 1]*3)
        paths = grammar.search(models, x, PROFILE)
        self.assertEqual(bench.words(paths["free"]["control"]), ("tres",)*3)
        self.assertEqual(bench.words(paths["pairs"]["control"]), ("tres",)*2)
        for name, results in paths.items():
            for result in results.values():
                self.assertEqual(result.segments[0].start, 0)
                self.assertEqual(result.segments[-1].stop, len(x))
                self.assertTrue(grammar.FORMATS[name].accepts(result.segments))
        self.assertIsNone(grammar.search(models_for("discrete", True, True), [0], PROFILE)["free"]["C"])

    def test_invalid_inputs(self):
        models = models_for("discrete", True, False)
        for bank, x, profile in ((models, [], PROFILE), (models, [0], {}),
                                 (models_for("discrete", False, False), [0], PROFILE)):
            with self.assertRaises(ValueError):
                grammar.bounded(bank, x, profile)

    def test_too_short_for_two_words_is_not_always_silence(self):
        # Two-state toy words need four frames for a pair. Digital silence
        # cannot emit a word symbol, while a Gaussian has positive density.
        for kind in ("discrete", "continuous"):
            models = models_for(kind, True, True)
            x = observations(kind, [0, 1, 1])
            result = grammar.search(models, x, PROFILE)["short"]["C"]
            if kind == "discrete":
                self.assertIsNone(result)
            else:
                self.assertEqual(bench.words(result), ())
                self.assertEqual(result.segments[0].label, "sil")

    def test_uncovered_and_impossible_still_count(self):
        bank = models_for("discrete", True, True)
        x = [0, 1]*3
        reference = base.paths(bank, x, PROFILE)["C"].segments
        acoustics = Mock(models={"discrete": bank})
        acoustics.observations.return_value = {"discrete": x}
        rows = list(bench.measure(acoustics, PROFILE, [(None, reference, {})], 0, "same_speaker"))
        self.assertEqual(len(rows), 8)
        row = next(r for r in rows if r["grammar"] == "pairs" and r["variant"] == "C")
        self.assertEqual((row["covered"], row["length_correct"], row["regressed"]), (0, 0, 1))
        self.assertEqual((row["no_path_speech"], row["word_deletions"], row["speech"]), (1, 3, 1))

    def test_gates_and_complete_panels(self):
        panels = {"same_speaker": (0, 80, 240), "repeat_cross_speaker": (0, 80, 240),
                  "digital_zero": (80, 240), "recorded_background": (100,)}
        rows = [dict(kind="discrete", variant="C", panel=p, gap_ms=g, grammar=name,
                     word_insertions=2 if name == "free" else 0, word_reference=100,
                     word_substitutions=0, word_deletions=0, exact=1, covered=10, speech=10,
                     quiet_false=0, no_path_speech=0, no_path_quiet=0)
                for name in ("free", "short") for p in panels for g in panels[p]]
        with self.assertRaises(ValueError):
            bench.failures(rows[:-1], "discrete", "short")
        rows[9]["word_deletions"] = 1
        self.assertFalse(bench.failures(rows, "discrete", "short"))
        rows[9].update(word_deletions=3, covered=9, exact=0, no_path_speech=1)
        rows[-1]["quiet_false"] = rows[-2]["quiet_false"] = 1
        self.assertEqual(set(bench.failures(rows, "discrete", "short")),
                         {"coverage", "primary", "deletions", "wer", "exact", "no_path", "zero", "background"})

    def test_controls_and_no_overwrite(self):
        bench.verify()
        with (bench.DOCS/bench.prior.OUTPUT).open() as f:
            rows = [dict(r, grammar="free") for r in csv.DictReader(f) if r["source"] == "digital"]
        with (bench.DOCS/base.SELECTION).open() as f:
            stats = list(csv.DictReader(f))
        bench.parity(rows, stats)
        with self.assertRaises(ValueError):
            bench.parity(rows, stats[:-1])
        rows[-1]["quiet_false"] = "999"
        with self.assertRaises(ValueError):
            bench.parity(rows, stats)
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(folder))
