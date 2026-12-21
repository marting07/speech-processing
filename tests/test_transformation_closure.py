import csv
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_transformation_closure as bench, listen_transformation as blind
from signal_lab import transformation_closure as wave
from signal_lab.controlled_speech import stimuli


class WaveformTests(unittest.TestCase):
    def test_single_frame_against_direct_transform(self):
        x = np.sin(2*np.pi*600*np.arange(240)/8000)+.3
        before = x.copy()
        sample = np.arange(240)
        weights = .54-.46*np.cos(2*np.pi*sample/239)
        z = np.exp(-2j*np.pi*wave.GRID[:, None]*sample/8000) @ ((x-x.mean())*weights)
        expected = []
        for hz in wave.GRID:
            w = np.maximum(200-abs(wave.GRID-hz), 0.)
            expected.append(sum(w*abs(z)**2)/w.sum())
        expected = 10*np.log10(np.maximum(expected/max(expected), 1e-8))
        np.testing.assert_allclose(wave.envelope(x), expected, atol=1e-8)
        np.testing.assert_allclose(wave.envelope(.25*x), expected, atol=1e-8)
        np.testing.assert_array_equal(x, before)

    def test_warp_direction_and_level(self):
        x = wave.GRID
        baseline = -(x-1500)**2/1e5
        for f in (.9, 1.1):
            result = wave.shape(baseline, f)
            self.assertLess(abs(x[wave.BAND][result.argmax()]-1500*f), 9)
            np.testing.assert_allclose(result, wave.shape(baseline+10, f), atol=1e-10)
            self.assertAlmostEqual(result.mean(), 0.)
        self.assertEqual(wave.distance(wave.shape(baseline), wave.shape(baseline, 1.)), 0.)

    def test_jump_and_invalid_input(self):
        self.assertAlmostEqual(wave.normalized_jump([1, -1, 1]), 2.)
        self.assertAlmostEqual(wave.normalized_jump([.1, -.1, .1]), 2.)
        for x in (np.ones(239), np.zeros(240), np.full(240, np.nan), np.zeros((240, 1))):
            with self.assertRaises(ValueError):
                wave.envelope(x)
        with self.assertRaises(ValueError):
            wave.normalized_jump(np.zeros(240))
        with self.assertRaises(ValueError):
            wave.shape(wave.GRID, .8)


class ClosureTests(unittest.TestCase):
    def test_paired_evaluation_and_invalid_order(self):
        group = tuple(islice(stimuli(), 3))
        with self.assertRaises(ValueError):
            bench.evaluate(group[::-1])
        _, rows = bench.evaluate(group)
        self.assertEqual(len(rows), 12)
        for (ref, out, *metrics) in rows.values():
            self.assertEqual(ref["windows"], out["windows"])
            self.assertTrue(np.isfinite(metrics).all())

    def test_strict_majority_and_paired_gain(self):
        counts = dict.fromkeys(bench.COUNTS, 0)
        counts.update(peak=.7, jump=2., hits=9, windows=10)
        cases = [(counts, counts, a, b, 5.) for a, b in [(4., 3.), (6., 1.), (3., 3.), (1., 4.)]]
        row = bench.summarize(dict(panel="clean", vowel="all"), cases)
        self.assertEqual((row["wins"], row["ties"], row["losses"]), (2, 1, 1))
        self.assertEqual(float(row["gain_db"]), .5)
        self.assertEqual((row["shape_goal"], row["pitch_goal"]), (0, 1))

    def test_guards_and_published_results(self):
        bench.verify()
        with TemporaryDirectory() as d, self.assertRaises(FileExistsError):
            bench.run(Path(d))
        with (bench.DOCS/"transformation_closure_72.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 72)
        bench.check_replay(rows)
        totals = [r for r in rows if r["vowel"] == "all"]
        self.assertEqual([r["pitch_goal"] for r in totals], ["1"]*12)
        self.assertEqual([r["shape_goal"] for r in totals if r["panel"] == "clean"], ["1"]*4)
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ("wins", "ties", "losses")), int(r["signals"]))
            self.assertEqual((r["base_over"], r["over"]), ("0", "0"))
        for total in totals:
            group = [r for r in rows if r["vowel"] != "all" and
                     all(r[k] == total[k] for k in ("panel", "pitch", "duration", "formants"))]
            self.assertEqual(len(group), 5)
            for k in (*bench.COUNTS, "signals", "wins", "losses", "ties", "nearer_target"):
                self.assertEqual(int(total[k]), sum(int(r[k]) for r in group))
        with self.assertRaises(ValueError):
            bench.check_replay(rows[:-1])
        rows[0]["base_hits"] = "-1"
        with self.assertRaises(ArithmeticError):
            bench.check_replay(rows)


class ListeningTests(unittest.TestCase):
    def test_pairs_and_no_sound(self):
        with patch.object(blind.blind.audio, "play_audio") as play:
            items = blind.trials()
            play.assert_not_called()
        self.assertEqual(len(items), 40)
        pairs = {(v, m): x for v, m, x in items}
        self.assertEqual(len(pairs), 40)
        for (v, label), y in pairs.items():
            self.assertLessEqual(max(abs(y)), .950001)
            if label.startswith("7.1:"):
                self.assertEqual(len(y), len(pairs[v, label.replace("7.1:", "PSOLA:")]))

    def test_check_cancel_and_private_results(self):
        with TemporaryDirectory() as d, patch.object(blind.blind, "ROOT", Path(d)), \
                patch.object(blind, "trials", return_value=[]), patch("builtins.print"), \
                patch.object(blind.blind, "collect") as collect:
            blind.run()
            collect.assert_not_called()
            with self.assertRaises(ValueError):
                blind.run("../outside")
            collect.return_value = []
            blind.run("session")
            self.assertFalse(list(Path(d).iterdir()))
            collect.return_value = [(1, "a", "method", 3, 4, 5)]
            blind.run("session")
            self.assertTrue((Path(d)/"session/scores.csv").is_file())
            with self.assertRaises(FileExistsError):
                blind.run("session")
