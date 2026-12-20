"""5.4.3: deterministic onset alternatives, no corpus or audio devices."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_voicing_onset as bench
from signal_lab import vocoder, voicing_onset as dsp
from signal_lab.controlled_speech import stimuli


def packet(hz):
    rows = np.zeros((len(hz), vocoder.FIELDS), dtype="<f8")
    rows[:, -2] = hz
    rows[:, -1] = .25
    return vocoder.HEADER.pack(vocoder.MAGIC, len(hz)*80)+rows.tobytes()


def public(name):
    with (bench.ROOT/"docs"/f"vocoder_{name}_543.csv").open() as f:
        return [{k: v if k in ("panel", "method", "onset") else float(v)
                 if k == "median_error_db" else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


class VoicingOnsetTests(unittest.TestCase):
    def test_asymmetric_window_alignment_and_tail(self):
        x = np.arange(161, dtype=float)
        with patch.object(dsp, "track_robust", wraps=dsp.track_robust) as tracker:
            flags = dsp.asymmetric(x, 3)
        data = tracker.call_args.args[0]
        self.assertEqual(len(flags), 3)
        np.testing.assert_array_equal(data[:200], np.zeros(200))
        np.testing.assert_array_equal(data[200:320], x[:120])
        np.testing.assert_array_equal(data[200+len(x):], np.zeros(119))

    def test_constant_periodic_and_wrong_period(self):
        wave = np.sin(np.arange(181)*2*np.pi/64)
        for fn, size in ((dsp.short_support, 160), (dsp.adaptive_support, 181)):
            self.assertEqual(fn(np.ones(size), 100), 0.)
            self.assertAlmostEqual(fn(wave[:size], 64), 1.)
            self.assertLess(fn(wave[:size], 32), -.9)
            self.assertAlmostEqual(fn(3*wave[:size]+2, 65), 1.)

    def test_adaptive_threshold(self):
        self.assertEqual(dsp.threshold(.3, 0.), .15)
        self.assertEqual(dsp.threshold(.3, .1), .15)
        self.assertAlmostEqual(dsp.threshold(.1, .2), .375)
        self.assertAlmostEqual(dsp.threshold(0., .1), .6)

    def test_simultaneous_vetoes_at_starts_only(self):
        hz = [125., 125., 130., 0., 150., 0., 115., 116.]
        data = packet(hz)
        with patch.object(vocoder, "encode", return_value=data):
            variants = dsp.encode_variants(np.zeros(80*len(hz)))
        self.assertEqual(variants["5.4"], data)
        for method in ("A", "B", "C"):
            p, _ = bench.checked(variants[method], data)
            np.testing.assert_array_equal(p.hz, [0., 125., 130., 0., 0., 0., 0., 116.])
        with self.assertRaises(ArithmeticError):
            bench.checked(packet([125., 0., *hz[2:]]), data)
        with self.assertRaises(ArithmeticError):
            bench.checked(packet([124., *hz[1:]]), data)

    def test_edges_and_immutable_packet(self):
        for n in (1, 80, 81, 239, 321, 803):
            for x in (np.zeros(n), np.sin(.12*np.arange(n))):
                x.flags.writeable = False
                packets = dsp.encode_variants(x)
                self.assertEqual(tuple(packets), dsp.METHODS)
                self.assertEqual(packets["5.4"], vocoder.encode(x))
                for data in packets.values():
                    p, y = bench.checked(data, packets["5.4"])
                    self.assertEqual(len(y), n)
                    if not np.any(x):
                        self.assertFalse(np.any(p.hz))
                        self.assertFalse(np.any(y))

    def test_missing_onset_censored_and_charged(self):
        ref = vocoder.unpack(packet([0.]*7+[100., 0., 100., 0., 0.]))
        trial = vocoder.unpack(packet([0.]*12))
        row = bench.onset_metrics(trial, ref, 100.)
        self.assertEqual((row["delay_blocks"], row["added_blocks"]), (4, 3))
        self.assertEqual((row["absent"], row["delayed"], row["removed_early"]), (1, 1, 1))
        self.assertEqual((row["lost_first"], row["lost_second"]), (0, 1))

    def test_no_truth_passed_to_variants(self):
        _, _, x = next(stimuli())
        with patch.object(bench, "encode_variants", wraps=dsp.encode_variants) as encoder:
            _, scores, attacks = bench.evaluate(x, 115)
            _, other, wrong = bench.evaluate(x, 205)
        for call in encoder.call_args_list:
            self.assertEqual(len(call.args), 1)
            self.assertIs(call.args[0], x)
            self.assertEqual(call.kwargs, {})
        for method in dsp.METHODS:
            self.assertEqual(scores[method]["vetoes"], other[method]["vetoes"])
            self.assertEqual(attacks[method]["early"], wrong[method]["early"])
            self.assertGreater(attacks[method]["encoded_hits"], wrong[method]["encoded_hits"])

    def test_export_guards(self):
        bench.verify()
        tables = {name: [{"test": 1}] for name in ("attacks", "scores", "decision")}
        with TemporaryDirectory() as tmp, patch.object(bench, "stimuli", return_value=()), \
                patch.object(bench, "conditions", return_value=()), \
                patch.object(bench, "tables", return_value=tables), patch("builtins.print"):
            out = Path(tmp)/"test"
            bench.run(out)
            for name in tables:
                self.assertEqual((out/f"vocoder_{name}_543.csv").read_text(), "test\n1\n")
            with self.assertRaises(FileExistsError):
                bench.run(out)

    def test_each_group_must_improve_without_delay(self):
        attacks = [dict(panel=label, method=m, onset=kind, removed_early=1,
                        lost_first=0, lost_second=0, delayed=0)
                   for label, m, kind in bench.product(bench.PANELS, dsp.METHODS, ("burst", "frication"))]
        scores = [dict(panel=label, method=m, hits=5, new_over=0, median_error_db=.1)
                  for label, m in bench.product((*bench.PANELS, "synthetic"), dsp.METHODS)]
        self.assertTrue(all(row["passed"] for row in bench.decisions(attacks, scores)))
        attacks[2]["removed_early"] = 0
        attacks[4]["delayed"] = 1
        scores[3]["new_over"] = 1
        self.assertFalse(any(row["passed"] for row in bench.decisions(attacks, scores)))

    def test_published_denominators(self):
        attacks, scores = public("attacks"), public("scores")
        self.assertEqual((len(attacks), len(scores)), (48, 20))
        bench.check_attacks(attacks)
        self.assertEqual(list(bench.decisions(attacks, scores)), public("decision"))
        for r in attacks:
            self.assertEqual(r["early"], sum(r[f"b{i}"] for i in range(1, 9)))
            self.assertEqual(r["attack_blocks"], 8*r["clips"])
            self.assertEqual(r["vowel_blocks"], 24*r["clips"])
            self.assertLessEqual(r["encoded_hits"], r["periodic"])
            if r["onset"] == "all":
                out = next(s for s in scores if (s["panel"], s["method"]) == (r["panel"], r["method"]))
                self.assertEqual(out["vetoes"], sum(r[k] for k in
                                 ("removed_early", "lost_first", "lost_second", "lost_later")))
        for r in scores:
            base = next(s for s in scores if s["panel"] == r["panel"] and s["method"] == "5.4")
            self.assertEqual(r["hits"], base["hits"]+r["gained"]-r["lost"])
            self.assertEqual(r["over"], base["over"]+r["new_over"]-r["fixed_over"])
            self.assertEqual(r["targets"], base["targets"])
        attacks[0]["b1"] += 1
        with self.assertRaises(ArithmeticError):
            bench.check_attacks(attacks)
