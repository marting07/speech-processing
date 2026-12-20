"""Independent controls for the 5.4.4 diagnostic decoder."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import audit_vocoder_paths as report
from signal_lab import vocoder as v, vocoder_paths as dsp
from signal_lab.controlled_speech import stimuli


def packet(hz, level=.25):
    rows = np.zeros((len(hz), v.FIELDS), dtype="<f8")
    rows[:, 0] = -.5
    rows[:, -2] = hz
    rows[:, -1] = level
    return v.HEADER.pack(v.MAGIC, len(hz)*80)+rows.tobytes()


def read(name):
    with (report.ROOT/"docs"/f"vocoder_{name}_544.csv").open() as stream:
        return list(csv.DictReader(stream))


class PathTests(unittest.TestCase):
    def test_filter_history_and_deemphasis_are_distinct(self):
        e = np.zeros(8)
        e[0] = 1.
        coeffs = [np.array([-.5])]
        base = dsp.filter_path(e, coeffs)
        self.assertAlmostEqual(base[1], .97+.5)
        zeros = np.zeros_like(e)
        lpc = dsp.filter_path(e, coeffs, [4], lpc_ref=zeros)
        de = dsp.filter_path(e, coeffs, [4], de_ref=zeros)
        both = dsp.filter_path(e, coeffs, [4], zeros, zeros)
        for raw in (lpc, de, both):
            np.testing.assert_array_equal(raw[:4], base[:4])
        self.assertAlmostEqual(lpc[4], .97*base[3])
        self.assertAlmostEqual(de[4], .5**4)
        np.testing.assert_array_equal(both[4:], zeros[4:])

    def test_restore_after_balance_not_at_veto(self):
        ref = v.unpack(packet([125, 130, 0, 145, 145, 0, 160]))
        trial = v.unpack(packet([0, 130, 0, 0, 145, 0, 0]))
        np.testing.assert_array_equal(dsp.restore_points(ref, trial), [120, 360])

    def test_balance_only_has_no_frequency_or_phase_effect(self):
        original = packet([0, 125, 125, 125, 125])
        trial = packet([0, 0, 125, 125, 125])
        paths = dsp.paths(original, trial)
        self.assertEqual(tuple(paths), dsp.METHODS)
        for key in dsp.FACTORS:
            ref = trial if key[-1] == "1" else original
            np.testing.assert_array_equal(paths[key].output, v.decode(ref).output)
        # Identical future excitation plus both reference states implies raw parity.
        np.testing.assert_array_equal(paths["restore_both"].raw[200:], paths["000"].raw[200:])
        np.testing.assert_array_equal(paths["gain54"].raw, paths["111"].raw)
        np.testing.assert_array_equal(paths["gain54"].gain, paths["000"].gain)

    def test_factorial_endpoints_and_packet_guard(self):
        original = packet([130, 150, 155, 150, 0, 160])
        trial = packet([0, 150, 155, 150, 0, 0])
        paths = dsp.paths(original, trial)
        for key, data in (("000", original), ("111", trial)):
            expected = v.decode(data)
            np.testing.assert_array_equal(paths[key].output, expected.output)
            np.testing.assert_array_equal(paths[key].raw, expected.raw)
        for key in ("001", "010", "100"):
            self.assertFalse(np.array_equal(paths["000"].raw, paths[key].raw))
        for other in (packet([0]), packet([0]*6, .2), packet([123]*6)):
            with self.assertRaises(ValueError):
                dsp.paths(original, other)

    def test_all_vetoed_and_no_veto(self):
        trial = packet([0, 0, 0])
        paths = dsp.paths(packet([0, 125, 0]), trial)
        np.testing.assert_array_equal(paths["111"].output, v.decode(trial).output)
        for n in (1, 81, 323):
            silence = v.encode(np.zeros(n))
            for path in dsp.paths(silence, silence).values():
                np.testing.assert_array_equal(path.output, np.zeros(n))

    def test_partition_and_timing(self):
        base = np.array([1, 0, 1, 0], dtype=bool)
        c = np.array([0, 1, 1, 0], dtype=bool)
        path = np.array([1, 1, 0, 1], dtype=bool)
        self.assertEqual(report.compare_hits(base, c, path),
                         dict(hits=3, recovered=1, kept_gains=1, regressions=1, extra=1))
        counts = report.timing(np.array([.02, .051, .06, .07]), np.array([0.]),
                               base, c, [125, 220, 125, 220], [np.nan, 125, 125, 220])
        self.assertEqual(counts["loss", "0_20", "missing"], 1)
        self.assertEqual(counts["gain", "over_50", "frequency"], 1)

    def test_reference_does_not_enter_decoder(self):
        c, _, x = next(stimuli())
        with patch.object(report, "paths", wraps=dsp.paths) as paths:
            ref = report.evaluate(x, c.pitch)
            other = report.evaluate(x, 205)
        self.assertEqual(paths.call_args_list[0], paths.call_args_list[1])
        self.assertEqual(len(paths.call_args.args), 2)
        self.assertNotEqual(ref[2]["000"]["hits"], other[2]["000"]["hits"])

    def test_frozen_controls_and_export(self):
        report.verify()
        tables = {name: [{"k": 1}] for name in ("paths", "timing", "peaks")}
        with TemporaryDirectory() as tmp, patch.object(report, "stimuli", return_value=()), \
                patch.object(report, "conditions", return_value=()), \
                patch.object(report, "tables", return_value=tables), patch("builtins.print"):
            out = Path(tmp)/"new"
            report.run(out)
            for name in tables:
                self.assertEqual((out/f"vocoder_{name}_544.csv").read_text(), "k\n1\n")
            with self.assertRaises(FileExistsError):
                report.run(out)

    def test_published_controls(self):
        rows, timing, peaks = read("paths"), read("timing"), read("peaks")
        self.assertEqual((len(rows), len(timing), len(peaks)), (60, 30, 24))
        with (report.ROOT/"docs/vocoder_scores_543.csv").open() as f:
            frozen = {(r["panel"], r["method"]): r for r in csv.DictReader(f)}
        for label in (*report.prior.PANELS, "dev", "synthetic"):
            group = {r["path"]: r for r in rows if r["panel"] == label}
            self.assertEqual(set(group), set(dsp.METHODS))
            for method, key in report.ENDS.items():
                for field in ("targets", "hits", "over", "clips"):
                    self.assertEqual(group[key][field], frozen[label, method][field])
            for direction, field in (("loss", "lost"), ("gain", "gained")):
                counts = sum(int(r["missing"])+int(r["frequency"]) for r in timing
                             if r["panel"] == label and r["direction"] == direction)
                self.assertEqual(counts, int(frozen[label, "C"][field]))
            for r in group.values():
                common = int(group["000"]["hits"])-int(r["c_lost"])
                self.assertEqual(int(r["hits"]), common+int(r["recovered"])+int(r["kept_gains"])
                                 -int(r["regressions"])+int(r["extra"]))
                for key, suffix in (("000", "base"), ("111", "c")):
                    self.assertEqual(int(r["over"]), int(group[key]["over"])+int(r["new_vs_"+suffix])
                                     -int(r["cleared_vs_"+suffix]))
        for r in peaks:
            self.assertEqual(int(r["clips"]), 1)
            self.assertAlmostEqual(float(r["at_c_peak"]), float(r["raw_at_c"])*float(r["gain_at_c"]))
            self.assertGreaterEqual(float(r["peak"]), float(r["at_c_peak"]))
