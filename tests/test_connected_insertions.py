"""Synthetic paths and grid checks for 8.4, no private files required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import connected_insertions_84 as audit
from scripts import benchmark_connected_insertions as bench
from speech_processing.recognition.connected_hmm import Decoding, Segment


def path(*words):
    states, segments = [], []
    for word in words:
        start = len(states)
        states.extend((word, i) for i in ([0, 0] if word == "sil" else [0, 1, 2, 3, 4, 4]))
        segments.append(Segment(word, start, len(states)))
    return Decoding(0., tuple(states), tuple(segments), "sil")


class InsertionTests(unittest.TestCase):
    def test_actual_crop_and_full_fallback(self):
        samples = np.arange(4000)
        with patch.object(audit.profile, "detect_segments", return_value=[(250, 2200)]):
            self.assertEqual(audit.core(samples, samples[:2840]), (250, 2200))
            self.assertIsNone(audit.core(samples, samples))
            with self.assertRaises(ValueError):
                audit.core(samples, samples[1:2841])
        with patch.object(audit.profile, "detect_segments", return_value=[(1100, 3800)]):
            self.assertEqual(audit.core(samples, samples[460:]), (640, 3340))

    def test_non_aligned_centers_and_pause(self):
        parts = [("uno", np.zeros(441)), ("dos", np.zeros(479))]
        refs = [Segment("uno", 0, 5), Segment("dos", 13, 17)]
        regions = audit.regions(parts, [(200, 360), None], 80, refs, 17)
        self.assertEqual(list(regions), ["leading", "interior", "interior", "trailing", "trailing"]
                         +["pause"]*8+["full"]*4)
        with self.assertRaises(ValueError):
            audit.regions(parts, [None, None], 0, refs, 17)

    def test_first_token_can_be_insertion_and_same_label_restart_correct(self):
        report = audit.Audit()
        report.add([Segment("uno", 0, 12)], path("uno", "uno"), ["interior"]*12)
        summary, (correct, _, extra) = report.rows({})
        self.assertEqual((summary["multiple"], summary["insertions"]), (1, 1))
        self.assertEqual((extra["initial"], extra["center_interior"]), (1, 1))
        self.assertEqual((correct["after_word"], correct["repeat"], correct["e5"]), (1, 1, 2))

    def test_silence_does_not_consume_edit_and_center_is_left(self):
        report = audit.Audit()
        result = path("uno", "sil", "dos")
        labels = ["interior"]*6+["pause"]*4+["leading"]+["interior"]*3
        report.add([Segment("uno", 0, 6)], result, labels)
        summary, (_, _, extra) = report.rows({})
        self.assertEqual(summary["pause"], 4)
        self.assertEqual((extra["after_silence"], extra["start_pause"], extra["center_leading"]), (1, 1, 1))
        self.assertEqual((extra["frames_pause"], extra["frames"]), (2, 6))

    def test_missing_hypothesis_and_invalid_path(self):
        report = audit.Audit()
        report.add([Segment("uno", 0, 6)], None, ["full"]*6)
        row, _ = report.rows({})
        self.assertEqual((row["no_path"], row["zero"], row["deletions"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            audit.Audit().add([Segment("uno", 0, 5)], path("uno"), ["full"]*5)

    def test_paired_control_reuses_observations_without_forcing_one_word(self):
        full, reset = audit.Audit(), audit.Audit()
        x = np.arange(20)
        refs = [Segment("uno", 0, 12), Segment("dos", 14, 20)]
        with patch.object(audit, "decode", side_effect=[
                path("uno", "uno", "sil", "dos"), path("uno", "uno"), path("dos")]) as decoder:
            audit.compare(full, reset, {}, x, refs, ["full"]*12+["pause"]*2+["full"]*6)
        for call, expected in zip(decoder.call_args_list, (x, x[:12], x[14:]), strict=True):
            np.testing.assert_array_equal(call.args[1], expected)
            self.assertEqual(call.kwargs, {"silence": "sil"})
        self.assertEqual((reset.scores.speech, reset.scores.words.insertions, reset.counts["multiple"]), (2, 1, 1))
        self.assertEqual(full.scores.words.insertions, 1)

    def test_parity_fails_on_timing_change(self):
        bench.verify()
        with (bench.DOCS/bench.prior.OUTPUT).open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["method"] == "viterbi"]
        for row in rows:
            del row["train_full"], row["validation_full"]
        bench.parity(rows, 25, 13)
        rows[0]["start_mae"] = "0"
        with self.assertRaises(ValueError):
            bench.parity(rows, 25, 13)
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp))
