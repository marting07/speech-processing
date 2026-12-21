import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import benchmark_connected_metrics as bench
from speech_processing.recognition.connected_hmm import Segment
from speech_processing.recognition.sequence_metrics import Counts, Edit, Evaluation, align


def tokens(*labels):
    return [Segment(w, i, i+1) for i, w in enumerate(labels)]


class AlignmentTests(unittest.TestCase):
    def test_indices_and_empty_inputs(self):
        self.assertEqual(align([], []), ())
        self.assertEqual(align("ab", ""), (Edit("D", 0, None), Edit("D", 1, None)))
        self.assertEqual(align("", "a"), (Edit("I", None, 0),))
        self.assertEqual(align("abc", "axc"), (Edit("C", 0, 0), Edit("S", 1, 1), Edit("C", 2, 2)))

    def test_ties_preserve_matches_then_prefer_diagonal(self):
        self.assertEqual(align("aa", "a"), (Edit("D", 0, None), Edit("C", 1, 0)))
        self.assertEqual(align("ab", "ba"), (Edit("I", None, 0), Edit("C", 0, 1), Edit("D", 1, None)))

    def test_exhaustive_parity(self):
        self.assertEqual(bench.check_alignments(), 961)

    def test_corpus_rates_not_mean_of_rates(self):
        ev = Evaluation()
        ev.add(tokens("uno"), tokens("dos"), frames=1)
        ev.add(tokens("a", "b", "c"), tokens("a", "b", "c"), frames=3)
        self.assertEqual(ev.words, Counts(3, 1, 0, 0))
        self.assertEqual(ev.words.rate, .25)
        self.assertEqual(ev.characters.rate, .5)
        self.assertEqual(ev.sequence_accuracy, .5)
        self.assertEqual(ev.exact_bounds, 3)
        self.assertEqual(ev.start_mae, 0)

    def test_no_clipping_or_cross_recording_edits(self):
        ev = Evaluation()
        ev.add(tokens("a"), tokens("a", "b", "c"), frames=3)
        self.assertEqual(ev.words.rate, 2)
        ev.add(tokens("b", "c"), None, frames=2)
        self.assertEqual(ev.words, Counts(1, 0, 2, 2))
        self.assertEqual(ev.no_path_speech, 1)
        self.assertEqual(ev.characters.rate, 4/3)

    def test_unicode_and_character_boundaries(self):
        ev = Evaluation()
        ev.add(tokens("si\u0301", "a"), tokens("sía"), frames=2)
        self.assertEqual(ev.characters.rate, 0.)
        self.assertEqual(ev.words.rate, 1.)
        ev.add(tokens("sí"), tokens("Si"), frames=1)
        self.assertEqual(ev.characters.substitutions, 2)
        self.assertIsNone(ev.start_mae)
        self.assertIsNone(ev.stop_mae)


class TimingTests(unittest.TestCase):
    def test_pauses_boundaries_and_coverage(self):
        ev = Evaluation()
        ref = [Segment("sil", 0, 2), Segment("uno", 2, 5), Segment("dos", 8, 10)]
        hyp = [Segment("uno", 1, 7), Segment("tres", 7, 11)]
        ev.add(ref, hyp, frames=12, silence="sil")
        self.assertEqual((ev.pause_frames, ev.pause_false_frames), (7, 5))
        self.assertEqual(ev.words.correct, 1)
        self.assertEqual((ev.start_mae, ev.stop_mae, ev.exact_bounds), (1, 2, 0))
        ev.add(ref, ref, frames=12, silence="sil")
        self.assertEqual((ev.start_mae, ev.stop_mae, ev.exact_bounds), (1/3, 2/3, 2))

    def test_all_frame_masks_against_direct_count(self):
        masks = list(product((0, 1), repeat=4))
        for ref, hyp in product(masks, repeat=2):
            ev = Evaluation()
            ev.add(tokens(*("a" if x else "sil" for x in ref)),
                   tokens(*("b" if x else "sil" for x in hyp)), frames=4, silence="sil")
            expected = sum(h and not r for r, h in zip(ref, hyp))
            self.assertEqual(ev.pause_false_frames+ev.quiet_false_frames, expected)

    def test_quiet_is_separate_from_absent_path_and_wer(self):
        ev = Evaluation()
        ev.add([], tokens("uno", "dos"), frames=5)
        ev.add([], [], frames=3)
        ev.add([], None, frames=2)
        self.assertEqual((ev.quiet, ev.quiet_false, ev.quiet_words, ev.no_path_quiet), (3, 1, 2, 1))
        self.assertEqual((ev.quiet_frames, ev.quiet_false_frames), (10, 2))
        self.assertIsNone(ev.words.rate)
        self.assertIsNone(ev.characters.rate)
        self.assertIsNone(ev.sequence_accuracy)
        ev.add(tokens("a"), tokens("a"), frames=1)
        self.assertEqual(ev.words.rate, 0.)
        self.assertEqual(ev.sequence_accuracy, 1.)

    def test_invalid_segments_rejected_before_accumulating(self):
        ev = Evaluation()
        for bad in ([Segment("a", -1, 1)], [Segment("a", 1, 1)], [Segment("a", 1, 3)],
                    [Segment("a", 0, 2), Segment("b", 1, 2)], tokens("a b"), tokens(""),
                    [Segment("a", .5, 1)], [Segment("b", False, 2)], [("a", 0, 1)]):
            with self.assertRaises(ValueError):
                ev.add(tokens("a"), bad, frames=2)
        with self.assertRaises(ValueError):
            ev.add([], [], frames=0)
        self.assertEqual(ev, Evaluation())


class BenchmarkTests(unittest.TestCase):
    def test_paired_replay_and_exclusive_output(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"result"
            bench.run(output)
            with self.assertRaises(FileExistsError):
                bench.run(output)
            path = output/bench.OUTPUT
            self.assertEqual(path.read_bytes(), (bench.prior.DOCS/bench.OUTPUT).read_bytes())
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            for r in rows:
                for prefix, rate in (("word", "wer"), ("char", "cer")):
                    c, s, d, i = [int(r[prefix+"_"+key]) for key in
                                  ("correct", "substitutions", "deletions", "insertions")]
                    self.assertEqual(c+s+d, int(r[prefix+"_reference"]))
                    self.assertAlmostEqual((s+d+i)/(c+s+d), float(r[rate]))
                if r["method"] == "known_cuts":
                    self.assertEqual((r["start_mae"], r["quiet_false"]), ("", ""))
                elif r["panel"] == "overlap":
                    self.assertEqual((r["speech"], r["word_reference"], r["quiet"]), ("672", "1824", "64"))
                    self.assertGreater(int(r["quiet_false"]), 0)
                    self.assertLessEqual(int(r["exact_bounds"]), int(r["word_correct"]))
