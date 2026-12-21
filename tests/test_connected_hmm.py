import csv
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import benchmark_connected_hmm as bench
from speech_processing.recognition.connected_hmm import Segment, decode
from speech_processing.recognition.hmm import _quantize_sequence
from speech_processing.recognition.persisted_hmm import query_persisted_hmm, train_persisted_hmm_models


def single():
    return {"pi": [1.], "a": [[1.]], "b": np.array([[1.]])}


class WordLoopTests(unittest.TestCase):
    def test_complete_path_includes_entry_and_final_exit(self):
        models = bench.models_for("discrete", False, True)
        result = decode(models, [0, 1])
        self.assertAlmostEqual(result.log_score, log(.5*.43*.4*.25))
        self.assertEqual(result.segments, (Segment("tres", 0, 2),))
        self.assertIsNone(decode(models, [0]))
        self.assertIsNone(decode(models, [1, 1]))
        self.assertIsNone(decode(models, [0, 1, 2]))

    def test_silence_only_and_optional_pauses(self):
        models = bench.models_for("discrete", True, True)
        quiet = decode(models, [4, 4], silence="sil")
        self.assertEqual(quiet.words, ())
        self.assertEqual(quiet.segments, (Segment("sil", 0, 2),))
        result = decode(models, [4, 0, 1, 0, 1, 4, 2, 3, 4], silence="sil")
        self.assertEqual(result.words, ("tres", "tres", "uno"))
        self.assertEqual(result.segments, (Segment("sil", 0, 1), Segment("tres", 1, 3),
                                           Segment("tres", 3, 5), Segment("sil", 5, 6),
                                           Segment("uno", 6, 8), Segment("sil", 8, 9)))
        self.assertIsNone(decode(models, [4, 4], silence="sil", exit_prob=1.))

    def test_one_state_parallel_arcs_need_restart_bit(self):
        models = {"uno": single()}
        held = decode(models, [0]*3)
        repeated = decode(models, [0]*3, exit_prob=1.)
        self.assertEqual(repeated.path, held.path)
        self.assertEqual(held.words, ("uno",))
        self.assertEqual(repeated.words, ("uno",)*3)
        self.assertEqual([s.start for s in repeated.segments], [0, 1, 2])
        self.assertAlmostEqual(repeated.log_score, log(.75**2*.25))

    def test_exact_ties_between_words_and_predecessors(self):
        models = {"uno": single(), "dos": single()}
        for vocabulary in (models, dict(reversed(list(models.items())))):
            result = decode(vocabulary, [0]*3, exit_prob=1.)
            self.assertEqual(result.words, ("dos",)*3)
        # Stay and re-enter have exactly equal mass: 1/4.
        tie = decode({"uno": single()}, [0, 0], exit_prob=.75, end_prob=2/3)
        self.assertEqual(tie.words, ("uno",))
        slight = decode({"uno": single()}, [0, 0], exit_prob=.75, end_prob=2/3-1e-12)
        self.assertEqual(slight.words, ("uno", "uno"))

    def test_long_low_probability_path(self):
        model = dict(single(), b=np.array([[1e-200, 1.]]))
        result = decode({"uno": model}, np.zeros(2000, dtype=int))
        expected = 2000*log(1e-200)+1999*log(.6)+log(.4*.25)
        self.assertAlmostEqual(result.log_score, expected, places=6)
        self.assertEqual(result.segments, (Segment("uno", 0, 2000),))

    def test_invalid_inputs_do_not_turn_into_paths(self):
        models = {"uno": single()}
        for obs in ([], [-1], [1], [0.], [True], [np.nan], [[0]]):
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                decode(models, obs)
        for options in (dict(silence="sil"), dict(silence="uno"), dict(exit_prob=True),
                        dict(exit_prob=0), dict(end_prob=1), dict(end_prob=np.nan)):
            with self.assertRaises(ValueError):
                decode(models, [0], **options)
        for model in (dict(pi=[0.]), dict(a=[[.8]]), dict(b=[[.5, -.5]]),
                      dict(a=[[0., 1.], [.3, .7]], pi=[1., 0.], b=[[1.], [1.]])):
            with self.assertRaises(ValueError):
                decode({"uno": single() | model}, [0])
        with self.assertRaises(ValueError):
            decode(models | {"dos": dict(single(), b=[[1., 0.]])}, [0])
        gaussians = bench.models_for("continuous", False, False)
        for x in ([0], [[1, 2]], [[np.inf]]):
            with self.assertRaises(ValueError):
                decode(gaussians, x)
        gaussians["uno"]["var"][0, 0] = 0
        with self.assertRaises(ValueError):
            decode(gaussians, [[0.]])

    def test_existing_trainers_and_isolated_query_unchanged(self):
        seqs = {w: np.array([[x], [x+.02], [x+1], [x+.99]]) for w, x in (("uno", 0), ("dos", 10))}
        entries = [dict(label=w, mfcc=s.tolist()) for w, s in seqs.items()]
        for kind in bench.KINDS:
            bundle = train_persisted_hmm_models(entries, "mfcc", model_type=kind,
                                                n_states=2, codebook_size=4, n_iters=4)
            before = query_persisted_hmm(bundle, seqs["uno"])
            for model in bundle["models"].values():
                for values in model.values():
                    values.flags.writeable = False
            x = np.vstack(list(seqs.values()))
            if kind == "discrete":
                x = _quantize_sequence(x, bundle["codebook"])
            result = decode(bundle["models"], x)
            self.assertEqual(result.segments, (Segment("uno", 0, 4), Segment("dos", 4, 8)))
            self.assertEqual(query_persisted_hmm(bundle, seqs["uno"]), before)


class ConnectedBenchmarkTests(unittest.TestCase):
    def test_replay_frozen_controls_and_aggregate_table(self):
        with TemporaryDirectory() as root:
            output = Path(root)/"audit"
            bench.run(output)
            path = output/"connected_hmm_81.csv"
            self.assertEqual(path.read_bytes(), (bench.DOCS/path.name).read_bytes())
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(int(r["passed"]) for r in rows if r["panel"] == "parity"), 504)
            self.assertEqual(sum(int(r["passed"]) for r in rows if r["panel"] == "recovery"), 338)
            with self.assertRaises(FileExistsError):
                bench.run(output)
