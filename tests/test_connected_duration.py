"""Small independent path oracle for 8.5. No recordings or persisted models."""
from itertools import product
from math import log, pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from experiments import connected_duration_85 as duration
from scripts import benchmark_connected_duration as bench
from scripts.benchmark_connected_hmm import models_for, observations
from speech_processing.recognition.connected_hmm import Segment, decode


def enumerate_paths(models, x, silence):
    """Enumerate state paths from probabilities without the decoder's network."""
    def walk(word, state, t, score, segments):
        model = models[word]
        if "b" in model:
            p = model["b"][state, x[t]]
            if not p:
                return
            score += log(p)
        else:
            score -= .5*sum(log(2*pi*v)+(y-u)**2/v for y, u, v in
                            zip(x[t], model["mu"][state], model["var"][state], strict=True))
        final = state == len(model["pi"])-1
        if t+1 == len(x):
            if final:
                yield score+log(.4*.25), segments
            return
        extended = segments[:-1]+(Segment(word, segments[-1].start, t+2),)
        if not final:
            for j, p in enumerate(model["a"][state]):
                if p:
                    yield from walk(word, j, t+1, score+log(p), extended)
        else:
            yield from walk(word, state, t+1, score+log(.6), extended)
            targets = [w for w in models if word != silence or w != silence]
            for w in targets:
                yield from walk(w, 0, t+1, score+log(.3/len(targets)), segments+(Segment(w, t+1, t+2),))

    for w in models:
        yield from walk(w, 0, 0, -log(len(models)), (Segment(w, 0, 1),))


class DurationTests(unittest.TestCase):
    def test_exact_scores_and_traceback(self):
        variants = {"zero": (0., 0.), **duration.VARIANTS, "small": (.1, .25)}
        for kind, sil in product(("discrete", "continuous"), (None, "sil")):
            models = models_for(kind, sil is not None, False)
            profiles = {"tres": (.7, .25), "uno": (1.3, .45)}
            for n in range(1, 6):
                for values in product(range(2), repeat=n):
                    x = observations(kind, values)
                    results = duration.search(models, x, profiles, silence=sil, variants=variants)
                    paths = list(enumerate_paths(models, x, sil))
                    original = decode(models, x, silence=sil)
                    if original is None:
                        self.assertFalse(paths)
                        self.assertTrue(all(r is None for r in results.values()))
                        continue
                    self.assertAlmostEqual(original.log_score, results["zero"].log_score)
                    for name, (a, b) in variants.items():
                        scores = {}
                        for raw, segments in paths:
                            cost = 0.
                            for s in segments:
                                if s.label != sil:
                                    mu, sigma = profiles[s.label]
                                    cost += a+b*.5*((log(s.stop-s.start)-mu)/sigma)**2
                            scores[segments] = max(scores.get(segments, -np.inf), raw-cost)
                        result = results[name]
                        self.assertAlmostEqual(result.log_score, max(scores.values()))
                        self.assertAlmostEqual(result.log_score, scores[result.segments])

    def test_initial_and_repeated_words_but_not_silence_pay(self):
        models = models_for("discrete", True, True)
        x = [0, 1, 0, 1, 4, 2, 3]
        base = decode(models, x, silence="sil")
        profiles = {w: (log(2.), .15) for w in ("uno", "tres")}
        result = duration.search(models, x, profiles, silence="sil")
        self.assertEqual(len(base.words), 3)
        for name, r in result.items():
            self.assertEqual(r.segments, base.segments)
            self.assertAlmostEqual(base.log_score-r.log_score, 0. if name == "B" else 3*log(1000))

    def test_duration_can_change_segmentation_even_when_word_does_not_change(self):
        models = {"uno": dict(pi=[1.], a=[[1.]], b=[[1.]])}
        result = duration.search(models, [0]*6, {"uno": (log(3.), .15)}, silence=None)
        self.assertEqual(len(result["A"].segments), 1)
        self.assertEqual(result["B"].segments, (Segment("uno", 0, 3), Segment("uno", 3, 6)))

    def test_population_log_lengths_and_floor(self):
        profile = duration.fit_lengths({"uno": [1, 4], "dos": [3, 3]})
        self.assertEqual(profile["uno"], (log(2), log(2)))
        self.assertEqual(profile["dos"], (log(3), .15))
        for invalid in ([], [0], [True], [2.5]):
            with self.assertRaises(ValueError):
                duration.fit_lengths({"uno": invalid})

    def test_incomplete_or_invalid_costs(self):
        models = models_for("discrete", True, False)
        for lengths in ({}, {"uno": (1, 0), "tres": (2, .3)}, {"uno": (np.nan, 1), "tres": (2, .3)}):
            with self.assertRaises(ValueError):
                duration.search(models, [0], lengths, silence="sil")
        with self.assertRaises(ValueError):
            duration.search(models, [0], {"uno": (1, 1), "tres": (1, 1)}, silence="sil",
                            variants={"bad": (-1, 1)})


class PanelTests(unittest.TestCase):
    def test_shared_input_and_paired_exact_changes(self):
        acoustics = Mock()
        acoustics.models = {"discrete": models_for("discrete", True, True)}
        x = np.array([0, 1, 0, 1, 4])
        acoustics.observations.return_value = {"discrete": x}
        reference = [Segment("tres", 0, 2), Segment("tres", 2, 4)]
        profiles = {w: (log(2), .2) for w in ("uno", "tres")}
        rows = list(bench.measure(acoustics, profiles, [(x, reference)], 0, "example"))
        acoustics.observations.assert_called_once()
        self.assertEqual([r["variant"] for r in rows], list(bench.NAMES))
        for r in rows:
            self.assertEqual((r["exact"], r["gained"], r["lost"], r["word_reference"]), (1, 0, 0, 2))

    def test_gates_do_not_pool_omissions_across_pauses(self):
        rows = []
        for variant in ("control", "C"):
            for panel in ("same_speaker", "repeat_cross_speaker", "digital_zero"):
                for gap in ((80, 240) if panel == "digital_zero" else (0, 80, 240)):
                    rows.append(dict(variant=variant, kind="continuous", panel=panel, gap_ms=gap,
                                     speech=int(panel != "digital_zero"), exact=1, word_reference=300,
                                     word_insertions=8 if variant == "control" else 1, word_substitutions=0,
                                     word_deletions=0, no_path_speech=0, no_path_quiet=0, quiet_false=0))
        rows[-3]["word_deletions"] = 3
        self.assertFalse(bench.accept(rows, "continuous", "C"))
        rows[-3]["word_deletions"] = 4
        self.assertEqual(bench.accept(rows, "continuous", "C"), ["deletions"])
        rows[-1]["quiet_false"] = 1
        rows[8].update(word_insertions=9, exact=0)
        self.assertEqual(bench.accept(rows, "continuous", "C"),
                         ["deletions", "exact", "path_or_silence", "primary", "wer"])
        with self.assertRaises(ValueError):
            bench.accept(rows[:-1], "continuous", "C")

    def test_controls_training_coverage_and_exclusive_output(self):
        bench.verify()
        with self.assertRaises(ValueError):
            bench.train_profile([])
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp))
