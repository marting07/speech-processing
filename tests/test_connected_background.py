"""Generated signals, tiny models and frozen aggregate rows only."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import connected_background_86 as bg
from experiments import connected_digits_83 as digits
from scripts import benchmark_connected_background as bench
from scripts.benchmark_connected_hmm import models_for
from speech_processing.recognition.connected_hmm import Segment


class BackgroundTests(unittest.TestCase):
    def test_reject_zero_loud_and_periodic(self):
        self.assertEqual(bg.classify(np.zeros(800), 1.), "zero")
        self.assertEqual(bg.classify(np.ones(800), 1.), "loud")
        tone = .01*np.sin(2*np.pi*np.arange(800)/40)
        self.assertEqual(bg.classify(tone, 1.), "periodic")
        self.assertEqual(bg.classify(np.random.default_rng(1).normal(0, .01, 800), 1.), "accepted")

    def test_exact_guard_and_fallback_exclusion(self):
        samples = np.random.default_rng(86).normal(0, .001, 6000)
        samples[800:5200] = .5
        with patch.object(bg.profile, "detect_segments", return_value=[(1760, 4240)]) as detect:
            blocks, counts = bg.collect([samples, samples], [("uno", samples[1120:4880]), ("dos", samples)])
            detect.assert_called_once()
            self.assertEqual((counts["accepted"], counts["contributors"], counts["fallback"]), (2, 1, 1))
            np.testing.assert_array_equal(blocks[0], samples[:800])
            np.testing.assert_array_equal(blocks[1], samples[-800:])
            with self.assertRaises(ValueError):
                bg.collect([samples], [("uno", samples[1121:4880])])

    def test_insufficient_context_never_wraps_around(self):
        samples = np.ones(3200)
        with patch.object(bg.profile, "detect_segments", return_value=[(800, 2400)]):
            blocks, counts = bg.collect([samples], [("uno", samples[160:3040])])
        self.assertFalse(blocks)
        self.assertEqual(counts["short"], 2)

    def test_moments_and_smoothing_preserve_zero_symbol_and_word_models(self):
        models = {k: models_for(k, True, False) for k in ("continuous", "discrete")}
        models["continuous"]["sil"]["mu"] = np.zeros((1, 2))
        original = digits.Acoustics(np.zeros(2), np.ones(2), np.ones((64, 2)), models)
        frames = np.array([[1., 1.], [3., 1.]]*4)
        with patch.object(original, "observations", return_value={
                "continuous": frames, "discrete": np.array([0, 1]*4)}):
            learned = bg.fit_background(original, [np.ones(800)])
        for k in learned:
            self.assertIs(learned[k]["uno"], original.models[k]["uno"])
            self.assertIsNot(learned[k]["sil"], original.models[k]["sil"])
            self.assertIs(learned[k]["sil"]["a"], original.models[k]["sil"]["a"])
        np.testing.assert_array_equal(learned["continuous"]["sil"]["mu"], [[2., 1.]])
        np.testing.assert_allclose(learned["continuous"]["sil"]["var"], [[1., .01]])
        p = learned["discrete"]["sil"]["b"][0]
        self.assertEqual(len(p), 65)
        self.assertAlmostEqual(sum(p), 1.)
        self.assertAlmostEqual(p[0]/p[-1], 9.)
        self.assertEqual(original.symbols(np.zeros((1, 2)))[0], 64)
        with self.assertRaises(ValueError):
            bg.fit_background(original, [])

    def test_scoring_only_edges_on_connected_grid(self):
        parts = [(word, np.ones(1601)) for word in ("seis", "siete", "tres", "seis")]
        samples, refs = digits.join(parts, 80)
        frames = 1+(len(samples)-240)//80
        masks = bg.scoring_masks(parts, [(320, 1280)]*3+[None], 80, refs, frames)
        self.assertEqual([int(m.sum()) for m in masks.values()], [36, 10, 10])
        self.assertFalse(np.any(masks["offset"] & masks["onset"]))
        result = bg.occupation(masks, [Segment("sil", 0, refs[1].stop)], frames)
        self.assertEqual(result["onset_silence"], 10)
        self.assertEqual(result["offset_silence"], 5)
        self.assertEqual(result["interior_silence"], 24)

    def test_single_observation_shared_and_c_unchanged(self):
        bank = {"discrete": models_for("discrete", True, True)}
        acoustic = Mock(models=bank)
        acoustic.observations.return_value = {"discrete": np.array([0, 1, 4, 2, 3])}
        example = [(np.ones(800), [Segment("tres", 0, 2), Segment("uno", 3, 5)], {})]
        codes = {word: (.7, .2) for word in ("uno", "tres")}
        with patch.object(bench.duration, "search", wraps=bench.duration.search) as search:
            rows = list(bench.measure(acoustic, bank, codes, example, 0, "mock"))
        acoustic.observations.assert_called_once()
        self.assertEqual(len(rows), 4)
        for call in search.call_args_list:
            self.assertEqual(call.kwargs, {"silence": "sil", "variants": {"C": bench.duration.VARIANTS["C"]}})
        for row in rows:
            self.assertEqual((row["exact"], row["recovered"], row["regressed"]), (1, 0, 0))

    def test_fails_on_changed_c_or_missing_baseline_and_existing_output(self):
        bench.verify()
        with (bench.DOCS/bench.prior.OUTPUT).open(newline="") as stream:
            rows = [dict(r, source="digital") for r in csv.DictReader(stream) if r["variant"] in bench.DECODERS]
        bench.parity(rows, 25, 13)
        with self.assertRaises(ValueError):
            bench.parity(rows[:-1], 25, 13)
        rows[1]["lost"] = "999"
        with self.assertRaises(ValueError):
            bench.parity(rows, 25, 13)
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp))

    def test_separate_gates_for_background_and_consonant_proxies(self):
        rows = []
        for panel in ("same_speaker", "repeat_cross_speaker", "digital_zero", "recorded_background"):
            gaps = {"digital_zero": [80, 240], "recorded_background": [100]}.get(panel, [0, 80, 240])
            for gap in gaps:
                for source in bench.SOURCES:
                    rows.append(dict(kind="discrete", variant="C", source=source, gap_ms=gap, panel=panel,
                                     no_path_speech=0, no_path_quiet=0, exact=2, word_reference=141,
                                     word_insertions=1, word_deletions=0, word_substitutions=5,
                                     onset_frames=100, onset_silence=0, offset_frames=100, offset_silence=0,
                                     pause_frames=0, pause_false_frames=0,
                                     quiet_false=int(panel == "recorded_background" and source == "digital")))
        rows[1]["onset_silence"] = 1
        self.assertFalse(bench.failures(rows, "discrete", "C"))
        rows[1]["onset_silence"] = 2
        rows[-1]["quiet_false"] = 1
        self.assertEqual(bench.failures(rows, "discrete", "C"), ["background", "onset_silence"])
