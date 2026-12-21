"""8.3 contracts on generated signals only, without private inputs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import connected_digits_83 as digits
from scripts import benchmark_connected_digits as bench


def records(split, count, speakers):
    return [dict(split=split, label=digits.LABELS[i % 10], samples=3200,
                 speaker=f"{split}{i % speakers}", clip=f"{split}{i}.mp3", pcm_sha256=f"{split}{i}")
            for i in range(count)]


class DigitTests(unittest.TestCase):
    def test_selection_ignores_test_and_rejects_leakage_before_sampling(self):
        train = records("train", 1600, 1108)
        validation = records("validation", 300, 224)
        for field in (None, "speaker", "clip", "pcm_sha256"):
            rows = train.copy()
            if field:
                rows[-1] = dict(rows[-1], **{field: validation[0][field]})
            plan = dict(archive_sha256="a", subsets=dict(train=rows, validation=validation, test=[0]))
            prefix = json.dumps(plan, indent=2).split('    "test": [')[0].encode()
            training = prefix.split(b'    "validation": [')[0]
            meta = dict(training_manifest_sha256=sha256(training).hexdigest(), source_corpus_sha256="a")
            with TemporaryDirectory() as tmp, patch.object(digits.corpus, "DEVELOPMENT", sha256(prefix).hexdigest()):
                path = Path(tmp)/"selection"
                path.write_bytes(prefix+b'    "test": [\ninvalid')
                if field:
                    with self.assertRaises(ValueError):
                        digits.selection(path, meta)
                else:
                    selected, valid = digits.selection(path, meta)
                    self.assertEqual(valid, validation)
                    self.assertEqual(Counter(r["label"] for r in selected), dict.fromkeys(digits.LABELS, 48))
                    self.assertEqual(selected[:48], train[:480:10])

    def test_no_duplicate_takes_in_panels(self):
        rows = records("validation", 300, 224)
        panels = digits.groups(rows)
        pairs = panels["repeat_cross_speaker"]
        self.assertEqual(sorted(i for pair in pairs for i in pair), list(range(300)))
        for i, j in pairs:
            self.assertEqual(rows[i]["label"], rows[j]["label"])
            self.assertNotEqual(rows[i]["speaker"], rows[j]["speaker"])
        for group in panels["same_speaker"]:
            self.assertEqual(len({rows[i]["speaker"] for i in group}), 1)
        rows[0]["speaker"] = rows[10]["speaker"]
        with self.assertRaises(ValueError):
            digits.groups(rows)

    def test_centers_and_partial_frames(self):
        for gap in (0, 80, 240):
            for n in (1639, 1640, 1641):
                signal, (first, second) = digits.join([("uno", np.ones(n)), ("dos", -np.ones(1600))], gap)
                centers = np.arange(len(digits.corpus.features(signal)))*80+120
                self.assertEqual(first.start, 0)
                self.assertEqual(first.stop, sum(centers < n))
                self.assertEqual(second.start-first.stop, gap//10)
                self.assertEqual(second.stop, len(centers))
                np.testing.assert_array_equal(signal[n:n+gap*8], 0)

    def test_fallback_preserves_recording(self):
        signal = np.zeros(3200)
        with patch.object(bench.corpus.profile, "energy_cut", return_value=(None, "multiple")):
            result, count = bench.prepare([{"label": "dos"}], [signal])
        self.assertEqual(count, 1)
        self.assertIs(result[0][1], signal)

    def test_fit_and_unsegmented_decoding(self):
        rng = np.random.default_rng(83)
        tokens = [(w, rng.normal(size=3200)) for w in digits.LABELS]
        fitted = digits.fit(tokens)
        self.assertEqual(fitted.codebook.shape, (64, 15))
        for r in bench.quiet(fitted):
            self.assertEqual((r["quiet"], r["quiet_false"], r["no_path_quiet"]), (1, 0, 0))
        with patch.object(bench, "decode", wraps=bench.decode) as decode, patch.object(
                bench.corpus, "features", wraps=bench.corpus.features) as features:
            rows = bench.evaluate(fitted, tokens, [[0, 1, 2]], 80, "test")
            self.assertEqual(features.call_count, 1)
            self.assertEqual(decode.call_count, 2)
            for args, kwargs in decode.call_args_list:
                self.assertEqual(len(args), 2)
                self.assertEqual(kwargs, {"silence": "sil"})
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual((r["speech"], r["word_reference"]), (1, 3))
            self.assertEqual(r["pause_frames"], 16 if r["method"] == "viterbi" else "")

    def test_frozen_and_no_overwrite(self):
        bench.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp))
