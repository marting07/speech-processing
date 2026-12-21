"""6.7 synthetic contracts: no corpus, private manifests or checkpoints required."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import frozen_digits_67 as digits
from experiments.recognition_benchmark import exact_dtw
from scripts import benchmark_recognition_67 as bench


def folds():
    return {fold: [dict(split=fold, label=digits.LABELS[i % 10], samples=1600,
                        speaker=f"{fold}{i % speakers}", clip=f"{fold}{i}.mp3",
                        pcm_sha256=f"{fold}{i}") for i in range(n)]
            for fold, n, speakers in (("train", 1600, 1108), ("validation", 300, 224))}


class RecognitionTests(unittest.TestCase):
    def test_missing_duplicate_held_out_and_cross_fold_leakage(self):
        data = folds()
        self.assertEqual(len(digits.validate_folds(data)), 300)
        for field in ("speaker", "pcm_sha256", "clip", "split"):
            data = folds()
            data["validation"][0][field] = data["train"][0][field]
            with self.assertRaises(ValueError):
                digits.validate_folds(data)
        with self.assertRaises(ValueError):
            digits.validate_folds(dict(folds(), test=[]))
        data = folds()
        data["validation"].pop()
        with self.assertRaises(ValueError):
            digits.validate_folds(data)

    def test_pinned_prefix_stops_before_test(self):
        data = folds()
        prefix = json.dumps({"archive_sha256": "a", "subsets": dict(data, test=["held out"])},
                            indent=2).split('    "test": [')[0].encode()
        train = prefix.split(b'    "validation": [')[0]
        meta = dict(training_manifest_sha256=sha256(train).hexdigest(), source_corpus_sha256="a")
        with TemporaryDirectory() as tmp, patch.object(digits, "DEVELOPMENT", sha256(prefix).hexdigest()):
            path = Path(tmp)/"selection"
            path.write_bytes(prefix+b'    "test": [\nnot JSON')
            self.assertEqual(digits.development(path, meta), data["validation"])
            path.write_bytes(prefix.replace(b"cero", b"otro")+b'    "test": [\n')
            with self.assertRaises(ValueError):
                digits.development(path, meta)

    def test_decode_only_selected_spanish_member_and_verify_pcm(self):
        with TemporaryDirectory() as tmp, patch.object(digits.profile, "_decode_compressed") as decode:
            path = Path(tmp)/"corpus.tar.gz"
            with tarfile.open(path, "w:gz") as stream:
                for name in ("en/clips/a.mp3", "es/clips/b.mp3", "es/clips/a.mp3"):
                    info = tarfile.TarInfo(name)
                    info.size = len(name)
                    stream.addfile(info, BytesIO(name.encode()))
            pcm = decode.return_value = b"\x00\x40"*960
            row = dict(clip="a.mp3", samples=960, pcm_sha256=sha256(pcm).hexdigest())
            samples, = digits.validation_audio(path, [row])
            np.testing.assert_array_equal(samples, .5)
            decode.assert_called_once_with(b"es/clips/a.mp3", ".mp3")
            with self.assertRaises(ValueError):
                digits.validation_audio(path, [dict(row, samples=961)])
            with self.assertRaises(ValueError):
                digits.validation_audio(path, [dict(row, clip="missing")])

    @unittest.skipUnless(shutil.which("cc"), "DTW benchmark needs a C compiler")
    def test_native_dtw_all_costs_and_first_tie(self):
        rng = np.random.default_rng(6)
        q = rng.normal(size=(7, 15))
        refs = [rng.normal(size=(n, 15)) for n in (1, 9, 20)] + [q, q]
        with digits.compiled_kernel() as library:
            model = digits.ExactDTW(library, np.vstack(refs), list(map(len, refs)), [1, 2, 3, 4, 5])
            expected = [exact_dtw(q, ref) for ref in refs]
            np.testing.assert_allclose(model.scores(q), expected, atol=1e-12, rtol=0)
            self.assertEqual(model.predict(q), 4)
            with self.assertRaises(ValueError):
                model.scores(q[:, :14])
            with self.assertRaises(ValueError):
                digits.ExactDTW(library, q, [9], [1])

    def test_missing_segment_is_not_a_prediction(self):
        rec = Mock()
        pred, reason, _ = bench.recognize(rec, np.zeros(1600))
        self.assertEqual(pred, (10, 10, 10))
        self.assertEqual(reason, "none")
        rec.predict.assert_not_called()

    def test_all_conditions_paired_before_segmentation(self):
        x = .2*np.sin(.12*np.arange(1200))
        x.flags.writeable = False
        results = {key: (y, delta) for key, y, delta in bench.trials(0, x)}
        self.assertEqual(len(results), 54)
        for (group, kind, db, method), (y, change) in results.items():
            mix = results[group, kind, db, "direct"][0]
            self.assertAlmostEqual(bench.db_ratio(x, mix-x), db)
            self.assertAlmostEqual(change, bench.db_ratio(mix-x, y-x))
            self.assertIn(method, bench.PANELS[group])
            if db == 20:
                np.testing.assert_allclose(10*(mix-x), results[group, kind, 0, "direct"][0]-x,
                                           atol=1e-14)

    def test_rejection_f1_and_paired_flips(self):
        truth = np.arange(10)
        original = [((i,)*3, "accepted", None) for i in truth]
        original[0] = ((1,)*3, "accepted", None)
        results = []
        for i, item in enumerate(original):
            result = {}
            for name, methods in bench.PANELS.items():
                for kind in bench.panel.NOISES:
                    for db in bench.panel.LEVELS:
                        for method in methods:
                            out = item[:2]
                            if method != "direct":
                                out = ((i,)*3, "accepted") if i != 2 else ((10,)*3, "multiple")
                            result[name, kind, db, method] = (*out, float(method != "direct"))
            results.append(result)
        rows, words = bench.summarize(truth, original, results)
        self.assertEqual((len(rows), len(words)), (165, 1650))
        row = next(r for r in rows if r["method"] == "kalman")
        self.assertEqual((row["correct"], row["multiple"], row["improved_but_lost"]), (9, 1, 1))
        self.assertEqual((row["gained"], row["lost"]), (1, 1))
        self.assertEqual(float(row["macro_f1"]), .9)
        self.assertTrue(all(w["reject"] == 1 for w in words
                            if w["word"] == "dos" and w["method"] == "kalman"))

    def test_bootstrap_preserves_clusters(self):
        changes = np.array([[1]*6, [-1]*6, [0]*6])
        np.testing.assert_array_equal(bench.bootstrap(changes, ["one", "one", "two"]), [0, 0])
        np.testing.assert_array_equal(bench.bootstrap(changes, ["one", "two", "three"]), [-100, 100])

    def test_control_chain_and_refuse_existing_output(self):
        bench.verify()
        with patch.object(bench, "PROTOCOL", "invalid"), self.assertRaises(ValueError):
            bench.verify()
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            bench.run(None, None, None, Path(tmp), 1)
