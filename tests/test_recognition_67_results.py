"""Cross-check the public aggregate tables without any private inputs."""
import csv
from pathlib import Path
import unittest

from experiments.frozen_digits_67 import LABELS, MODELS
from scripts.benchmark_recognition_67 import PANELS


def table(name, keys):
    path = Path(__file__).resolve().parents[1]/"docs"/f"recognition_{name}_67.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[key] for key in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate aggregate key")
    return result


class PublishedRecognitionTests(unittest.TestCase):
    def test_confusion_matrices_include_rejects_and_match_metrics(self):
        keys = ("panel", "noise", "snr_db", "method", "model")
        words = table("words", (*keys, "word"))
        conditions = table("conditions", keys)
        self.assertEqual((len(conditions), len(words)), (165, 1650))
        for key, row in conditions.items():
            group, noise, level, _, model = key
            matrix = [words[(*key, word)] for word in LABELS]
            hits = 0
            f1 = 0
            for word, counts in zip(LABELS, matrix, strict=True):
                self.assertEqual(sum(int(counts[k]) for k in (*LABELS, "reject")), 30)
                self.assertEqual(int(counts["clips"]), 30)
                actual = int(counts[word])
                direct = int(words[group, noise, level, "direct", model, word][word])
                self.assertEqual(actual-direct, int(counts["gained"])-int(counts["lost"]))
                hits += actual
                f1 += 2*actual/(30+sum(int(r[word]) for r in matrix))
            self.assertEqual(int(row["correct"]), hits)
            self.assertAlmostEqual(float(row["top1"]), hits/300, places=9)
            self.assertAlmostEqual(float(row["macro_f1"]), f1/10, places=9)
            rejected = sum(int(r["reject"]) for r in matrix)
            self.assertEqual(rejected, sum(int(row[k]) for k in ("none", "multiple", "short")))
            self.assertEqual(int(row["accepted"])+rejected, 300)
            self.assertLessEqual(int(row["improved_but_lost"]), int(row["lost"]))
            for k in ("gained", "lost"):
                self.assertEqual(int(row[k]), sum(int(r[k]) for r in matrix))
        control = conditions["original", "original", "", "direct", "cnn"]
        self.assertEqual((control["correct"], control["multiple"]), ("258", "13"))

    def test_summary_uses_six_paired_conditions_within_each_panel(self):
        conditions = table("conditions", ("panel", "noise", "snr_db", "method", "model"))
        summary = table("summary", ("panel", "model", "method"))
        self.assertEqual(len(summary), 27)
        for group, methods in PANELS.items():
            for model in MODELS:
                direct = int(summary[group, model, "direct"]["correct"])
                for method in methods:
                    rows = [conditions[group, kind, db, method, model]
                            for kind in ("white", "colored") for db in ("0", "10", "20")]
                    total = summary[group, model, method]
                    self.assertEqual(int(total["trials"]), 1800)
                    for k in ("correct", "gained", "lost"):
                        self.assertEqual(int(total[k]), sum(int(r[k]) for r in rows))
                    correct = int(total["correct"])
                    self.assertAlmostEqual(float(total["top1"]), correct/1800, places=9)
                    self.assertAlmostEqual(float(total["delta_pp"]), (correct-direct)/18, places=7)
                    self.assertTrue(-100 <= float(total["low_pp"]) <= float(total["high_pp"]) <= 100)
