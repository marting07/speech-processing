from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from recognition_benchmark import exact_dtw, metrics, mfcc_config, prepare_output, write_private
from speech_dsp import dtw_distance
from experiment_splits import grouped_split, leakage_counts


class BenchmarkTests(unittest.TestCase):
    def test_exact_dtw_matches_existing_recurrence(self):
        rng=np.random.default_rng(13)
        for n,m in ((1,1),(3,7),(8,2),(15,15)):
            a,b=rng.normal(size=(n,4)),rng.normal(size=(m,4))
            self.assertAlmostEqual(exact_dtw(a,b),dtw_distance(a,b),places=12)

    def test_metrics_include_absent_predictions(self):
        result=metrics(["a","a","b"],["a","a","a"],["a","b"])
        self.assertAlmostEqual(result["top1"],2/3)
        self.assertAlmostEqual(result["macro_f1"],.4)
        self.assertEqual(result["confusion"],[[2,0],[1,0]])

    def test_grouped_splits_reproducible_and_disjoint(self):
        records=[dict(id=str(i),label=str(i%2),speaker=str(i//2),
                      source=str(i),duplicate=str(i)) for i in range(40)]
        a=grouped_split(records,"speaker",restarts=3)
        self.assertEqual(a,grouped_split(records,"speaker",restarts=3))
        self.assertEqual(leakage_counts(records,a),dict(source=[0]*3,duplicate=[0]*3,speaker=[0]*3))
        for split in a:
            self.assertEqual({records[int(i)]["label"] for i in split},{"0","1"})


    def test_mfcc_config_rejects_unknown_or_incompatible_features(self):
        entry = dict(sampling_rate_hz=8000, frame_ms=30, hop_ms=10,
                     pre_emphasis=0.97, window="hamming",
                     mfcc=dict(num_filters=20, fmin_hz=0, fmax_hz=4000))
        self.assertEqual(mfcc_config(entry, np.ones((3, 4)))["n_fft"], 240)
        with self.assertRaisesRegex(ValueError, "Missing MFCC"):
            mfcc_config(dict(entry, mfcc={}), np.ones((3, 4)))
        with self.assertRaisesRegex(ValueError, "Invalid MFCC"):
            mfcc_config(entry, np.ones((3, 21)))
        with self.assertRaisesRegex(ValueError, "finite"):
            mfcc_config(entry, np.array([[np.nan]]))

    def test_private_output_replaces_symlink_without_modifying_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "original"
            target.write_bytes(b"unchanged")
            output = root / "manifest.json"
            output.symlink_to(target)
            write_private(output, b"private contents")
            self.assertFalse(output.is_symlink())
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(output.read_bytes(), b"private contents")
            self.assertEqual(target.read_bytes(), b"unchanged")


class OutputPrivacyTests(unittest.TestCase):
    def test_only_ignored_artifacts_or_external_output_are_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", repo], check=True)
            (repo / ".gitignore").write_text("private_experiments/\n")
            default_output = repo / "private_experiments" / "pilot"
            self.assertEqual(prepare_output(default_output), default_output)
            self.assertEqual(prepare_output(root / "outside"), root / "outside")
            with self.assertRaisesRegex(ValueError, "outside Git"):
                prepare_output(repo / "reports" / "pilot")
            self.assertFalse((repo / "reports").exists())

            # A symlink in the path must not conceal a staging-visible destination.
            (repo / "reports").mkdir()
            (repo / "private_experiments" / "alias").symlink_to(repo / "reports")
            with self.assertRaisesRegex(ValueError, "outside Git"):
                prepare_output(repo / "private_experiments" / "alias" / "pilot")
            self.assertFalse((repo / "reports" / "pilot").exists())

            # A force-tracked output file is not protected by .gitignore.
            manifest = default_output / "speaker_manifest.json"
            manifest.write_text("synthetic")
            subprocess.run(["git", "-C", repo, "add", "-f", manifest], check=True)
            with self.assertRaisesRegex(ValueError, "ignored and untracked"):
                prepare_output(default_output)
            self.assertEqual(manifest.read_text(), "synthetic")


class MetadataTests(unittest.TestCase):
    def test_nfc_join_unknown_and_ambiguity(self):
        import csv
        from mswc_metadata import join_metadata
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/"es"
            folder.mkdir()
            row=dict(SET="TRAIN",LINK="canción/a.opus",WORD="canción",VALID="True",SPEAKER="a"*128,GENDER="")
            def write(rows):
                with (folder/"es_splits.csv").open("w") as f:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(rows)
            write([row])
            entry=dict(feature_type="mfcc",dataset_language="es",label="es:cancio\u0301n",
                       source_utterance="es:cancio\u0301n:a.opus")
            self.assertEqual(len(join_metadata([entry],directory)),1)
            with self.assertRaises(ValueError):
                join_metadata([dict(entry,source_utterance="unknown")],directory)
            write([row,row])
            with self.assertRaisesRegex(ValueError,"Ambiguous"):
                join_metadata([entry],directory)
            write([dict(row,SPEAKER="unknown")])
            with self.assertRaisesRegex(ValueError,"unknown speaker"):
                join_metadata([entry],directory)

if __name__=="__main__":unittest.main()
