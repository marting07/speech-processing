import gzip
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extraction_config import entry_extraction_config
from speech_proximity import INDEX_TYPES, ProximityIndexManager


class ProximityExtractionTests(unittest.TestCase):
    def setUp(self):
        self.word = {"label": "train", "mfcc": [[1., 2.], [2., 3.]],
                     "pre_emphasis": .97}
        self.matrix = np.array(self.word["mfcc"])
        self.profile, _ = entry_extraction_config(self.word, "mfcc", 2)

    def test_all_indexes_preserve_profile_and_score_after_reload(self):
        for kind in INDEX_TYPES:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "index.gz"
                index = ProximityIndexManager(index_type=kind)
                index.ingest_dictionary([self.word])
                index.save(path)
                loaded = ProximityIndexManager.load(path)
                self.assertEqual(loaded.extraction_config, self.profile)
                self.assertTrue(loaded.extraction_assumptions)
                result = loaded.query(self.matrix, extraction_config=self.profile)
                self.assertEqual(result["matches"][0]["label"], "train")
                self.assertEqual(result["matches"][0]["distance"], 0.)

    def test_mixed_profile_rejected_before_bulk_insert(self):
        index = ProximityIndexManager()
        other = dict(self.word, pre_emphasis=.5)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            index.ingest_dictionary([self.word, other])
        self.assertFalse(index.items)
        self.assertIsNone(index.extraction_config)

    def test_profile_mismatch_rejected_on_append_and_query(self):
        index = ProximityIndexManager()
        index.add_dictionary_entry(self.word)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            index.add_dictionary_entry(dict(self.word, pre_emphasis=.5))
        with self.assertRaisesRegex(ValueError, "do not match"):
            index.query(self.matrix, extraction_config=dict(self.profile, pre_emphasis=.5))
        with self.assertRaisesRegex(ValueError, "do not match"):
            index.query(self.matrix)
        self.assertEqual(len(index.items), 1)

    def test_invalid_matrix_cannot_poison_index(self):
        index = ProximityIndexManager()
        with self.assertRaisesRegex(ValueError, "finite"):
            index.add_word("bad", np.array([[np.nan, 1.]]))
        self.assertFalse(index.items)

    def test_legacy_index_requires_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.gz"
            with gzip.open(path, "wb") as stream:
                pickle.dump({"version": 1, "feature_type": "mfcc", "index_type": "bktree"}, stream)
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                ProximityIndexManager.load(path)
