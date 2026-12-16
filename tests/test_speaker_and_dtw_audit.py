import tempfile
import unittest
from pathlib import Path

import numpy as np

from dictionary_store import find_best_match_label
from speech_ann import (create_ann_evaluation_split, load_ann_model, prepare_ann_dataset,
                        resolve_ann_test_set, save_ann_model, train_ann)


class AuditRegressionTests(unittest.TestCase):
    def test_dtw_rejects_bad_templates(self):
        entries = [
            {'label': 'broken', 'mfcc': [['NaN']]},
            {'label': 'ragged', 'mfcc': [[1.], [1., 2.]]},
            {'label': 'correct', 'mfcc': [[0.]]},
        ]
        label, distance = find_best_match_label(entries, np.array([[0.]]), 'mfcc')
        self.assertEqual((label, distance), ('correct', 0.))
        self.assertEqual(find_best_match_label(entries, np.array([[np.nan]]), 'mfcc'), (None, None))

    def test_speaker_disjoint_persists_and_detects_changed_attribution(self):
        groups = [
            {'label': label, 'mfcc': [[i * 10 + j, 1.0], [1., 2]], 'speaker_id': f'p{i}'}
            for i in range(4) for j, label in enumerate(('one', 'two'))
        ]
        ds = prepare_ann_dataset(groups, 'mfcc')
        split, a, b = create_ann_evaluation_split(ds)
        self.assertEqual(split.version, 2)
        self.assertTrue(len(b))
        self.assertFalse({ds.speaker_ids[i] for i in a} & {ds.speaker_ids[i] for i in b})
        self.assertEqual(set(ds.y[a]), {0, 1})
        self.assertEqual(set(ds.y[b]), {0, 1})
        model, _ = train_ann(ds.X[a], ds.y[a], ds.idx_to_label, 'mfcc', epochs=2)
        model.evaluation_split = split
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.gz'
            save_ann_model(model, path)
            recovered = load_ann_model(path)
        restored, labels = resolve_ann_test_set(recovered, groups[::-1])
        np.testing.assert_array_equal(restored, ds.X[b])
        np.testing.assert_array_equal(labels, ds.y[b])
        groups[0]['speaker_id'] = 'unverified'
        with self.assertRaisesRegex(ValueError, 'Speaker metadata'):
            resolve_ann_test_set(recovered, groups)

    def test_single_speaker_never_reports_speaker_holdout(self):
        entries = [{'label': 'digit', 'mfcc': [[i]], 'speaker_id': 'one'} for i in range(4)]
        ds = prepare_ann_dataset(entries, 'mfcc')
        split, _, test = create_ann_evaluation_split(ds)
        self.assertEqual(split.version, 2)
        self.assertEqual(test.size, 0)
        del entries[0]['speaker_id']
        split, _, test = create_ann_evaluation_split(prepare_ann_dataset(entries, 'mfcc'))
        self.assertEqual(split.version, 1)
        self.assertGreater(test.size, 0)
