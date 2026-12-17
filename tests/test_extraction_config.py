"""Saved extraction contracts must reproduce training features without UI defaults."""

from copy import deepcopy
import gzip
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from dictionary_store import build_entry
from extraction_config import (
    collect_feature_records, default_extraction_config, entry_extraction_config,
    extract_with_config, extraction_feature_dim, format_extraction_config,
    validate_extraction_config,
)
from speech_ann import (
    create_ann_evaluation_split, load_ann_model, prepare_ann_dataset,
    resolve_ann_test_set, save_ann_model, train_ann,
)
from speech_hmm_persist import (
    load_hmm_bundle, query_persisted_hmm, save_hmm_bundle, train_persisted_hmm_models,
)


def custom_config(feature="mfcc"):
    config = default_extraction_config(feature)
    config.update(frame_ms=25.0, hop_ms=7.0, pre_emphasis=0.95)
    if feature == "mfcc":
        config.update(num_filters=10, num_coefficients=4, fmin_hz=100.0, fmax_hz=3200.0, n_fft=256)
    elif feature == "lpc":
        config["order"] = 10
    elif feature == "wavelet":
        config.update(min_scale=4, max_scale=8)
    return config


def entry_with_config(config, label="seis", offset=0.0):
    t = np.arange(800) / config["sampling_rate_hz"]
    samples = np.sin(2 * np.pi * (250 + offset) * t)
    features = extract_with_config(samples, config["sampling_rate_hz"], config)
    return build_entry(
        label=label, fs=config["sampling_rate_hz"], segment_seconds=(0, 0.1),
        spectrogram=np.zeros((1, 1)), feature_type=config["feature_type"], feature_matrix=features,
        frame_ms=config["frame_ms"], hop_ms=config["hop_ms"], pre_emphasis=config["pre_emphasis"],
        mel_filters=config.get("num_filters", 15), mel_coefficients=config.get("num_coefficients"),
        mfcc_n_fft=config.get("n_fft"), mel_fmin_hz=config.get("fmin_hz", 80), mel_fmax_hz=config.get("fmax_hz", 4000),
        lpc_order=config.get("order", 12), wavelet_min_scale=config.get("min_scale", 6),
        wavelet_max_scale=config.get("max_scale", 24),
    )


class ExtractionConfigTests(unittest.TestCase):
    def test_all_feature_profiles_roundtrip_from_dictionary_metadata(self):
        for feature in ("mfcc", "bark", "lpc", "wavelet"):
            with self.subTest(feature=feature):
                config = custom_config(feature)
                entry = entry_with_config(config)
                _, restored, assumptions = collect_feature_records([entry], feature)
                self.assertEqual(restored, config)
                self.assertEqual(assumptions, ())
                self.assertEqual(extraction_feature_dim(restored), extraction_feature_dim(config))

    def test_legacy_settings_are_inferred_and_assumptions_are_visible(self):
        entry = {"label": "seis", "mfcc": [[1, 2, 3, 4]]}
        config, assumptions = entry_extraction_config(entry, "mfcc", 4)
        self.assertEqual(config["num_coefficients"], 4)
        self.assertEqual(config["num_filters"], 15)
        self.assertIn("sampling_rate_hz", assumptions)
        self.assertIn("pre_emphasis", assumptions)
        self.assertIn("Assumed legacy fields", format_extraction_config(config, assumptions))
        self.assertIn("unknown", format_extraction_config(None))

    def test_missing_preemphasis_is_a_single_explicit_assumption(self):
        entry = entry_with_config(default_extraction_config("bark"))
        del entry["pre_emphasis"]
        _, config, assumptions = collect_feature_records([entry], "bark")
        self.assertEqual(config["pre_emphasis"], 0.97)
        self.assertEqual(assumptions, ("pre_emphasis",))

    def test_missing_fft_metadata_uses_frame_sized_fft_not_ui_or_global_default(self):
        config = custom_config()
        config["n_fft"] = 200
        entry = entry_with_config(config)
        del entry["mfcc"]["n_fft"]
        _, restored, assumptions = collect_feature_records([entry], "mfcc")
        self.assertEqual(restored["n_fft"], 200)
        self.assertEqual(assumptions, ())

    def test_mixed_same_width_common_settings_are_rejected(self):
        base = entry_with_config(custom_config())
        for key, value in (("sampling_rate_hz", 16000), ("frame_ms", 20), ("hop_ms", 5), ("pre_emphasis", 0)):
            other = deepcopy(base)
            other[key] = value
            if key == "sampling_rate_hz":
                other["mfcc"]["n_fft"] = 512
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                collect_feature_records([base, other], "mfcc")

    def test_mixed_same_width_feature_specific_settings_are_rejected(self):
        for feature, field, key, value in (
            ("mfcc", "mfcc", "num_filters", 12), ("mfcc", "mfcc", "fmin_hz", 120),
            ("mfcc", "mfcc", "fmax_hz", 3000), ("mfcc", "mfcc", "n_fft", 512),
            ("wavelet", "wavelet", "min_scale", 5),
        ):
            base = entry_with_config(custom_config(feature))
            other = deepcopy(base)
            other[field][key] = value
            if feature == "wavelet":
                other[field]["max_scale"] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                collect_feature_records([base, other], feature)

    def test_unsupported_window_and_declared_dimension_mismatch_are_rejected(self):
        for feature, field, key in (("mfcc", "mfcc", "num_coefficients"), ("lpc", "lpc", "order"),
                                    ("bark", "bark_energies", "num_bands"), ("wavelet", "wavelet", "max_scale")):
            entry = entry_with_config(custom_config(feature))
            entry[field][key] += 1
            with self.subTest(feature=feature), self.assertRaises(ValueError):
                collect_feature_records([entry], feature)
        entry = entry_with_config(custom_config())
        entry["window"] = "hann"
        with self.assertRaisesRegex(ValueError, "window"):
            collect_feature_records([entry], "mfcc")

    def test_invalid_parameters_are_rejected(self):
        for key, value in (("version", 3), ("sampling_rate_hz", 0), ("sampling_rate_hz", 8000.5),
                           ("frame_ms", 0), ("hop_ms", 0), ("pre_emphasis", np.nan),
                           ("pre_emphasis", 1.1), ("num_filters", 1), ("n_fft", 2),
                           ("fmax_hz", 5000), ("fmin_hz", -1), ("frame_ms", "25"),
                           ("frame_ms", 1e308), ("frame_ms", 1+2j), ("pre_emphasis", True)):
            config = custom_config()
            config[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_extraction_config(config)

    def test_saved_profile_dispatch_matches_direct_dsp_calls(self):
        from speech_dsp import compute_mfcc, compute_bark_band_energies, compute_lpc_features, compute_wavelet_features
        samples = np.sin(np.arange(800) * 0.2)
        common = dict(frame_ms=25, hop_ms=7, pre_emphasis=0.95)
        expected = {
            "mfcc": compute_mfcc(samples, 8000, num_filters=10, num_ceps=4, n_fft=256, fmin=100, fmax=3200, **common),
            "bark": compute_bark_band_energies(samples, 8000, **common),
            "lpc": compute_lpc_features(samples, 8000, order=10, **common),
            "wavelet": compute_wavelet_features(samples, 8000, min_scale=4, max_scale=8, **common),
        }
        for feature, matrix in expected.items():
            with self.subTest(feature=feature):
                np.testing.assert_array_equal(extract_with_config(samples, 8000, custom_config(feature)), matrix)

    def test_recording_rate_mismatch_and_nonfinite_audio_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "model requires 8000 Hz"):
            extract_with_config(np.zeros(800), 16000, custom_config())
        with self.assertRaisesRegex(ValueError, "finite one-dimensional"):
            extract_with_config(np.array([np.nan]), 8000, custom_config())


class ModelExtractionPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.config = custom_config()
        self.dictionary = [entry_with_config(self.config, label, j * 100 + i * 20)
                           for j, label in enumerate(("seis", "siete")) for i in range(3)]

    def ann_model(self):
        dataset = prepare_ann_dataset(self.dictionary, "mfcc")
        split, train, _ = create_ann_evaluation_split(dataset)
        model, _ = train_ann(dataset.X[train], dataset.y[train], dataset.idx_to_label, "mfcc", epochs=2,
                             extraction_config=dataset.extraction_config, extraction_assumptions=dataset.extraction_assumptions)
        model.evaluation_split = split
        return model

    def test_ann_persists_extraction_profile_and_preserves_test_membership(self):
        model = self.ann_model()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.ann.gz")
            save_ann_model(model, path)
            restored = load_ann_model(path)
        self.assertEqual(restored.extraction_config, self.config)
        self.assertEqual(restored.extraction_assumptions, ())
        before = resolve_ann_test_set(model, self.dictionary)
        after = resolve_ann_test_set(restored, list(reversed(self.dictionary)))
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)

    def test_ann_detects_metadata_change_even_without_feature_change(self):
        model = self.ann_model()
        dictionary = deepcopy(self.dictionary)
        for entry in dictionary:
            entry["hop_ms"] = 5
        with self.assertRaisesRegex(ValueError, "extraction settings differ"):
            resolve_ann_test_set(model, dictionary)

    def test_ann_rejects_wrong_width_instead_of_broadcasting_a_scalar_query(self):
        model = self.ann_model()
        for X in (np.zeros((1, 1)), np.zeros(8), np.full((1, 8), np.nan)):
            with self.subTest(shape=X.shape), self.assertRaises(ValueError):
                model.predict_proba(X)

    def test_both_hmm_types_persist_extraction_profile(self):
        for kind in ("discrete", "continuous"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                bundle = train_persisted_hmm_models(self.dictionary, "mfcc", kind, n_states=2, codebook_size=3, n_iters=1)
                path = str(Path(directory) / "model.hmm.gz")
                save_hmm_bundle(bundle, path)
                restored = load_hmm_bundle(path)
                self.assertEqual(restored["extraction_config"], self.config)
                self.assertEqual(restored["extraction_assumptions"], ())
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    query_persisted_hmm(restored, np.zeros((3, 1)))

    def test_legacy_model_files_remain_readable_without_inventing_settings(self):
        model = self.ann_model()
        bundle = train_persisted_hmm_models(self.dictionary, "mfcc", "continuous", n_states=2, n_iters=1)
        with tempfile.TemporaryDirectory() as directory:
            for kind, obj, save, load in (("ann", model, save_ann_model, load_ann_model),
                                          ("hmm", bundle, save_hmm_bundle, load_hmm_bundle)):
                path = str(Path(directory) / kind)
                save(obj, path)
                with gzip.open(path, "rb") as file:
                    payload = pickle.load(file)
                del payload["extraction_config"]
                del payload["extraction_assumptions"]
                with gzip.open(path, "wb") as file:
                    pickle.dump(payload, file)
                restored = load(path)
                if kind == "ann":
                    self.assertIsNone(restored.extraction_config)
                    np.testing.assert_allclose(restored.predict_proba(np.zeros((1, 8))), model.predict_proba(np.zeros((1, 8))))
                else:
                    self.assertIsNone(restored.get("extraction_config"))
                    self.assertIsNotNone(query_persisted_hmm(restored, np.zeros((3, 4)))[0])

    def test_training_rejects_mixed_profiles_for_ann_and_both_hmms(self):
        dictionary = deepcopy(self.dictionary)
        dictionary[-1]["pre_emphasis"] = 0
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            prepare_ann_dataset(dictionary, "mfcc")
        for kind in ("discrete", "continuous"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Incompatible"):
                train_persisted_hmm_models(dictionary, "mfcc", kind, n_iters=1)

    def test_legacy_assumption_flags_survive_model_roundtrips(self):
        dictionary = [entry_with_config(default_extraction_config("mfcc"), label, i * 100)
                      for i, label in enumerate(("seis", "siete"))]
        for entry in dictionary:
            del entry["pre_emphasis"]
        dataset = prepare_ann_dataset(dictionary, "mfcc")
        model, _ = train_ann(dataset.X, dataset.y, dataset.idx_to_label, "mfcc", epochs=1,
                             extraction_config=dataset.extraction_config, extraction_assumptions=dataset.extraction_assumptions)
        bundle = train_persisted_hmm_models(dictionary, "mfcc", "continuous", n_states=2, n_iters=1)
        with tempfile.TemporaryDirectory() as directory:
            ann_path, hmm_path = str(Path(directory) / "ann.gz"), str(Path(directory) / "hmm.gz")
            save_ann_model(model, ann_path)
            save_hmm_bundle(bundle, hmm_path)
            self.assertEqual(load_ann_model(ann_path).extraction_assumptions, ("pre_emphasis",))
            self.assertEqual(load_hmm_bundle(hmm_path)["extraction_assumptions"], ("pre_emphasis",))

    def test_invalid_saved_profiles_are_rejected_on_load(self):
        model = self.ann_model()
        bundle = train_persisted_hmm_models(self.dictionary, "mfcc", "continuous", n_states=2, n_iters=1)
        with tempfile.TemporaryDirectory() as directory:
            for kind, obj, save, load in (("ann", model, save_ann_model, load_ann_model),
                                          ("hmm", bundle, save_hmm_bundle, load_hmm_bundle)):
                path = str(Path(directory) / kind)
                save(obj, path)
                with gzip.open(path, "rb") as file:
                    payload = pickle.load(file)
                payload["extraction_config"]["num_coefficients"] = 3
                with gzip.open(path, "wb") as file:
                    pickle.dump(payload, file)
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    load(path)


if __name__ == "__main__":
    unittest.main()
