"""Synthetic interchange probe. Also runs against a pre-migration checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import dictionary_store as store
import speech_ann as ann
import speech_dsp as dsp
import speech_hmm_persist as hmm
from speech_proximity import INDEX_TYPES, ProximityIndexManager


def signal():
    t = np.arange(2401) / 8000
    return np.where((t > .05) & (t < .25), .4*np.sin(2*np.pi*211*t), 0.)


def write_artifacts(folder):
    folder.mkdir()
    # Small synthetic matrices keep training deterministic and independent of DSP.
    rows = [{"label": str(i // 4), "mfcc": [[i + j/10, i - j/20] for j in range(6)]}
            for i in range(8)]
    store.save_dictionary(str(folder/"dictionary.json"), rows)
    dataset = ann.prepare_ann_dataset(rows, "mfcc")
    split, train, _ = ann.create_ann_evaluation_split(dataset)
    model, _ = ann.train_ann(dataset.X[train], dataset.y[train], dataset.idx_to_label,
                             "mfcc", hidden_dim=4, epochs=2, extraction_config=dataset.extraction_config)
    model.evaluation_split = split
    ann.save_ann_model(model, str(folder/"ann.gz"))
    for kind in ("discrete", "continuous"):
        bundle = hmm.train_persisted_hmm_models(rows, "mfcc", kind, n_states=2, codebook_size=3, n_iters=2)
        hmm.save_hmm_bundle(bundle, str(folder/(kind+".gz")))
    for kind in INDEX_TYPES:
        manager = ProximityIndexManager("mfcc", kind)
        manager.ingest_dictionary(rows)
        manager.save(str(folder/(kind+".gz")))


def predictions(folder):
    rows = store.load_dictionary(str(folder/"dictionary.json"))
    query = store.extract_entry_feature(rows[1], "mfcc")
    model = ann.load_ann_model(str(folder/"ann.gz"))
    x, y = ann.resolve_ann_test_set(model, rows)
    scores = {"ann": model.predict_proba(x).tolist(), "labels": y.tolist(),
              "dtw": store.find_best_match_label(rows, query, "mfcc")}
    for kind in ("discrete", "continuous"):
        bundle = hmm.load_hmm_bundle(str(folder/(kind+".gz")))
        scores[kind] = hmm.query_persisted_hmm(bundle, query)
    for kind in INDEX_TYPES:
        manager = ProximityIndexManager.load(str(folder/(kind+".gz")))
        scores[kind] = manager.query(query, extraction_config=manager.extraction_config)
    return scores


def reference():
    x = signal()
    t, energy = dsp.compute_energy_trajectory(x, 8000)
    frames = dict(times=t, energy=energy, estimate=dsp.kalman_filter_1d(energy),
                  synthesis=dsp.synthesize_lpc_speech(x, 8000),
                  mfcc1=dsp.compute_mfcc(x, 8000), mfcc2=dsp.compute_mfcc(x, 8000, extraction_version=2),
                  bark=dsp.compute_bark_band_energies(x, 8000), lpc=dsp.compute_lpc_features(x, 8000),
                  wavelet=dsp.compute_wavelet_features(x, 8000),
                  spectrum=dsp.compute_spectrogram(x, 8000), cepstrum=dsp.compute_cepstrogram(x, 8000))
    for method in ("energy", "zcr", "energy_zcr", "entropy"):
        frames[method] = np.asarray(dsp.detect_segments(x, 8000, method))
    frames.update(live_reference())
    return frames


def live_reference():
    """Drive the same GUI callback with synthetic chunks in both revisions."""
    from unittest.mock import Mock
    from speech_recognition_app import QApplication, SpeechRecognitionApp

    app = QApplication.instance() or QApplication([])
    window = SpeechRecognitionApp()
    try:
        window.rt_running = True
        window.rt_stream = Mock()
        window.kalman_canvas.draw = Mock()
        for chunk in np.split(np.tile(signal(), 30), [19, 239, 1789, 4067]):
            window.rt_stream.read_chunks.return_value = [chunk]
            window._on_realtime_kalman_tick()
        return {name: np.asarray(getattr(window, name)) for name in (
            "rt_time", "rt_measured", "rt_estimated", "rt_residuals", "rt_pending_samples",
            "rt_kf_var", "rt_kf_state", "rt_frame_index", "rt_energy_scale", "rt_confidence",
        )}
    finally:
        window.close()


class PersistenceTests(unittest.TestCase):
    def test_all_legacy_readers_on_synthetic_data(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"new"
            write_artifacts(folder)
            result = predictions(folder)
            self.assertEqual(result["dtw"], ("0", 0.))
            self.assertEqual(len(result["ann"]), 2)
            for kind in INDEX_TYPES:
                self.assertEqual(result[kind]["matches"][0]["distance"], 0.)
            for kind in ("discrete", "continuous"):
                self.assertEqual(result[kind][0], "0")


def cross_check(previous):
    """Use two isolated interpreters; never accept a path to an existing pickle."""
    probe = Path(__file__).resolve()
    if not (previous/"speech_recognition_app.py").is_file():
        raise ValueError("Expected a trusted baseline checkout")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
                   QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")

        def invoke(tree, operation, folder):
            # -c puts the selected checkout first, not the probe's directory.
            code = "import runpy,sys; runpy.run_path(sys.argv[1], run_name=sys.argv[2])"
            return subprocess.check_output(
                [sys.executable, "-c", code, str(probe), operation, str(folder)], cwd=tree, env=env)

        for name, tree in (("old", previous), ("new", probe.parents[1])):
            invoke(tree, "writer", root/name)
        with np.load(root/"old/dsp.npz") as old, np.load(root/"new/dsp.npz") as new:
            if old.files != new.files or any(not np.array_equal(old[k], new[k]) for k in old.files):
                raise AssertionError("DSP mismatch")
            print(len(old.files), "identical DSP results")
        results = [invoke(tree, "reader", root/name)
                   for tree in (previous, probe.parents[1]) for name in ("old", "new")]
        if len(set(results)) != 1:
            raise AssertionError("Serialized model or query mismatch")
        print("Identical predictions in all four writer/reader combinations")


if __name__ == "writer":
    output = Path(sys.argv[3])
    write_artifacts(output)
    np.savez(output/"dsp.npz", **reference())
elif __name__ == "reader":
    print(json.dumps(predictions(Path(sys.argv[3])), sort_keys=True, allow_nan=False))
elif __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Trusted original checkout; will execute its code")
    cross_check(parser.parse_args().baseline.resolve())
