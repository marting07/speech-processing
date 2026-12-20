"""IV.1: read-only inventory and synthetic comparisons. Run as a module."""
import ast
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import fftpack

from signal_lab import formants, lpc_synthesis, transforms
from speech_processing.data.dataset import _resample_if_needed
from speech_processing.dsp import features
from speech_processing.dsp.preprocessing import apply_pre_emphasis
from speech_processing.synthesis.lpc import synthesize_lpc_speech
from speech_processing.tracking import kalman

ROOT = Path(__file__).resolve().parents[1]


def inventory(package):
    """Compare statement trees, not names, signatures or leading docstrings."""
    paths = sorted((ROOT / package).rglob("*.py"))
    bodies = defaultdict(list)
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            if body:
                key = tuple(ast.dump(statement) for statement in body)
                bodies[key].append(f"{path.relative_to(ROOT)}:{node.name}")
    return {"files": len(paths), "functions": sum(map(len, bodies.values()))}, bodies


def source_overlap():
    app, left = inventory("speech_processing")
    lab, right = inventory("signal_lab")
    matches = [{"app": left[key], "lab": right[key]} for key in sorted(left.keys() & right.keys())]
    return {"speech_processing": app, "signal_lab": lab, "matching_bodies": matches}


def max_delta(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("A comparison requires finite arrays of identical shape")
    return float(np.max(np.abs(a - b)))


def probes():
    fs, size, hop = 8000, 240, 80
    t = np.arange(1003) / fs
    x = .5*np.cos(2*np.pi*217*t) + .2*np.sin(2*np.pi*931*t)
    emphasized = apply_pre_emphasis(x, .97)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, size)[::hop]
    legacy = transforms.window("Legacy v1", size)
    symmetric = transforms.window("Hamming", size)
    app_bank = features.compute_mel_filterbank(15, size, fs, 80, 4000)
    lab_bank = transforms.mel_bank(size, fs, 15, 80, 4000)

    # Change only the window/transform implementation; keep the recognizer's
    # frame grid, bin weights, log floor policy and output dimensions fixed.
    def cepstra(window, bank):
        bins = transforms.fft(frames*window)[:, :size//2+1]
        mel = (np.abs(bins)**2 / size) @ bank.T
        return transforms.dct(np.log(np.where(mel == 0, 1e-12, mel)))

    v2 = cepstra(symmetric, app_bank)
    frame = frames[0]*legacy
    lags = np.correlate(frame, frame, "full")[size-1:size+12]
    # Compare monic denominators after correcting the predictor sign.
    denominator = np.r_[1., -features._levinson_durbin(lags, 12)]
    formant_a, _ = formants.lpc(frame, 12)
    _, lab_a = lpc_synthesis._estimate(frame, 12)
    # Reinterpret the same samples at 16 kHz. Match dtype before both resamplers.
    high_rate = x.astype(np.float32)
    _, offline = kalman.compute_energy_trajectory(x, fs)
    live = kalman.LiveEnergyTracker()
    live.process([x], fs, size, hop, .97, 1e-4, 1e-2)
    measured = np.asarray(live.measured)
    replay = kalman.kalman_filter_1d(measured, init_state=0.)
    return {
        "max_abs": {
            "emphasis": max_delta(emphasized, lpc_synthesis._emphasize(x, .97)),
            "legacy_window": max_delta(features._frame_signal(np.ones(size), fs, 30, 10, 0)[0][0], legacy),
            "v1_vs_v2_window": max_delta(legacy, symmetric),
            "fft": max_delta(np.fft.rfft(frame), transforms.fft(frame)[:size//2+1]),
            "dct": max_delta(fftpack.dct(frame[:15], norm="ortho"), transforms.dct(frame[:15])),
            "mfcc_v1_aligned": max_delta(features.compute_mfcc(x, fs, extraction_version=1),
                                         cepstra(legacy, app_bank)),
            "mfcc_v2_aligned": max_delta(features.compute_mfcc(x, fs, extraction_version=2), v2),
            "mel_weights": max_delta(app_bank, lab_bank),
            "mfcc_v2_change_bank_only": max_delta(v2, cepstra(symmetric, lab_bank)),
            "lpc_vs_formant": max_delta(denominator, formant_a),
            "lpc_vs_synthesis": max_delta(denominator, np.r_[1., lab_a]),
            "resample_16k_to_8k": max_delta(_resample_if_needed(high_rate, 16000, fs),
                                            formants.analysis_audio(high_rate, 16000)),
            "kalman_same_measurements": max_delta(replay, np.asarray(live.estimated)),
            "energy_offline_vs_live": max_delta(offline, measured),
        },
        "stft_frames_app_lab": [len(features.compute_spectrogram(x, fs)),
                                len(transforms.stft(emphasized, legacy, hop).bins)],
        "lpc_samples_app_lab": [len(synthesize_lpc_speech(x, fs)),
                                len(lpc_synthesis.reconstruct(lpc_synthesis.analyze(x, fs)))],
    }


if __name__ == "__main__":
    print(json.dumps({"inventory": source_overlap(), "synthetic": probes()}, indent=2, allow_nan=False))
