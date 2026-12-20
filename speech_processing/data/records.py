"""Dictionary row construction and legacy feature schemas."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Literal, Optional

import numpy as np

from ..dsp.defaults import (
    DEFAULT_FRAME_MS,
    DEFAULT_HOP_MS,
    DEFAULT_MEL_FILTERS,
    DEFAULT_MEL_FMAX_HZ,
    DEFAULT_MEL_FMIN_HZ,
    DEFAULT_PRE_EMPHASIS,
    DEFAULT_LPC_ORDER,
    DEFAULT_WAVELET_MIN_SCALE,
    DEFAULT_WAVELET_MAX_SCALE,
)


def matrix_to_indexed_rows(matrix: np.ndarray, value_key: str) -> List[Dict[str, Any]]:
    """Serialize a 2-D feature matrix to dictionary row format."""
    rows = []
    for idx, row in enumerate(matrix.tolist(), start=1):
        rows.append({"frame_index": idx, value_key: row})
    return rows


def extract_entry_mfcc(entry: Dict[str, Any]) -> np.ndarray:
    """Extract MFCC matrix from either legacy or updated dictionary schema."""
    mfcc_field = entry.get("mfcc")
    if isinstance(mfcc_field, list):
        return np.array(mfcc_field, dtype=float)
    if isinstance(mfcc_field, dict):
        rows = mfcc_field.get("frames", [])
        matrix = [row.get("coefficients", []) for row in rows if isinstance(row, dict)]
        return np.array(matrix, dtype=float)
    return np.empty((0, 0), dtype=float)


def build_entry(
    *,
    label: str,
    fs: int,
    segment_seconds: Tuple[float, float],
    spectrogram: np.ndarray,
    feature_type: Literal["mfcc", "bark", "lpc", "wavelet"],
    feature_matrix: np.ndarray,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    mel_filters: int = DEFAULT_MEL_FILTERS,
    mel_coefficients: Optional[int] = None,
    mfcc_n_fft: Optional[int] = None,
    mel_fmin_hz: float = DEFAULT_MEL_FMIN_HZ,
    mel_fmax_hz: float = DEFAULT_MEL_FMAX_HZ,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
    lpc_order: int = DEFAULT_LPC_ORDER,
    wavelet_min_scale: int = DEFAULT_WAVELET_MIN_SCALE,
    wavelet_max_scale: int = DEFAULT_WAVELET_MAX_SCALE,
) -> Dict[str, Any]:
    """Build one dictionary entry using the current JSON schema."""
    entry = {
        "schema_version": "2.0",
        "label": label,
        "feature_type": feature_type,
        "sampling_rate_hz": fs,
        "frame_ms": frame_ms,
        "hop_ms": hop_ms,
        "window": "hamming",
        "pre_emphasis": pre_emphasis,
        "segment_seconds": [segment_seconds[0], segment_seconds[1]],
        "spectrogram": {
            "num_frames": int(spectrogram.shape[0]),
            "num_bins": int(spectrogram.shape[1]) if spectrogram.size > 0 else 0,
            "matrix": spectrogram.tolist(),
        },
    }
    if feature_type == "mfcc":
        entry["mfcc"] = {
            "num_filters": mel_filters,
            "num_coefficients": int(feature_matrix.shape[1]) if mel_coefficients is None else int(mel_coefficients),
            "n_fft": int(fs * frame_ms / 1000) if mfcc_n_fft is None else int(mfcc_n_fft),
            "fmin_hz": mel_fmin_hz,
            "fmax_hz": mel_fmax_hz,
            "num_frames": int(feature_matrix.shape[0]),
            "frames": matrix_to_indexed_rows(feature_matrix, "coefficients"),
        }
    elif feature_type == "bark":
        entry["bark_energies"] = {
            "num_bands": 16,
            "num_frames": int(feature_matrix.shape[0]),
            "frames": matrix_to_indexed_rows(feature_matrix, "band_energies"),
        }
    elif feature_type == "lpc":
        entry["lpc"] = {
            "order": int(lpc_order),
            "num_frames": int(feature_matrix.shape[0]),
            "frames": matrix_to_indexed_rows(feature_matrix, "coefficients"),
        }
    else:
        entry["wavelet"] = {
            "min_scale": int(wavelet_min_scale),
            "max_scale": int(wavelet_max_scale),
            "num_frames": int(feature_matrix.shape[0]),
            "frames": matrix_to_indexed_rows(feature_matrix, "scale_energies"),
        }
    return entry


def extract_entry_bark(entry: Dict[str, Any]) -> np.ndarray:
    """Extract Bark-band matrix from dictionary schema."""
    bark_field = entry.get("bark_energies")
    if not isinstance(bark_field, dict):
        return np.empty((0, 0), dtype=float)
    rows = bark_field.get("frames", [])
    matrix = [row.get("band_energies", []) for row in rows if isinstance(row, dict)]
    return np.array(matrix, dtype=float)


def extract_entry_lpc(entry: Dict[str, Any]) -> np.ndarray:
    """Extract LPC matrix from dictionary schema."""
    field = entry.get("lpc")
    if not isinstance(field, dict):
        return np.empty((0, 0), dtype=float)
    rows = field.get("frames", [])
    matrix = [row.get("coefficients", []) for row in rows if isinstance(row, dict)]
    return np.array(matrix, dtype=float)


def extract_entry_wavelet(entry: Dict[str, Any]) -> np.ndarray:
    """Extract wavelet feature matrix from dictionary schema."""
    field = entry.get("wavelet")
    if not isinstance(field, dict):
        return np.empty((0, 0), dtype=float)
    rows = field.get("frames", [])
    matrix = [row.get("scale_energies", []) for row in rows if isinstance(row, dict)]
    return np.array(matrix, dtype=float)


def extract_entry_feature(
    entry: Dict[str, Any],
    feature_type: Literal["mfcc", "bark", "lpc", "wavelet"],
) -> np.ndarray:
    """Extract selected feature matrix from an entry."""
    if feature_type == "mfcc":
        return extract_entry_mfcc(entry)
    if feature_type == "bark":
        return extract_entry_bark(entry)
    if feature_type == "lpc":
        return extract_entry_lpc(entry)
    return extract_entry_wavelet(entry)


def group_feature_sequences_by_label(
    dictionary: List[Dict[str, Any]],
    feature_type: Literal["mfcc", "bark", "lpc", "wavelet"],
) -> Dict[str, List[np.ndarray]]:
    """Group feature matrices by label for model-based training."""
    grouped: Dict[str, List[np.ndarray]] = {}
    for entry in dictionary:
        if entry.get("feature_type", "mfcc") != feature_type:
            continue
        label = entry.get("label")
        if not label:
            continue
        mat = extract_entry_feature(entry, feature_type)
        if mat.size == 0 or mat.ndim != 2:
            continue
        grouped.setdefault(label, []).append(mat.astype(float))
    return grouped
