"""Versioned feature-extraction contracts shared by persisted recognizers."""

from __future__ import annotations

from numbers import Real
from typing import Dict, List, Optional, Tuple

import numpy as np

from speech_processing.data.records import extract_entry_feature
from speech_processing.dsp.defaults import (
    BARK_BAND_LIMITS_HZ, DEFAULT_FS, DEFAULT_FRAME_MS, DEFAULT_HOP_MS,
    DEFAULT_PRE_EMPHASIS, DEFAULT_MEL_FILTERS, DEFAULT_MEL_FMIN_HZ,
    DEFAULT_MEL_FMAX_HZ, DEFAULT_LPC_ORDER, DEFAULT_WAVELET_MIN_SCALE,
    DEFAULT_WAVELET_MAX_SCALE,
)
from speech_processing.dsp.features import (
    compute_mfcc, compute_bark_band_energies,
    compute_lpc_features, compute_wavelet_features, validate_mel_filterbank,
)


FEATURE_TYPES = ("mfcc", "bark", "lpc", "wavelet")


def default_extraction_config(feature_type: str, feature_dim: Optional[int] = None) -> Dict:
    """Documented fallback, with observable feature counts inferred from the matrix."""
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Unsupported feature type: {feature_type}")
    config = {
        "version": 1, "feature_type": feature_type, "sampling_rate_hz": DEFAULT_FS,
        "frame_ms": DEFAULT_FRAME_MS, "hop_ms": DEFAULT_HOP_MS,
        "pre_emphasis": DEFAULT_PRE_EMPHASIS, "window": "hamming",
    }
    if feature_type == "mfcc":
        count = DEFAULT_MEL_FILTERS if feature_dim is None else feature_dim
        config.update(num_filters=max(DEFAULT_MEL_FILTERS, count), num_coefficients=count,
                      fmin_hz=DEFAULT_MEL_FMIN_HZ, fmax_hz=DEFAULT_MEL_FMAX_HZ,
                      n_fft=int(DEFAULT_FS * DEFAULT_FRAME_MS / 1000))
    elif feature_type == "bark":
        config["num_bands"] = len(BARK_BAND_LIMITS_HZ)
    elif feature_type == "lpc":
        config["order"] = DEFAULT_LPC_ORDER if feature_dim is None else feature_dim
    else:
        config.update(min_scale=DEFAULT_WAVELET_MIN_SCALE,
                      max_scale=DEFAULT_WAVELET_MAX_SCALE if feature_dim is None
                      else DEFAULT_WAVELET_MIN_SCALE + feature_dim - 1)
    return config


def extraction_feature_dim(config: Dict) -> int:
    feature = config["feature_type"]
    if feature == "mfcc":
        return config["num_coefficients"]
    if feature == "bark":
        return config["num_bands"]
    if feature == "lpc":
        return config["order"]
    return config["max_scale"] - config["min_scale"] + 1


def validate_extraction_config(
    config: Dict, feature_type: Optional[str] = None, feature_dim: Optional[int] = None,
) -> Dict:
    """Validate and normalize only parameters the current DSP implementation supports."""
    if not isinstance(config, dict):
        raise ValueError("Extraction configuration must be an object")
    feature = config.get("feature_type")
    if feature not in FEATURE_TYPES or (feature_type is not None and feature != feature_type):
        raise ValueError("Extraction configuration feature type does not match the model")
    if set(config) != set(default_extraction_config(feature)):
        raise ValueError("Extraction configuration has missing or unsupported fields")
    result = dict(config)
    integer_keys = {"version", "sampling_rate_hz", "num_filters", "num_coefficients", "n_fft",
                    "num_bands", "order", "min_scale", "max_scale"}
    for key in set(result) - {"feature_type", "window"}:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Invalid extraction setting: {key}")
        try:
            finite = np.isfinite(float(value))
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Invalid extraction setting: {key}") from error
        if not finite:
            raise ValueError(f"Invalid extraction setting: {key}")
        if key in integer_keys and (value != int(value) or value < 1):
            raise ValueError(f"Extraction setting {key} must be a positive integer")
        result[key] = int(value) if key in integer_keys else float(value)
    if (result["version"] not in ((1, 2) if feature == "mfcc" else (1,))
            or result["window"] != "hamming"):
        raise ValueError("Unsupported extraction version or window")
    fs = result["sampling_rate_hz"]
    try:
        frame_size = int(fs * result["frame_ms"] / 1000)
        hop_size = int(fs * result["hop_ms"] / 1000)
    except (ValueError, OverflowError) as error:
        raise ValueError("Extraction frame and hop must produce valid sample counts") from error
    if result["frame_ms"] <= 0 or result["hop_ms"] <= 0 or frame_size < 2 or hop_size < 1:
        raise ValueError("Extraction frame and hop must produce valid sample counts")
    if not 0 <= result["pre_emphasis"] <= 1:
        raise ValueError("Extraction pre-emphasis must be between 0 and 1")
    if feature == "mfcc":
        if result["num_coefficients"] > result["num_filters"] or result["n_fft"] < frame_size:
            raise ValueError("MFCC coefficients exceed filters or FFT is shorter than the frame")
        validate_mel_filterbank(
            result["num_filters"], result["n_fft"], fs, result["fmin_hz"], result["fmax_hz"],
        )
    elif feature == "bark" and result["num_bands"] != len(BARK_BAND_LIMITS_HZ):
        raise ValueError("Only the implemented 16 fixed Bark bands are supported")
    elif feature == "lpc" and result["order"] >= frame_size:
        raise ValueError("LPC order must be smaller than the frame length in samples")
    elif feature == "wavelet" and result["max_scale"] < result["min_scale"]:
        raise ValueError("Wavelet maximum scale must not be below the minimum")
    if feature_dim is not None and extraction_feature_dim(result) != feature_dim:
        raise ValueError("Feature matrix dimensions disagree with extraction metadata")
    return result


def entry_extraction_config(entry: Dict, feature_type: str, feature_dim: int) -> Tuple[Dict, Tuple[str, ...]]:
    """Recover known settings; explicitly identify assumptions for incomplete legacy entries."""
    config = default_extraction_config(feature_type, feature_dim)
    assumed = []
    config["version"] = entry.get("extraction_version", 1)
    for key in ("sampling_rate_hz", "frame_ms", "hop_ms", "pre_emphasis", "window"):
        if key in entry:
            config[key] = entry[key]
        else:
            assumed.append(key)
    field = {"mfcc": "mfcc", "bark": "bark_energies", "lpc": "lpc", "wavelet": "wavelet"}[feature_type]
    metadata = entry.get(field)
    metadata = metadata if isinstance(metadata, dict) else {}
    if feature_type == "mfcc":
        for key in ("num_filters", "fmin_hz", "fmax_hz"):
            if key in metadata:
                config[key] = metadata[key]
            else:
                assumed.append(key)
        config["num_coefficients"] = metadata.get("num_coefficients", feature_dim)
        # Omitted n_fft means the existing extractor's frame-sized FFT, not an unknown default.
        try:
            frame_size = int(config["sampling_rate_hz"] * config["frame_ms"] / 1000)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Invalid sampling rate or frame length in dictionary metadata") from error
        config["n_fft"] = metadata.get("n_fft", frame_size)
    elif feature_type == "bark":
        config["num_bands"] = metadata.get("num_bands", feature_dim)
    elif feature_type == "lpc":
        config["order"] = metadata.get("order", feature_dim)
    else:
        if "min_scale" not in metadata:
            assumed.append("min_scale")
        config["min_scale"] = metadata.get("min_scale", DEFAULT_WAVELET_MIN_SCALE)
        try:
            config["max_scale"] = metadata.get("max_scale", config["min_scale"] + feature_dim - 1)
        except TypeError as error:
            raise ValueError("Invalid wavelet scale metadata") from error
    return validate_extraction_config(config, feature_type, feature_dim), tuple(sorted(assumed))


def collect_feature_records(dictionary: List[Dict], feature_type: str) -> Tuple[List[Tuple[Dict, np.ndarray]], Optional[Dict], Tuple[str, ...]]:
    """Reject mixed profiles instead of silently mixing incompatible training inputs."""
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Unsupported feature type: {feature_type}")
    records, profile, assumed = [], None, set()
    for entry in dictionary:
        if entry.get("feature_type", "mfcc") != feature_type or not entry.get("label"):
            continue
        if not isinstance(entry["label"], str):
            raise ValueError("Dictionary labels must be strings")
        matrix = extract_entry_feature(entry, feature_type)
        if matrix.ndim != 2 or matrix.size == 0:
            continue
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Dictionary features must be finite")
        config, missing = entry_extraction_config(entry, feature_type, matrix.shape[1])
        if profile is not None and config != profile:
            differences = ", ".join(key for key in profile if profile[key] != config[key])
            raise ValueError(f"Incompatible {feature_type} extraction settings: {differences}. Use a separate compatible dictionary.")
        records.append((entry, matrix))
        profile = config
        assumed.update(missing)
    return records, profile, tuple(sorted(assumed))


def extract_with_config(samples: np.ndarray, sampling_rate_hz: int, config: Dict) -> np.ndarray:
    """Use saved DSP settings; never reinterpret recordings at another sampling rate."""
    config = validate_extraction_config(config)
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise ValueError("Query audio must be a finite one-dimensional signal")
    if sampling_rate_hz != config["sampling_rate_hz"]:
        raise ValueError(f"Recording is {sampling_rate_hz} Hz; model requires {config['sampling_rate_hz']} Hz. Record at that rate or regenerate dictionary features at your recording rate and retrain.")
    common = {key: config[key] for key in ("frame_ms", "hop_ms", "pre_emphasis")}
    feature = config["feature_type"]
    if feature == "mfcc":
        matrix = compute_mfcc(samples, sampling_rate_hz, num_filters=config["num_filters"],
                              num_ceps=config["num_coefficients"], n_fft=config["n_fft"],
                              fmin=config["fmin_hz"], fmax=config["fmax_hz"],
                              extraction_version=config["version"], **common)
    elif feature == "bark":
        matrix = compute_bark_band_energies(samples, sampling_rate_hz, **common)
    elif feature == "lpc":
        matrix = compute_lpc_features(samples, sampling_rate_hz, order=config["order"], **common)
    else:
        matrix = compute_wavelet_features(samples, sampling_rate_hz, min_scale=config["min_scale"],
                                          max_scale=config["max_scale"], **common)
    if matrix.ndim != 2 or matrix.shape[1] != extraction_feature_dim(config):
        raise ValueError("Query feature dimensions do not match the model extraction configuration")
    return matrix


def format_extraction_config(config: Optional[Dict], assumptions: Tuple[str, ...] = ()) -> str:
    if config is None:
        return "Legacy model: extraction settings unknown. Confirmation required before using current DSP settings."
    config = validate_extraction_config(config)
    text = (f"Model DSP: {config['feature_type']}, {config['sampling_rate_hz']} Hz, "
            f"frame={config['frame_ms']:g} ms, hop={config['hop_ms']:g} ms, "
            f"pre-emphasis={config['pre_emphasis']:g}, window={config['window']}")
    feature = config["feature_type"]
    if feature == "mfcc":
        text += (f", MFCC v{config['version']}, filters={config['num_filters']}, coefficients={config['num_coefficients']}, "
                 f"band={config['fmin_hz']:g}-{config['fmax_hz']:g} Hz, FFT={config['n_fft']}")
    elif feature == "lpc":
        text += f", order={config['order']}"
    elif feature == "wavelet":
        text += f", scales={config['min_scale']}-{config['max_scale']}"
    else:
        text += f", bands={config['num_bands']}"
    if assumptions:
        text += ". Assumed legacy fields: " + ", ".join(assumptions)
    return text
