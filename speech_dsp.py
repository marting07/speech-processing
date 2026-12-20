"""Historical DSP surface. New consumers should import the owning module."""
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
from scipy import signal, fftpack

from speech_processing.data.records import extract_entry_mfcc, matrix_to_indexed_rows
from speech_processing.dsp.defaults import (
    BARK_BAND_LIMITS_HZ, DEFAULT_FS, DEFAULT_FRAME_MS, DEFAULT_HOP_MS,
    DEFAULT_MEL_FILTERS, DEFAULT_MEL_FMIN_HZ, DEFAULT_MEL_FMAX_HZ, DEFAULT_PRE_EMPHASIS,
    DEFAULT_LPC_ORDER, DEFAULT_WAVELET_MIN_SCALE, DEFAULT_WAVELET_MAX_SCALE,
)
from speech_processing.dsp.features import (
    compute_bark_band_energies, compute_cepstrogram, compute_lpc_features,
    compute_mel_filterbank, compute_mfcc, compute_spectrogram, compute_wavelet_features,
    validate_mel_filterbank, _frame_signal, _levinson_durbin, _validated_mel_bins,
)
from speech_processing.dsp.preprocessing import apply_pre_emphasis, compute_short_time_energy
from speech_processing.dsp.segmentation import (
    ADAPTIVE_NOISE_STD_FACTOR, NOISE_HEAD_FRACTION, NOISE_LOWEST_FRACTION,
    ZCR_ENERGY_FLOOR_STD_FACTOR, HYSTERESIS_MARGIN, HANGOVER_MS, SMOOTH_MS,
    MIN_RUN_MS, DIGITAL_CLICK_MAX_MS, ONSET_PREROLL_MS, FRICATIVE_BAND_LOW_HZ,
    POST_MERGE_GAP_MS, POST_MIN_SEGMENT_MS,
    compute_zero_crossing_rate, compute_spectral_entropy, compute_high_band_energy_ratio,
    detect_segments, detect_segments_energy, detect_segments_zcr, detect_segments_energy_zcr,
    detect_segments_entropy, _moving_average, _feature_noise_stats, _adaptive_threshold,
    _hysteresis_mask, _feature_hysteresis_mask, _mask_to_segments, _postprocess_segments,
    _has_segmentable_audio,
)
from speech_processing.recognition.dtw import dtw_distance, dtw_distance_with_path
from speech_processing.synthesis.lpc import synthesize_lpc_speech
from speech_processing.tracking.kalman import compute_energy_trajectory, kalman_filter_1d
