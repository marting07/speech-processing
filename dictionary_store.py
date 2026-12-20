"""Legacy dictionary API. Persistence, record schemas and matching are separate."""
from typing import Any, Callable, Dict, List, Optional, Tuple, Literal
import numpy as np

from speech_processing.data.dictionary import (
    DictionaryCorruptionError, append_entry, load_dictionary, save_dictionary,
    _validate_entries, _write_dictionary_atomically, json, os, re, stat, tempfile,
)
from speech_processing.data.records import (
    build_entry, extract_entry_bark, extract_entry_feature, extract_entry_lpc,
    extract_entry_mfcc, extract_entry_wavelet, group_feature_sequences_by_label,
    matrix_to_indexed_rows,
)
from speech_processing.dsp.defaults import (
    DEFAULT_FRAME_MS, DEFAULT_HOP_MS, DEFAULT_MEL_FILTERS, DEFAULT_MEL_FMAX_HZ,
    DEFAULT_MEL_FMIN_HZ, DEFAULT_PRE_EMPHASIS, DEFAULT_LPC_ORDER,
    DEFAULT_WAVELET_MIN_SCALE, DEFAULT_WAVELET_MAX_SCALE,
)
from speech_processing.recognition.dtw import dtw_distance
from speech_processing.recognition.templates import find_best_match_label
