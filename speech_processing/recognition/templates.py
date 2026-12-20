"""Direct DTW search over dictionary records."""
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from ..data.records import extract_entry_feature
from .dtw import dtw_distance


def find_best_match_label(
    dictionary: List[Dict[str, Any]],
    query_features: np.ndarray,
    feature_type: Literal["mfcc", "bark", "lpc", "wavelet"],
) -> Tuple[Optional[str], Optional[float]]:
    """Find closest dictionary label for query features using DTW."""
    best_label: Optional[str] = None
    best_distance: Optional[float] = None
    for entry in dictionary:
        entry_feature_type = entry.get("feature_type", "mfcc")
        if entry_feature_type != feature_type:
            continue
        try:
            entry_features = extract_entry_feature(entry, feature_type)
            if entry_features.ndim != 2 or not entry_features.size or not np.isfinite(entry_features).all():
                continue
            distance = dtw_distance(query_features, entry_features)
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(distance):
            continue
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_label = entry.get("label")
    return best_label, best_distance
