"""Stage 4.3.6: rescore only the windows allowed by frozen B."""
import numpy as np

from .uno_adaptive import best
from .uno_b_trace import reconstruct
from .vowel_space import FRAME, HOP

METHODS = ("B", "B1", "B2", "B3")


def scores(energy, trace):
    """Rows follow the eligible centers in time order, not all grid positions."""
    mask = trace.eligible
    if not mask.any():
        return {m: np.empty(0) for m in METHODS}
    e = np.lib.stride_tricks.sliding_window_view(energy, 5)[mask]
    p = trace.frame_periodicity[mask]
    priority = trace.priority[mask]
    root = np.sqrt(e)
    transforms = {"B": e, "B1": root, "B2": np.sqrt(root),
                  "B3": np.log1p(e / (.01 * energy.max()))}
    result = {m: (f*p).mean(axis=1)*priority for m, f in transforms.items()}
    if not np.array_equal(result["B"], trace.scores[mask]):
        raise ValueError("Frozen scores differ on the eligible grid")
    return result


def compare(x, frozen_b):
    """Return the shared trace and decisions before any annotation is read."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples at 8 kHz")
    if len(x) < FRAME + 4*HOP:
        if frozen_b is not None:
            raise ValueError("Unexpected decision on short audio")
        return None, dict.fromkeys(METHODS)
    trace = reconstruct(x, frozen_b)
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    energy = ((frames - frames.mean(axis=1, keepdims=True))**2).mean(axis=1)
    starts = trace.centers[trace.eligible] - 35
    decisions = {m: best(starts, 70, values) for m, values in scores(energy, trace).items()}
    if decisions["B"] != frozen_b:
        raise ValueError("Frozen B decision changed")
    return trace, decisions
