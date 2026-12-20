"""Pre-emphasis and energy primitives."""
import numpy as np

from .defaults import DEFAULT_PRE_EMPHASIS


def apply_pre_emphasis(signal_samples: np.ndarray, coeff: float = DEFAULT_PRE_EMPHASIS) -> np.ndarray:
    """Apply first-order pre-emphasis filter y[n]=x[n]-a*x[n-1]."""
    if signal_samples.size == 0:
        return signal_samples.astype(float)
    x = signal_samples.astype(float)
    if coeff <= 0.0:
        return x
    return np.append(x[0], x[1:] - coeff * x[:-1])


def compute_short_time_energy(
    signal_samples: np.ndarray, frame_size: int, hop_size: int
) -> np.ndarray:
    """Compute the short-time energy of a 1-D signal."""
    num_frames = 1 + (len(signal_samples) - frame_size) // hop_size
    energy = np.empty(num_frames)
    for i in range(num_frames):
        start = i * hop_size
        frame = signal_samples[start : start + frame_size]
        energy[i] = np.sum(frame.astype(float) ** 2)
    return energy
