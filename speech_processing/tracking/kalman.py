"""Energy tracking without Qt or microphone access."""
from typing import Tuple

import numpy as np

from ..dsp.defaults import DEFAULT_FRAME_MS, DEFAULT_HOP_MS, DEFAULT_PRE_EMPHASIS
from ..dsp.preprocessing import apply_pre_emphasis, compute_short_time_energy


def compute_energy_trajectory(
    signal_samples: np.ndarray,
    fs: int,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized short-time energy trajectory and time axis."""
    frame_size = int(fs * frame_ms / 1000)
    hop_size = int(fs * hop_ms / 1000)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    if emphasized.size < frame_size:
        return np.array([]), np.array([])
    energy = compute_short_time_energy(emphasized, frame_size, hop_size)
    energy = energy / (np.max(energy) + 1e-12)
    times = (np.arange(len(energy)) * hop_size + frame_size / 2) / fs
    return times, energy


def _step(x, p, z, q, r):
    p = p + q
    k = p / (p + r)
    innovation = z - x
    return x + k * innovation, (1.0 - k) * p, innovation


def kalman_filter_1d(
    measurements: np.ndarray,
    process_var: float = 1e-4,
    measurement_var: float = 1e-2,
    init_state: float = None,
    init_var: float = 1.0,
) -> np.ndarray:
    """Apply scalar Kalman filter to a 1-D measurement sequence."""
    if measurements.size == 0:
        return np.array([])
    q = max(process_var, 1e-12)
    r = max(measurement_var, 1e-12)
    x = float(measurements[0] if init_state is None else init_state)
    p = max(init_var, 1e-12)
    out = np.zeros_like(measurements, dtype=float)
    for i, z in enumerate(measurements):
        x, p, _ = _step(x, p, float(z), q, r)
        out[i] = x
    return out


class LiveEnergyTracker:
    """Keep frame-local emphasis and running peak normalization of the live mode."""

    def __init__(self):
        self.pending = np.array([], dtype=np.float32)
        self.time = []
        self.measured = []
        self.estimated = []
        self.residuals = []
        self.confidence = 0.0
        self.frame_index = 0
        self.energy_scale = 1e-12
        self.kf_state = 0.0
        self.kf_var = 1.0

    def process(self, chunks, fs, frame_size, hop_size, pre_emphasis, q, r):
        """Consume arbitrary chunks. Return whether the plot has new points."""
        if not chunks:
            return False
        if fs <= 0 or frame_size < 1 or hop_size < 1:
            raise ValueError("Invalid tracking frame or sample rate")
        self.pending = np.concatenate([self.pending, *chunks]).astype(np.float32)
        previous = self.frame_index
        while self.pending.size >= frame_size:
            frame = self.pending[:frame_size]
            self.pending = self.pending[hop_size:]
            energy = float(np.mean(apply_pre_emphasis(frame, pre_emphasis) ** 2))
            self.energy_scale = max(self.energy_scale, energy)
            z = energy / (self.energy_scale + 1e-12)
            self.kf_state, self.kf_var, innovation = _step(self.kf_state, self.kf_var, z, q, r)
            self.time.append((self.frame_index * hop_size + frame_size / 2) / fs)
            self.frame_index += 1
            self.measured.append(z)
            self.estimated.append(self.kf_state)
            self.residuals.append(innovation)

        if previous == self.frame_index:
            return False
        for series in (self.time, self.measured, self.estimated, self.residuals):
            del series[:-800]
        # Historical display metric: rolling innovation stability, not probability.
        if len(self.residuals) >= 8:
            spread = float(np.std(self.residuals[-120:]))
            self.confidence = float(np.clip(100.0 * (1.0 - spread), 0.0, 100.0))
        return True
