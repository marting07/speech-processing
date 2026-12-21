"""6.6: offline complex Kalman filtering of a single noisy speech channel."""
from dataclasses import dataclass

import numpy as np

from . import spectral_subtraction as ss, transforms as tr

MEMORY = .7


@dataclass(frozen=True)
class Estimate:
    samples: np.ndarray
    gain: np.ndarray  # innovation weight, not an amplitude mask
    variance: np.ndarray
    max_covariance_error: float


def _variances(mix, calibration):
    centers = np.arange(len(calibration.bins))*ss.HOP
    full = (centers >= ss.FRAME//2) & (centers+ss.FRAME//2 <= calibration.length)
    r = np.mean(abs(calibration.bins[full, :ss.BINS])**2, axis=0)
    power = abs(mix.bins[:, :ss.BINS])**2
    adjacent = np.pad(power, ((1, 1), (0, 0)), mode="edge")
    local = (adjacent[:-2]+2*power+adjacent[2:])/4
    return np.maximum(local-r, 0.), r


def _riccati(speech, noise):
    gain = np.empty_like(speech, dtype=float)
    variance = np.empty_like(gain)
    predicted = speech[0]
    largest = 0.
    for t, power in enumerate(speech):
        if t:
            predicted = MEMORY**2*variance[t-1] + (1-MEMORY**2)*power
        k = np.divide(predicted, predicted+noise, out=np.ones_like(noise, dtype=float),
                      where=noise > 0)
        gain[t] = k
        # Scalar Joseph update; compare against the reduced covariance identity.
        variance[t] = (1-k)**2*predicted + k**2*noise
        largest = max(largest, np.max(abs(variance[t]-(1-k)*predicted)))
    if (not np.isfinite(variance).all() or np.any(variance < 0)
            or not np.all((0 <= gain) & (gain <= 1)) or largest > 1e-8):
        raise ArithmeticError("Invalid Kalman covariance or innovation weight.")
    return gain, variance, float(largest)


def _filter_bins(observed, gain):
    # The STFT origin advances by one hop between frames.
    transition = MEMORY*np.exp(2j*np.pi*np.arange(ss.BINS)*ss.HOP/ss.FRAME)
    transition[[0, -1]] = MEMORY, MEMORY*(-1)**ss.HOP
    state = np.zeros(ss.BINS, complex)
    estimates = np.empty_like(observed, dtype=complex)
    for t, k in enumerate(gain):
        predicted = transition*state
        state = (1-k)*predicted + k*observed[t]
        estimates[t] = state
    estimates[:, [0, -1]] = estimates[:, [0, -1]].real
    return estimates


def _synthesize(spec, gain):
    bins = _filter_bins(spec.bins[:, :ss.BINS], gain)
    full = np.concatenate((bins, bins[:, -2:0:-1].conj()), axis=1)
    return tr.istft(tr.Spectrum(full, spec.weights, ss.HOP, spec.length))


def replay(samples, gain):
    """Diagnostic only: keep the mixture's gains, restart the complex state."""
    spec = ss._analyze(samples, 1)
    k = np.asarray(gain)
    if (k.shape != (len(spec.bins), ss.BINS) or k.dtype.kind not in "iuf"
            or not np.all((0 <= k) & (k <= 1))):
        raise ValueError("Invalid Kalman weights or frame count.")
    return _synthesize(spec, k)


def enhance(mixture, calibration):
    """Only mixture and independent noise calibration, both mono at 8 kHz."""
    spec = ss._analyze(mixture, 1)
    background = ss._analyze(calibration, 400)
    gain, variance, error = _riccati(*_variances(spec, background))
    return Estimate(_synthesize(spec, gain), gain, variance, error)
