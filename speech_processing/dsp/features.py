"""Spectral, cepstral, LPC and wavelet features; retain both MFCC profiles."""
from typing import Optional, Tuple

import numpy as np
from scipy import signal, fftpack

from .defaults import (
    BARK_BAND_LIMITS_HZ, DEFAULT_FRAME_MS, DEFAULT_HOP_MS, DEFAULT_LPC_ORDER,
    DEFAULT_MEL_FILTERS, DEFAULT_MEL_FMAX_HZ, DEFAULT_MEL_FMIN_HZ,
    DEFAULT_PRE_EMPHASIS, DEFAULT_WAVELET_MAX_SCALE, DEFAULT_WAVELET_MIN_SCALE,
)
from .preprocessing import apply_pre_emphasis


def _validated_mel_bins(
    n_filters: int, n_fft: int, fs: int, fmin: float, fmax: Optional[float]
) -> np.ndarray:
    """Return the existing quantized edges only if every triangle has support."""
    if n_filters < 1 or n_fft < 1 or fs <= 0:
        raise ValueError("MFCC requires positive filter count, FFT size and sampling rate")
    if fmax is None:
        fmax = fs / 2
    if not 0 <= fmin < fmax <= fs / 2:
        raise ValueError("MFCC frequency limits must lie within the sampling Nyquist frequency")

    def hz_to_mel(f: float) -> float:
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(mel: float) -> float:
        return 700 * (10 ** (mel / 2595) - 1)

    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    bin_freqs = np.floor((n_fft + 1) * hz_points / fs).astype(int)
    left, center, right = bin_freqs[:-2], bin_freqs[1:-1], bin_freqs[2:]
    # The rising arm is zero at left; the falling arm is positive at center.
    # Repeated edges by themselves do not imply an empty filter.
    support = np.maximum(0, center - left - 1) + (right - center)
    empty = np.flatnonzero(support == 0)
    if empty.size:
        raise ValueError(
            f"MFCC filter {empty[0] + 1} is empty at this FFT resolution. "
            "Widen the frequency range, use a larger FFT, or reduce the filter count."
        )
    return bin_freqs


def validate_mel_filterbank(
    n_filters: int, n_fft: int, fs: int, fmin: float, fmax: Optional[float]
) -> None:
    """Validate filter support without allocating a matrix or processing audio."""
    _validated_mel_bins(n_filters, n_fft, fs, fmin, fmax)


def compute_mel_filterbank(
    n_filters: int, n_fft: int, fs: int, fmin: float = 0.0, fmax: Optional[float] = None
) -> np.ndarray:
    """Create a Mel filter bank matrix."""
    bin_freqs = _validated_mel_bins(n_filters, n_fft, fs, fmin, fmax)
    filterbank = np.zeros((n_filters, n_fft // 2 + 1))
    for i in range(1, n_filters + 1):
        left = bin_freqs[i - 1]
        center = bin_freqs[i]
        right = bin_freqs[i + 1]
        for k in range(left, center):
            filterbank[i - 1, k] = (k - left) / (center - left + 1e-12)
        for k in range(center, right):
            filterbank[i - 1, k] = (right - k) / (right - center + 1e-12)
    return filterbank


def compute_mfcc(
    signal_samples: np.ndarray,
    fs: int,
    num_filters: int = DEFAULT_MEL_FILTERS,
    num_ceps: int = DEFAULT_MEL_FILTERS,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
    n_fft: int = None,
    fmin: float = DEFAULT_MEL_FMIN_HZ,
    fmax: float = DEFAULT_MEL_FMAX_HZ,
    *, extraction_version: int = 1,
) -> np.ndarray:
    """Compute MFCC using legacy v1 or symmetric-Hamming v2 windowing."""
    if extraction_version not in (1, 2):
        raise ValueError("Unsupported MFCC extraction version")
    frame_size = int(fs * frame_ms / 1000)
    if n_fft is None:
        n_fft = frame_size
    if signal_samples.size == 0 or len(signal_samples) < frame_size:
        validate_mel_filterbank(num_filters, n_fft, fs, fmin, fmax)
        return np.empty((0, num_ceps))

    filterbank = compute_mel_filterbank(num_filters, n_fft, fs, fmin=fmin, fmax=fmax)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    hop_size = int(fs * hop_ms / 1000)
    num_frames = 1 + (len(emphasized) - frame_size) // hop_size
    frames = np.stack([
        emphasized[i * hop_size : i * hop_size + frame_size] for i in range(num_frames)
    ])

    n = np.arange(frame_size)
    if extraction_version == 1:
        hamming = 0.54 - 0.46 * np.cos(np.pi * n / frame_size)
    else:
        hamming = (np.ones(1) if frame_size == 1 else
                   0.54 - 0.46 * np.cos(2 * np.pi * n / (frame_size - 1)))
    frames *= hamming

    mag_frames = np.abs(np.fft.rfft(frames, n_fft))
    pow_frames = (1.0 / n_fft) * (mag_frames ** 2)
    filterbank_energies = np.dot(pow_frames, filterbank.T)
    filterbank_energies[filterbank_energies == 0] = 1e-12
    log_energies = np.log(filterbank_energies)
    mfcc = fftpack.dct(log_energies, type=2, norm='ortho', axis=1)[:, :num_ceps]
    return mfcc


def compute_spectrogram(
    signal_samples: np.ndarray,
    fs: int,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> np.ndarray:
    """Compute magnitude spectrogram of a signal."""
    frame_size = int(fs * frame_ms / 1000)
    hop_size = int(fs * hop_ms / 1000)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    if emphasized.size < frame_size:
        return np.empty((0, frame_size // 2 + 1))

    n = np.arange(frame_size)
    hamming = 0.54 - 0.46 * np.cos(np.pi * n / frame_size)
    _, _, zxx = signal.stft(
        emphasized,
        fs=fs,
        window=hamming,
        nperseg=frame_size,
        noverlap=frame_size - hop_size,
        nfft=frame_size,
        padded=False,
        boundary=None,
    )
    return np.abs(zxx).T


def compute_bark_band_energies(
    signal_samples: np.ndarray,
    fs: int,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> np.ndarray:
    """Compute Bark-band energies (bands 1..16) per frame."""
    frame_size = int(fs * frame_ms / 1000)
    hop_size = int(fs * hop_ms / 1000)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    if emphasized.size < frame_size:
        return np.empty((0, len(BARK_BAND_LIMITS_HZ)))

    num_frames = 1 + (len(emphasized) - frame_size) // hop_size
    n = np.arange(frame_size)
    hamming = 0.54 - 0.46 * np.cos(np.pi * n / frame_size)
    fft_freqs = np.fft.rfftfreq(frame_size, d=1 / fs)
    band_bins = [
        np.where((fft_freqs >= lo) & (fft_freqs < hi))[0] for lo, hi in BARK_BAND_LIMITS_HZ
    ]

    energies = np.zeros((num_frames, len(BARK_BAND_LIMITS_HZ)))
    for i in range(num_frames):
        start = i * hop_size
        frame = emphasized[start : start + frame_size].astype(float) * hamming
        mag = np.abs(np.fft.rfft(frame))
        for b, bins in enumerate(band_bins):
            if bins.size > 0:
                energies[i, b] = np.sum(mag[bins] ** 2)
    return energies


def _frame_signal(
    signal_samples: np.ndarray,
    fs: int,
    frame_ms: float,
    hop_ms: float,
    pre_emphasis: float,
) -> Tuple[np.ndarray, int]:
    """Frame a signal with Hamming windowing."""
    frame_size = int(fs * frame_ms / 1000)
    hop_size = int(fs * hop_ms / 1000)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    if emphasized.size < frame_size:
        return np.empty((0, frame_size)), frame_size
    num_frames = 1 + (len(emphasized) - frame_size) // hop_size
    frames = np.stack([
        emphasized[i * hop_size : i * hop_size + frame_size] for i in range(num_frames)
    ])
    n = np.arange(frame_size)
    hamming = 0.54 - 0.46 * np.cos(np.pi * n / frame_size)
    frames *= hamming
    return frames, frame_size


def compute_cepstrogram(
    signal_samples: np.ndarray,
    fs: int,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
    n_fft: int = None,
    max_quefrency_ms: float = 20.0,
) -> np.ndarray:
    """Compute frame-wise real cepstrum (cepstrogram)."""
    frames, frame_size = _frame_signal(signal_samples, fs, frame_ms, hop_ms, pre_emphasis)
    if frames.size == 0:
        return np.empty((0, 0))
    if n_fft is None:
        n_fft = frame_size
    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    log_mag = np.log(mag + 1e-12)
    cep = np.fft.irfft(log_mag, n=n_fft, axis=1)
    max_q = min(int(fs * max_quefrency_ms / 1000.0), cep.shape[1])
    return cep[:, :max_q]


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Levinson-Durbin recursion returning LPC a[1..order]."""
    a = np.zeros(order + 1)
    e = float(r[0]) if r[0] > 1e-12 else 1e-12
    a[0] = 1.0
    for i in range(1, order + 1):
        acc = 0.0
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k = (r[i] - acc) / e
        a_prev = a.copy()
        a[i] = k
        for j in range(1, i):
            a[j] = a_prev[j] - k * a_prev[i - j]
        e *= max(1e-12, (1.0 - k * k))
    return a[1:]


def compute_lpc_features(
    signal_samples: np.ndarray,
    fs: int,
    order: int = DEFAULT_LPC_ORDER,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> np.ndarray:
    """Compute frame-wise LPC coefficient features."""
    frames, frame_size = _frame_signal(signal_samples, fs, frame_ms, hop_ms, pre_emphasis)
    if frames.size == 0:
        return np.empty((0, order))
    order = min(order, frame_size - 1)
    feats = np.zeros((frames.shape[0], order))
    for i, frame in enumerate(frames):
        r = np.correlate(frame, frame, mode="full")
        mid = len(r) // 2
        ac = r[mid : mid + order + 1]
        feats[i, :] = _levinson_durbin(ac, order)
    return feats


def compute_wavelet_features(
    signal_samples: np.ndarray,
    fs: int,
    min_scale: int = DEFAULT_WAVELET_MIN_SCALE,
    max_scale: int = DEFAULT_WAVELET_MAX_SCALE,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> np.ndarray:
    """Compute frame-wise wavelet energy features over selected scales."""
    frames, _ = _frame_signal(signal_samples, fs, frame_ms, hop_ms, pre_emphasis)
    if frames.size == 0:
        return np.empty((0, max(0, max_scale - min_scale + 1)))
    min_scale = max(1, int(min_scale))
    max_scale = max(min_scale, int(max_scale))
    scales = np.arange(min_scale, max_scale + 1)
    feats = np.zeros((frames.shape[0], len(scales)))

    def ricker_wavelet(scale: int) -> np.ndarray:
        # Width proportional to scale; odd length keeps symmetric center.
        length = int(max(8 * scale + 1, 17))
        if length % 2 == 0:
            length += 1
        t = np.arange(length) - (length // 2)
        a = float(scale)
        ts = (t / a) ** 2
        wave = (1.0 - ts) * np.exp(-0.5 * ts)
        # Normalize energy to keep scale energies comparable.
        norm = np.sqrt(np.sum(wave ** 2)) + 1e-12
        return wave / norm

    for i, frame in enumerate(frames):
        scale_energies = []
        for scale in scales:
            wave = ricker_wavelet(int(scale))
            coeff = np.convolve(frame, wave, mode="same")
            scale_energies.append(float(np.sum(coeff ** 2)))
        feats[i, :] = np.log(np.array(scale_energies) + 1e-12)
    return feats
