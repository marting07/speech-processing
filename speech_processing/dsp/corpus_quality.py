"""Energy diagnostics for Studio PCM16, independent of segmentation and recognition."""
from dataclasses import dataclass
from math import log10

import numpy as np

RATE = 16000
FRAME = RATE // 50
CALIBRATION = 3 * RATE
MAX_TAKE = 12 * RATE
PROFILE = "studio-energy-v1"


@dataclass(frozen=True)
class Background:
    rms_dbfs: float
    peak_dbfs: float
    open_dbfs: float
    close_dbfs: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Quality:
    rms_dbfs: float
    peak_dbfs: float
    clipped: int
    active_samples: int
    first_sample: int | None
    end_exclusive: int | None
    contrast_db: float | None
    warnings: tuple[str, ...]


def _levels(pcm):
    if (not isinstance(pcm, np.ndarray) or pcm.dtype != np.int16 or
            pcm.ndim != 1 or not 0 < pcm.size <= MAX_TAKE):
        raise ValueError("Expected nonempty mono 16 kHz PCM16 within the capture limit.")
    x = pcm.astype(np.float64) / 32768
    power = x * x
    rms = 10 * log10(max(float(power.mean()), 1e-12))
    peak = 20 * log10(max(float(np.abs(x).max()), 1e-6))
    frames = [10 * log10(max(float(power[i:i + FRAME].mean()), 1e-12))
              for i in range(0, pcm.size, FRAME)]
    return rms, peak, frames


def calibrate(pcm):
    rms, peak, frames = _levels(pcm)
    if pcm.size != CALIBRATION:
        raise ValueError("Use exactly three seconds of room tone.")
    if peak == -120:
        raise ValueError("Digital silence. Check the microphone and calibrate again.")
    if rms >= -20 or peak >= -0.1:
        raise ValueError("Background too loud. Reduce input gain or move to a quieter room.")
    warnings = []
    if rms > -40:
        warnings.append("Elevated background")
    if max(frames) > rms + 10:
        warnings.append("Uneven background: check for speech")
    opening = max(-55., rms + 10)
    return Background(rms, peak, opening, opening - 4, tuple(warnings))


def activity(levels, background):
    """Reinitialize each take; a four dB hysteresis band prevents chatter."""
    active = False
    for level in levels:
        threshold = background.close_dbfs if active else background.open_dbfs
        active = level >= threshold
        yield active


def inspect_take(pcm, background):
    rms, peak, frames = _levels(pcm)
    clipped = int(np.count_nonzero((pcm == -32768) | (pcm == 32767)))
    first = end = contrast = None
    count = 0
    power = 0.
    for i, on in enumerate(activity(frames, background)):
        if on:
            start = i * FRAME
            if first is None:
                first = start
            end = min(start + FRAME, pcm.size)
            count += end - start
            power += (end - start) * 10 ** (frames[i] / 10)
    warnings = []
    if clipped:
        warnings.append("Clipped samples")
    if peak < -30:
        warnings.append("Low peak level")
    if count:
        contrast = 10 * log10(power / count) - background.rms_dbfs
        if contrast < 15:
            warnings.append("Low contrast to background")
        if first < RATE // 10:
            warnings.append("Activity near start")
        if pcm.size - end < RATE // 10:
            warnings.append("Activity near end")
        if count < RATE // 10:
            warnings.append("Very short activity")
    else:
        warnings.append("No activity detected")
    if pcm.size == MAX_TAKE:
        warnings.append("Time limit reached")
    return Quality(rms, peak, clipped, count, first, end, contrast, tuple(warnings))
