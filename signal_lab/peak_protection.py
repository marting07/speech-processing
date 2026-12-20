"""5.4.2: offline sample-peak protection for 8 kHz vocoder output."""
import numpy as np

ATTACK = 40
RELEASE = 160


def _mono(samples):
    x = np.asarray(samples)
    if (x.ndim != 1 or not x.size or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite mono samples.")
    return x.astype(float, copy=False)


def global_attenuation(samples):
    """Use the largest constant gain <= 1 that keeps the sample peak <= 1."""
    x = _mono(samples)
    return x / max(1., np.max(np.abs(x)))


def local_limiting(samples):
    """Minimum of raised-cosine gain envelopes, one per over-range sample."""
    x = _mono(samples)
    peak = np.abs(x)
    events = np.flatnonzero(peak > 1.)
    if not len(events):
        return x.copy()

    offset = np.arange(-ATTACK, RELEASE+1)
    phase = offset / np.where(offset < 0, ATTACK, RELEASE)
    weight = .5 + .5*np.cos(np.pi*phase)
    gain = np.ones(len(x))
    for i in events:
        left, right = max(0, i-ATTACK), min(len(x), i+RELEASE+1)
        w = weight[left-i+ATTACK:right-i+ATTACK]
        # Interpolate from unity to the required gain. Never compound overlaps.
        gain[left:right] = np.minimum(gain[left:right], (1-w) + w/peak[i])
    return x*gain
