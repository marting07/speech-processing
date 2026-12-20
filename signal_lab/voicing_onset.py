"""5.4.3: onset-only experiments on frozen LPC1 packets."""
import numpy as np

from . import vocoder
from .robust_pitch import ESTIMATORS, track_robust

FS, HOP = vocoder.FS, vocoder.HOP
METHODS = ("5.4", "A", "B", "C")


def starts(hz):
    voiced = hz > 0
    return voiced & ~np.r_[False, voiced[:-1]]


def asymmetric(x, blocks):
    """40 ms, ending 5 ms after each nominal block instead of 15 ms."""
    padded = np.pad(x, (200, 40+blocks*HOP-len(x)))
    tracked = track_robust(padded, FS, frame_ms=40, hop_ms=10)
    return np.isfinite(tracked.estimates[ESTIMATORS.index("Kalman")])


def correlation(a, b):
    u, v = a-a.mean(), b-b.mean()
    norm = np.sqrt((u @ u)*(v @ v))
    return float(u @ v)/norm if norm else 0.


def short_support(frame, lag):
    """Use only pairs inside the centered 20 ms window."""
    return max(correlation(frame[:-k], frame[k:]) for k in range(lag-1, lag+2))


def adaptive_support(context, lag):
    """Anchor the first vector to the current hop, not the whole analysis window."""
    current = context[:HOP]
    return max(correlation(current, context[k:k+HOP]) for k in range(lag-1, lag+2))


def threshold(now, following):
    return .15 + .45*max(0., 1-now/following) if following > 0 else .15


def encode_variants(samples):
    """Use the same baseline proposals for every method, never cascade vetoes."""
    data = vocoder.encode(samples)
    p = vocoder.unpack(data)
    packets = {"5.4": data}
    candidates = starts(p.hz)
    if not candidates.any():
        return dict.fromkeys(METHODS, data)

    x = np.asarray(samples, dtype=float)
    accept = {"A": asymmetric(x, len(p.hz)), "B": ~candidates, "C": ~candidates}
    # 80 Hz at 8 kHz needs up to 101 samples of additional context.
    padded = np.pad(x, (40, len(p.hz)*HOP-len(x)+101))
    for i in np.flatnonzero(candidates):
        j = i*HOP
        lag = round(FS/p.hz[i])
        accept["B"][i] = short_support(padded[j:j+160], lag) >= .30
        following = p.rms[i+1] if i+1 < len(p.rms) else 0.
        support = adaptive_support(padded[j+40:j+40+HOP+101], lag)
        accept["C"][i] = support >= threshold(p.rms[i], following)

    for method, mask in accept.items():
        rows = np.frombuffer(data, dtype="<f8", offset=vocoder.HEADER.size)
        rows = rows.reshape(-1, vocoder.FIELDS).copy()
        rows[candidates & ~mask, vocoder.ORDER] = 0.
        packets[method] = data[:vocoder.HEADER.size] + rows.tobytes()
    return packets
