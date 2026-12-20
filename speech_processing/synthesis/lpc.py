"""Legacy overlap-add synthesis. Separate from the frozen laboratory vocoder."""
import numpy as np
from scipy import signal

from ..dsp.defaults import DEFAULT_FRAME_MS, DEFAULT_HOP_MS, DEFAULT_LPC_ORDER, DEFAULT_PRE_EMPHASIS
from ..dsp.features import _levinson_durbin
from ..dsp.preprocessing import apply_pre_emphasis


def synthesize_lpc_speech(
    signal_samples: np.ndarray,
    fs: int,
    order: int = DEFAULT_LPC_ORDER,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    pre_emphasis: float = DEFAULT_PRE_EMPHASIS,
) -> np.ndarray:
    """Re-synthesize speech using frame-wise LPC analysis and overlap-add."""
    frame_size = int(fs * frame_ms / 1000)
    hop_size = int(fs * hop_ms / 1000)
    emphasized = apply_pre_emphasis(signal_samples, pre_emphasis)
    if emphasized.size < frame_size:
        return np.array([], dtype=float)

    num_frames = 1 + (len(emphasized) - frame_size) // hop_size
    out_len = (num_frames - 1) * hop_size + frame_size
    y_acc = np.zeros(out_len, dtype=float)
    w_acc = np.zeros(out_len, dtype=float)
    n = np.arange(frame_size)
    win = 0.54 - 0.46 * np.cos(np.pi * n / frame_size)
    order = min(order, frame_size - 1)

    for i in range(num_frames):
        start = i * hop_size
        frame = emphasized[start : start + frame_size].astype(float) * win
        r = np.correlate(frame, frame, mode="full")
        mid = len(r) // 2
        ac = r[mid : mid + order + 1]
        a = _levinson_durbin(ac, order)

        # Residual e[n] = x[n] - sum_k a_k x[n-k]
        e = signal.lfilter(np.concatenate(([1.0], -a)), [1.0], frame)
        # All-pole synthesis x_hat[n] = 1/A(z) * e[n], A(z)=1-sum_k a_k z^-k
        y_frame = signal.lfilter([1.0], np.concatenate(([1.0], -a)), e)

        y_acc[start : start + frame_size] += y_frame * win
        w_acc[start : start + frame_size] += win ** 2

    y = y_acc / (w_acc + 1e-12)
    # De-emphasis inverse filter: y[n] = x[n] + a*y[n-1]
    if pre_emphasis > 0:
        y = signal.lfilter([1.0], [1.0, -pre_emphasis], y)
    return y
