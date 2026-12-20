"""In-memory source and segment snapshots. No Qt, files or resampling here."""
from dataclasses import dataclass, replace
from operator import index

import numpy as np

from ..dsp.defaults import DEFAULT_FS


def _mono(values, *, take_ownership=False):
    samples = np.asarray(values)
    if (samples.ndim != 1 or not samples.size or samples.dtype.kind not in "iuf"
            or not np.isfinite(samples).all()):
        raise ValueError("Expected nonempty finite mono audio.")
    if take_ownership:
        # The legacy desktop setter transfers an array without changing its identity.
        samples.flags.writeable = False
        return samples
    # Immutable backing, even if the caller later changes its original buffer.
    return np.frombuffer(samples.tobytes(), dtype=samples.dtype)


@dataclass(frozen=True, eq=False)
class AudioSession:
    """A source revision and half-open intervals on the desktop sample grid."""

    revision: int
    source: str
    original: np.ndarray
    native_fs: int
    samples: np.ndarray
    conversion: str
    segments: tuple[tuple[int, int], ...] = ()

    @property
    def fs(self):
        return DEFAULT_FS

    @classmethod
    def capture(cls, revision, source, samples, native_fs=DEFAULT_FS, *, convert=None, take_ownership=False):
        if not isinstance(native_fs, (int, np.integer)) or not DEFAULT_FS <= native_fs <= 48000:
            raise ValueError("Expected a sampling rate of 8 to 48 kHz.")
        native_fs = int(native_fs)
        original = _mono(samples, take_ownership=take_ownership)
        if native_fs == DEFAULT_FS:
            return cls(revision, source, original, native_fs, original, "identity")
        if convert is None:
            raise ValueError("The native signal requires conversion to the working rate.")
        working = _mono(convert(original, native_fs))
        # Match the frozen sinc converter's floating-point grid, including its
        # occasional extra tail sample (e.g. one second at 8001 Hz).
        if len(working) != int(np.ceil(len(original) / (native_fs / DEFAULT_FS))):
            raise ValueError("Unexpected resampled length.")
        return cls(revision, source, original, native_fs, working, "windowed sinc")

    def with_segments(self, regions):
        checked = []
        last = 0
        for start, end in regions:
            start, end = index(start), index(end)
            if not last <= start < end <= len(self.samples):
                raise ValueError("Segments must be ordered, disjoint and within the input.")
            checked.append((start, end))
            last = end
        return replace(self, segments=tuple(checked))

    def snapshot(self, segment=None, *, native=False):
        """Return an independent copy. Include samples whose timestamps fall in [a,b)."""
        data, rate = (self.original, self.native_fs) if native else (self.samples, self.fs)
        if segment is None:
            return data.copy(), rate
        if not 0 <= segment < len(self.segments):
            raise IndexError("Unknown audio segment.")
        a, b = self.segments[segment]
        # Ceiling on BOTH edges keeps adjacent intervals gapless at fractional ratios.
        start = (a*rate + self.fs-1)//self.fs
        end = min(len(data), (b*rate + self.fs-1)//self.fs)
        return data[start:end].copy(), rate
