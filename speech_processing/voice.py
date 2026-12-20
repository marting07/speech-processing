"""Opt-in, offline voice profiles. No UI, device or recognition state."""
from dataclasses import dataclass

import numpy as np

from signal_lab import formant_tracking, robust_pitch, vocoder
from .data.session import AudioSession


@dataclass(frozen=True)
class VoicePreview:
    revision: int
    fs: int
    start: int
    region_end: int
    samples: np.ndarray
    pitch: robust_pitch.Tracking
    formants: formant_tracking.Tracks
    packet: bytes
    parameters: vocoder.Parameters
    synthesis: vocoder.Synthesis

    @property
    def f0(self):
        return self.pitch.estimates[robust_pitch.ESTIMATORS.index("Kalman")]

    @property
    def end(self):
        return self.start + len(self.samples)


def preview(session: AudioSession, segment: int | None = None) -> VoicePreview:
    """Use the common 40 ms to 2 s viewport of the desktop LPC1 comparison."""
    samples, fs = session.snapshot(segment)
    if fs != vocoder.FS or len(samples) < round(.04 * fs):
        raise ValueError("Choose at least 40 ms of working audio at 8 kHz.")
    start = 0 if segment is None else session.segments[segment][0]
    x = samples[:2 * fs].astype(float, copy=False)
    x.setflags(write=False)
    # The codec estimates its own F0 on padded 40 ms windows. Never substitute
    # the independent, full-frame 30 ms pitch track for those parameters.
    packet = vocoder.encode(x)
    return VoicePreview(
        revision=session.revision, fs=fs, start=start, region_end=start + len(samples),
        samples=x,
        pitch=robust_pitch.track_robust(x, fs, frame_ms=30, hop_ms=10,
                                        q=1e8, r=9., spectral=False),
        formants=formant_tracking.track(x, fs, frame_ms=30, hop_ms=10),
        packet=packet, parameters=vocoder.unpack(packet), synthesis=vocoder.decode(packet),
    )
