"""Bounded mono PCM16 input. Device callbacks never touch the GUI or disk."""
import numpy as np

from . import audio
from ..dsp.corpus_quality import RATE, CALIBRATION, MAX_TAKE


class StudioMic:
    def __init__(self, room):
        self.samples = np.empty(CALIBRATION if room else MAX_TAKE, dtype=np.int16)
        self.count = 0
        self.failed = False
        self.stream = None

    def _receive(self, data, frames, time, status):
        if self.full:
            return
        if status:
            self.failed = True
            return
        n = min(frames, self.samples.size - self.count)
        self.samples[self.count:self.count+n] = data[:n, 0]
        self.count += n

    @property
    def full(self):
        return self.count == self.samples.size

    def recent_peak(self):
        end = self.count
        if not end:
            return -120.
        block = self.samples[max(0, end - RATE // 10):end]
        peak = np.abs(block.astype(np.int32)).max() / 32768
        return float(20 * np.log10(max(peak, 1e-6)))

    def start(self):
        try:
            backend = audio._sounddevice()
            backend.stop()
            self.stream = backend.InputStream(samplerate=RATE, channels=1, dtype="int16",
                                              callback=self._receive)
            self.stream.start()
        except Exception as exc:
            self.cancel()
            raise audio.AudioIOError("Cannot open mono input at 16 kHz. Check microphone access.") from exc

    def cancel(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.close()
            except Exception:
                self.failed = True

    def finish(self):
        self.cancel()
        if self.failed or self.count == 0:
            raise audio.AudioIOError("Missing audio or input overflow. Please retry.")
        return self.samples[:self.count].copy()
