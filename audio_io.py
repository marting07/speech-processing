"""Audio I/O adapter for recording and playback."""

from __future__ import annotations

from importlib import import_module
import queue
import numpy as np

class AudioIOError(RuntimeError):
    """Raised when audio I/O cannot be performed."""


def _sounddevice():
    # Import on demand: sounddevice initializes PortAudio during import and
    # can fail even when installed, e.g. with no PulseAudio server.
    try:
        return import_module("sounddevice")
    except Exception as exc:
        raise AudioIOError(f"Audio backend unavailable: {exc}") from exc


def is_available() -> bool:
    """Return True when the audio backend can initialize."""
    try:
        _sounddevice()
    except AudioIOError:
        return False
    return True


def record_audio(fs: int, duration_seconds: float) -> np.ndarray:
    """Record mono audio and return a 1-D float32 array."""
    sd = _sounddevice()
    frames = int(duration_seconds * fs)
    recording = sd.rec(frames, samplerate=fs, channels=1, dtype=np.float32)
    sd.wait()
    return recording.flatten()


def stop_playback() -> None:
    """Stop active playback if any."""
    _sounddevice().stop()


def play_audio(samples: np.ndarray, fs: int, blocking: bool = False) -> None:
    """Play a mono audio buffer."""
    _sounddevice().play(samples, samplerate=fs, blocking=blocking)


class RealtimeAudioStream:
    """Microphone stream wrapper with chunk queue for real-time processing."""

    def __init__(self, fs: int, blocksize: int = 256):
        self._backend = _sounddevice()
        self.fs = fs
        self.blocksize = blocksize
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream = None

    def _callback(self, indata, frames, time, status):
        if status:
            return
        self._queue.put(indata[:, 0].copy())

    def start(self) -> None:
        """Start microphone streaming."""
        if self._stream is not None:
            return
        self._stream = self._backend.InputStream(
            samplerate=self.fs,
            channels=1,
            dtype=np.float32,
            blocksize=self.blocksize,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop microphone streaming and release resources."""
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self.clear()

    def read_chunks(self, max_chunks: int = 64) -> list[np.ndarray]:
        """Read currently available chunks without blocking."""
        chunks: list[np.ndarray] = []
        for _ in range(max_chunks):
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return chunks

    def clear(self) -> None:
        """Clear pending queued audio chunks."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
