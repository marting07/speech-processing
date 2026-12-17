"""Experimental, local Spanish isolated-digit CNN for one M4A, MP3, or PCM16 WAV."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryFile
import wave

import numpy as np

from experiments.cnn_bundle import MAX_CHECKPOINT_BYTES, load_cnn_bundle
from extraction_config import extract_with_config
from speech_dsp import detect_segments

RATE = 8000
MAX_AUDIO_BYTES = 4 * 1024**2
MAX_SAMPLES = RATE * 16
SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
LABELS = tuple("cero uno dos tres cuatro cinco seis siete ocho nueve".split())
WIDTH, CHUNKS, HIDDEN = 9, 5, 64
PROFILE = {
    "extraction": {
        "version": 2, "feature_type": "mfcc", "sampling_rate_hz": RATE,
        "frame_ms": 30.0, "hop_ms": 10.0, "pre_emphasis": .97, "window": "hamming",
        "num_filters": 15, "num_coefficients": 15, "fmin_hz": 80.0,
        "fmax_hz": 4000.0, "n_fft": 240,
    },
    "source_decode": "ffmpeg_mp3_8000_mono_s16le",
    "trim": {
        "method": "stock_short_time_energy_single_segment", "frame_ms": 30, "hop_ms": 10,
        "energy_threshold_ratio": .10, "minimum_ms": 120, "pad_ms": 80,
        "train_fallback": "prior_fixed_quantile_crop", "validation_failure": "no_prediction",
    },
    "cmvn": "training statistics only",
    "matrix_dtype": "float32",
}


def local_path(value: str) -> Path:
    """Recognize file paths, not FFmpeg URLs, network shares, or pseudo-inputs."""
    if value.startswith(("//", "\\")) or (
        SCHEME.match(value) and not (os.name == "nt" and re.match(r"^[A-Za-z]:[\\/]", value))
    ):
        raise ValueError("Use a local file path, not a URL, network share or protocol.")
    return Path(value)


def _read_local_bytes(path: Path, limit: int, bound: str) -> bytes:
    # Check the opened file descriptor, not an earlier stat of the path.
    # O_NONBLOCK avoids waiting on a FIFO before it can be rejected.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if path.is_symlink():
        raise ValueError("Use a regular local file, not a symbolic link.")
    flags |= getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Use a regular local file.")
        if not 0 < info.st_size <= limit:
            raise ValueError(bound)
        payload = stream.read(limit + 1)
    if not 0 < len(payload) <= limit:
        raise ValueError(bound)
    return payload


def load_candidate(path: Path, expected_sha256: str):
    if not SHA256_HEX.fullmatch(expected_sha256):
        raise ValueError("Supply the trusted checkpoint's 64-character SHA-256.")
    payload = _read_local_bytes(path, MAX_CHECKPOINT_BYTES,
                                "CNN checkpoint is empty or exceeds the size limit.")
    bundle = load_cnn_bundle(payload, expected_sha256=expected_sha256.lower())
    model = bundle.model
    if (bundle.labels != LABELS or bundle.feature_config != PROFILE
            or model.width != WIDTH or model.chunks != CHUNKS or len(model.params[1]) != HIDDEN
            or model.mean.shape != (15,) or model.mean.dtype != np.dtype("<f4")):
        raise ValueError("The checkpoint does not match the frozen CNN profile.")
    return bundle


def _decode_compressed(data: bytes, suffix: str) -> bytes:
    # Keep MP3 conversion identical to the scored protocol. M4A with a trailing
    # movie header needs seekable input instead of a pipe. Allow only inherited
    # descriptors and disable MOV external tracks; never pass an input path.
    if suffix == ".mp3":
        source = ["-f", "mp3", "-protocol_whitelist", "pipe", "-i", "pipe:0"]
    else:
        source = ["-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0",
                  "-protocol_whitelist", "fd,pipe", "-fd", "0", "-i", "fd:"]
    args = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", *source,
        "-map", "0:a:0", "-vn", "-t", str(MAX_SAMPLES // RATE),
        "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1",
    ]
    options = dict(stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=30)
    try:
        if suffix == ".mp3":
            return subprocess.run(args, input=data, **options).stdout
        with TemporaryFile() as stream:
            stream.write(data)
            stream.seek(0)
            return subprocess.run(args, stdin=stream, **options).stdout
    except FileNotFoundError as error:
        raise ValueError("FFmpeg is required for MP3 or M4A; use a compatible PCM WAV instead.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"FFmpeg could not decode the local {suffix[1:].upper()}; "
                         "check the format and FFmpeg support, or use a compatible PCM WAV.") from error


def _read_wav(data: bytes) -> bytes:
    try:
        with wave.open(BytesIO(data), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("WAV must be 8 kHz, mono, uncompressed signed 16-bit PCM.")
            frames = stream.getnframes()
            if not 0 < frames < MAX_SAMPLES:
                raise ValueError("Audio must be nonempty and shorter than 16 seconds.")
            pcm = stream.readframes(frames)
            if len(pcm) != frames * 2:
                raise ValueError("WAV sample data is truncated.")
            return pcm
    except (EOFError, wave.Error) as error:
        raise ValueError("Could not read a supported PCM WAV.") from error


def load_pcm(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix not in (".wav", ".mp3", ".m4a"):
        raise ValueError("Select a local .m4a, .mp3, or .wav file.")
    data = _read_local_bytes(path, MAX_AUDIO_BYTES, "Audio file must be nonempty and at most 4 MiB.")
    pcm = _read_wav(data) if suffix == ".wav" else _decode_compressed(data, suffix)
    if not 0 < len(pcm) < 2 * MAX_SAMPLES or len(pcm) % 2:
        raise ValueError("Audio must decode to whole PCM samples and be shorter than 16 seconds.")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768


def energy_cut(samples: np.ndarray) -> tuple[np.ndarray | None, str]:
    trim = PROFILE["trim"]
    spans = detect_segments(
        samples, RATE, method="energy", frame_ms=float(trim["frame_ms"]),
        hop_ms=float(trim["hop_ms"]), energy_threshold_ratio=trim["energy_threshold_ratio"],
    )
    if not spans:
        return None, "none"
    if len(spans) != 1:
        return None, "multiple"
    start, stop = spans[0]
    if not 0 <= start < stop <= len(samples):
        raise ValueError("Energy detector returned an invalid segment.")
    if stop - start < RATE * trim["minimum_ms"] // 1000:
        return None, "short"
    pad = RATE * trim["pad_ms"] // 1000
    return samples[max(0, start-pad):min(len(samples), stop+pad)], "accepted"


def recognize(bundle, samples: np.ndarray) -> dict:
    cut, reason = energy_cut(samples)
    if cut is None:
        return {"status": "no_prediction", "reason": reason}
    matrix = extract_with_config(cut, RATE, PROFILE["extraction"]).astype(np.float32)
    if len(matrix) < CHUNKS or not np.isfinite(matrix).all():
        raise ValueError("Audio did not produce a valid model input.")
    scores = bundle.model.logits([matrix])[0]
    if not np.isfinite(scores).all():
        raise ValueError("CNN returned nonfinite scores.")
    digit = int(np.argmax(scores))
    return {"status": "prediction", "digit": digit, "label": bundle.labels[digit],
            "feature_frames": len(matrix)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="trusted local energy-cut CNN checkpoint")
    parser.add_argument("--checkpoint-sha256", required=True, help="known SHA-256 of that checkpoint")
    parser.add_argument("audio", help="local recording of a single isolated Spanish digit (<16 s)")
    args = parser.parse_args(argv)
    try:
        checkpoint, audio = local_path(args.checkpoint), local_path(args.audio)
        prediction = recognize(load_candidate(checkpoint, args.checkpoint_sha256), load_pcm(audio))
    except (OSError, ValueError) as error:
        print(f"Experimental CNN: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"mode": "experimental_cnn", **prediction}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
