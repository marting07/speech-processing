"""Sole B1 producer: deterministic integer signals, not synthesized Spanish speech."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import wave

from speech_processing.data.corpus_plan import WORDS

CONTRACT = "c373263e5570e4caae99bd61955b7c73c76b8b919f9bf9974cec3951845d92a5"
BASE = {"schema": "speech-digits-exchange-v1", "package_id": "b1v1"}
EXECUTION = "f001"
RATE = 16000
# Reference, fixed output, kind, speed, pause. Never passed to a decoder.
CASES = (
    ("0", "0", "isolated", "normal", "n/a"),
    ("006", "06", "connected", "normal", "no"),
    ("12", "21", "connected", "fast", "no"),
    ("663", "673", "connected", "slow", "yes"),
    ("01", "001", "connected", "normal", "yes"),
    ("7", "", "isolated", "normal", "n/a"),
    ("", "09", "silence", None, None),
    ("", "", "noise", None, None),
)


def _signal(digits, kind, speed, pause):
    if kind == "silence":
        return bytes(2 * RATE * 10)
    if kind == "noise":
        state = 12345
        data = bytearray()
        for _ in range(5 * RATE):
            state = (1664525 * state + 1013904223) & 0xffffffff
            data.extend(struct.pack("<h", (state >> 20) - 2048))
        return bytes(data)
    width = {"slow": 6400, "normal": 4800, "fast": 3200}[speed]
    data = bytearray(3200)
    for index, digit in enumerate(digits):
        if index and pause == "yes":
            data.extend(bytes(6400))
        period = 120 - 6 * int(digit)
        for i in range(width):
            # Integer triangular carrier with a short linear attack and release.
            value = (4 * abs(i % period - period // 2) - period) * 9000 // period
            data.extend(struct.pack("<h", value * min(i, width - 1 - i, 160) // 160))
    return bytes(data) + bytes(3200)


def _wav(pcm):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return buffer.getvalue()


def _write(path, data):
    with path.open("xb") as out:
        out.write(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def _lines(path, rows):
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    return _write(path, text.encode("utf-8"))


def export(root):
    """Reserve a fresh root exclusively. Never replace files, even on retry."""
    root = Path(root)
    if ".." in root.parts or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("Choose a fresh direct destination without links.")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    package, fixture = root / "package", root / "fixture"
    package.mkdir(mode=0o700)
    fixture.mkdir(mode=0o700)
    (package / "audio").mkdir(mode=0o700)
    manifest, references, hypotheses = [], [], []
    for i, (digits, output, kind, speed, pause) in enumerate(CASES, 1):
        key = f"a{i:02}"
        common = dict(BASE, recording_id=key)
        pcm = _signal(digits, kind, speed, pause)
        name = f"audio/{key}.wav"
        wav_hash = _write(package / name, _wav(pcm))
        manifest.append(dict(common, speaker_id=None, assignment_id=None, session_id=None,
                             run_id=None, prompt_id=None, session_number=None,
                             origin="synthetic", role="dev", captured_utc=None,
                             environment=None, wav=name, wav_sha256=wav_hash,
                             pcm_sha256=sha256(pcm).hexdigest(), sample_rate_hz=RATE,
                             channels=1, bits_per_sample=16, samples=len(pcm)//2))
        references.append(dict(common, revision=1, verified=True, kind=kind, digits=digits,
                               literal=" ".join(WORDS[int(c)] for c in digits),
                               speed=speed, pause=pause, requested_digits=None,
                               requested_speed=None, requested_pause=None))
        hypotheses.append(dict(common, execution_id=EXECUTION, digits=output,
                               status="no_path" if digits and not output else "ok",
                               first_partial_ms=None, finalize_ms=None, compute_ms=None))
    descriptor = dict(BASE, protocol="synthetic", role="dev", source_version="synthetic-v1",
                      seal_version=None, seal_sha256=None, authorization_id=None,
                      created_utc="2026-12-21T00:00:00Z", recordings=len(manifest), excluded=0)
    for name, rows in (("manifest", manifest), ("references", references), ("exclusions", [])):
        descriptor[name + "_sha256"] = _lines(package / (name + ".jsonl"), rows)
    profile = dict(BASE, execution_id=EXECUTION, engine="fixture", engine_version="1",
                   variant="fixed", model_sha256=None, config_sha256=None,
                   input_rate_hz=RATE, streaming=False, block_samples=None)
    _lines(fixture / "profile.json", [profile])
    _lines(fixture / "hypotheses.jsonl", hypotheses)
    return _lines(package / "package.json", [descriptor])
