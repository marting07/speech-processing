"""8.C8 B1: strict local reader for the synthetic v1 conformance subset only."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from speech_processing.data.corpus_review import normalize
from speech_processing.data.corpus_plan import SPEEDS

SCHEMA = "speech-digits-exchange-v1"
COMMON = {"schema", "package_id"}
IDS = ("speaker_id", "assignment_id", "session_id", "run_id", "prompt_id")
REASONS = {"not_authorized", "withdrawn", "out_of_scope", "pending", "draft",
           "rejected", "missing_metadata"}


def require(condition, message="Invalid exchange data"):
    if not condition:
        raise ValueError(message)


def identifier(value):
    return isinstance(value, str) and re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", value)


def integer(value, minimum=1):
    return type(value) is int and value >= minimum


def check_hash(raw, expected):
    require(sha256(raw).hexdigest() == expected, "SHA-256 mismatch")


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def parse(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
    except (ValueError, RecursionError):
        raise ValueError("Malformed JSON") from None
    require(type(obj) is dict and all(
        value is None or type(value) in (str, int, bool)
        or (type(value) is float and math.isfinite(value)) for value in obj.values()))
    return obj


def lines(raw):
    require(b"\r" not in raw and (not raw or raw.endswith(b"\n")), "Expected JSONL with LF")
    return [parse(line) for line in raw.split(b"\n")[:-1]]


def fields(row, keys, package):
    require(set(row) == COMMON.union(keys.split()), "Missing or unexpected fields")
    require(row["schema"] == SCHEMA and identifier(package) and row["package_id"] == package,
            "Version or package mismatch")


def indexed(rows):
    result = {}
    for row in rows:
        key = row.get("recording_id")
        require(identifier(key) and key not in result, "Invalid or duplicate recording ID")
        result[key] = row
    return result


def directory(root, expected):
    path = Path(root)
    require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            "Unsafe directory")
    require(path.is_dir() and {p.name for p in path.iterdir()} == set(expected),
            "Missing or unexpected files")
    return path.resolve(strict=True)


def read_file(root, name):
    path = root / name
    require(not path.is_symlink() and path.is_file() and path.resolve().parent == root
            and path.stat().st_nlink == 1, "Unsafe file")
    return path.read_bytes()


def _wave(raw, row):
    check_hash(raw, row["wav_sha256"])
    require(all(integer(row[k]) for k in ("sample_rate_hz", "channels", "bits_per_sample",
                                          "samples")))
    require((row["sample_rate_hz"], row["channels"], row["bits_per_sample"]) == (16000, 1, 16))
    # The sole synthetic producer uses canonical PCM, no auxiliary chunks.
    require(len(raw) == 44 + 2*row["samples"], "Wrong WAV length")
    header = struct.unpack("<4sI4s4sIHHIIHH4sI", raw[:44])
    require(header == (b"RIFF", len(raw)-8, b"WAVE", b"fmt ", 16, 1, 1, 16000,
                       32000, 2, 16, b"data", len(raw)-44), "Invalid PCM16 WAV")
    check_hash(raw[44:], row["pcm_sha256"])
    return raw[44:]


def _spoken(digits, speed, pause):
    require(isinstance(digits, str) and re.fullmatch("[0-9]+", digits)
            and speed in SPEEDS and pause in (("n/a",) if len(digits) == 1 else ("yes", "no")),
            "Invalid spoken reference")


def _reference(row, package):
    fields(row, "recording_id revision verified kind literal digits speed pause "
           "requested_digits requested_speed requested_pause", package)
    require(integer(row["revision"]) and row["verified"] is True, "Unverified reference")
    digits, literal = row["digits"], row["literal"]
    requested = tuple(row["requested_" + key] for key in ("digits", "speed", "pause"))
    if row["kind"] in ("silence", "noise"):
        require(literal == digits == "" and row["speed"] is None and row["pause"] is None
                and requested == (None, None, None), "Invalid non-speech reference")
    else:
        _spoken(digits, row["speed"], row["pause"])
        require(row["kind"] == ("isolated" if len(digits) == 1 else "connected")
                and isinstance(literal, str) and normalize(literal) == digits,
                "Inconsistent transcript")
        if requested != (None, None, None):
            _spoken(*requested)


@dataclass(frozen=True)
class Batch:
    package: str
    role: str
    inventory: dict
    pcm: dict
    references: dict

    def decode(self, new_decoder):
        """Construct a fresh, preconfigured engine per take. No metadata or reference."""
        outputs = {}
        for key, data in self.pcm.items():
            samples = np.frombuffer(data, dtype="<i2")
            outputs[key] = new_decoder()(samples)
        return outputs


def load_package(root, trusted_sha256, *, role="dev"):
    names = ("manifest", "references", "exclusions")
    root = directory(root, ["audio", "package.json", *(n+".jsonl" for n in names)])
    raw = read_file(root, "package.json")
    check_hash(raw, trusted_sha256)
    meta = parse(raw)
    package = meta.get("package_id")
    fields(meta, "protocol role seal_version seal_sha256 source_version authorization_id "
           "created_utc recordings excluded manifest_sha256 references_sha256 exclusions_sha256",
           package)
    require(meta["protocol"] == "synthetic" and meta["source_version"] == "synthetic-v1"
            and meta["authorization_id"] is meta["seal_version"] is meta["seal_sha256"] is None,
            "Only synthetic inputs without seals or permissions are allowed in B1")
    require(meta["role"] == role and role in ("train", "dev", "test"), "Wrong role")
    require(integer(meta["recordings"]) and integer(meta["excluded"], 0))
    stamp = meta["created_utc"]
    require(isinstance(stamp, str))
    try:
        dt = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("Invalid UTC timestamp") from None
    require(dt.isoformat()+"Z" == stamp)
    tables = {}
    for name in names:
        raw = read_file(root, name+".jsonl")
        check_hash(raw, meta[name+"_sha256"])
        tables[name] = lines(raw)
    exclusions = {}
    for row in tables["exclusions"]:
        fields(row, "reason count", package)
        reason = row["reason"]
        require(reason in REASONS and reason not in exclusions and integer(row["count"]))
        exclusions[reason] = row["count"]
    require(sum(exclusions.values()) == meta["excluded"])
    inventory = indexed(tables["manifest"])
    references = indexed(tables["references"])
    require(inventory.keys() == references.keys() and len(inventory) == meta["recordings"],
            "Missing or unexpected recording")
    audio = directory(root/"audio", [key+".wav" for key in inventory])
    pcm = {}
    for key, row in inventory.items():
        fields(row, "recording_id speaker_id assignment_id session_id run_id prompt_id "
               "session_number origin role captured_utc environment wav wav_sha256 pcm_sha256 "
               "sample_rate_hz channels bits_per_sample samples", package)
        require(row["origin"] == "synthetic" and row["role"] == role and row["captured_utc"] is None)
        require(row["environment"] in (None, "quiet", "noisy", "other"))
        require(row["session_number"] is None or integer(row["session_number"]))
        require(all(row[k] is None or identifier(row[k]) for k in IDS))
        require(row["wav"] == f"audio/{key}.wav", "Unsafe or inconsistent audio path")
        _reference(references[key], package)
        pcm[key] = _wave(read_file(audio, key+".wav"), row)
    return Batch(package, role, inventory, pcm, references)


def check_isolation(*batches):
    """Audit the complete set of synthetic roles before delivering any batch."""
    owners = {}
    packages = set()
    for batch in batches:
        require(batch.package not in packages, "Repeated package")
        packages.add(batch.package)
        for row in batch.inventory.values():
            for field in ("recording_id", "pcm_sha256", *IDS):
                if row[field] is not None:
                    key = (field, row[field])
                    require(owners.setdefault(key, batch.role) == batch.role,
                            "Cross-role source overlap")
