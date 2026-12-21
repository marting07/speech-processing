"""C-pilot5-v1: one private Studio snapshot. No fitting, decoding or device access."""
from datetime import datetime, timezone
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat

from speech_processing.data.corpus_pilot import PLAN, authorized, package_id
from speech_processing.data.corpus_plan import PROTOCOL
from speech_processing.data.corpus_split import canonical, digest
from speech_processing.dsp.corpus_quality import MAX_TAKE
from .corpus_exchange import (Batch, SCHEMA, check_hash, directory, identifier, indexed,
                              lines, parse, require)

TABLES = ("manifest", "references", "exclusions")


def _descriptor(package, created, permission, hashes):
    return dict(schema=SCHEMA, package_id=package, protocol="pilot", role="dev",
                source_version=PROTOCOL, seal_version=None, seal_sha256=None,
                authorization_id=permission, created_utc=created, recordings=5, excluded=0,
                **{name+"_sha256": hashes[name] for name in TABLES})


def _tables(package, assignment, speaker, sources):
    session = digest(["session", assignment, 1])
    manifest, references = {}, {}
    for source in sources:
        key = source.key
        common = dict(schema=SCHEMA, package_id=package, recording_id=key)
        manifest[key] = dict(common, speaker_id=speaker, assignment_id=assignment,
                             session_id=session, run_id=source.run,
                             prompt_id=digest(["prompt", session, source.ordinal]),
                             session_number=1, origin="studio", role="dev",
                             captured_utc=source.captured, environment=None,
                             wav=f"audio/{key}.wav", wav_sha256=sha256(source.wav).hexdigest(),
                             pcm_sha256=source.pcm_hash, sample_rate_hz=16000, channels=1,
                             bits_per_sample=16, samples=(len(source.wav)-44)//2)
        heard, prompt = source.review, PLAN.sessions[0][source.ordinal-1]
        references[key] = dict(common, revision=source.revision, verified=True,
                               kind="isolated" if len(heard.digits) == 1 else "connected",
                               literal=heard.literal, digits=heard.digits,
                               speed=heard.speed, pause=heard.pause,
                               requested_digits=prompt.digits, requested_speed=prompt.speed,
                               requested_pause={None: "n/a", False: "no", True: "yes"}[prompt.pause])
    return dict(manifest=manifest, references=references, exclusions={})


def _write(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def _jsonl(rows):
    return "".join(canonical(row)+"\n" for row in rows).encode()


def export(store, assignment, destination, *, confirmed=False):
    """Write the descriptor last. Incomplete or existing directories cannot be reused."""
    require(confirmed is True, "Confirm private export first.")
    root = Path(destination)
    require(root.is_absolute() and not root.parent.stat().st_mode & 0o077
            and ".." not in root.parts and not any(
        p.is_symlink() for p in (root, *root.parents)), "Unsafe output directory.")
    with store._connect(readonly=True) as db:
        permission, sources = authorized(db, assignment.id, assignment.speaker)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        package = package_id(db, permission, stamp, os.urandom(12).hex())
        require(all(s.captured <= stamp for s in sources))
        tables = _tables(package, assignment.id, assignment.speaker, sources)
        root.mkdir(mode=0o700)
        (root/"audio").mkdir(mode=0o700)
        for item in sources:
            _write(root/"audio"/(item.key+".wav"), item.wav)
        hashes = {k: _write(root/(k+".jsonl"), _jsonl(tables[k].values())) for k in TABLES}
        descriptor = _descriptor(package, stamp, permission, hashes)
        return _write(root/"package.json", _jsonl([descriptor]))


def _private(root, names):
    path = directory(root, names)
    require(not path.stat().st_mode & 0o077, "Package must be private.")
    return path


def _read(root, name, limit):
    # Inspect the open descriptor, not a separate stat of a replaceable path.
    fd = os.open(root/name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                and not info.st_mode & 0o077 and info.st_size <= limit)
        raw = stream.read(limit+1)
        require(len(raw) == info.st_size)
        return raw


def verify(store, package_path, pin):
    """Validate fresh for each use; return only the exact in-memory bytes checked."""
    require(Path(package_path).is_absolute())
    root = _private(package_path, ["audio", "package.json", *(k+".jsonl" for k in TABLES)])
    raw = _read(root, "package.json", 8192)
    check_hash(raw, pin)
    meta = parse(raw)
    package, stamp = meta.get("package_id"), meta.get("created_utc")
    require(identifier(package) and isinstance(stamp, str))
    tables, hashes = {}, {}
    for name in TABLES:
        raw = _read(root, name+".jsonl", 65536)
        hashes[name] = sha256(raw).hexdigest()
        tables[name] = indexed(lines(raw))
    manifest = tables["manifest"]
    require(len(manifest) == 5)
    first = next(iter(manifest.values()))
    assignment, speaker = first.get("assignment_id"), first.get("speaker_id")
    require(identifier(assignment) and identifier(speaker))
    audio = _private(root/"audio", [key+".wav" for key in manifest])
    waves = {key: _read(audio, key+".wav", 44+2*MAX_TAKE) for key in manifest}

    # Read the trusted registry last. Compare typed JSON by ID, never by line
    # number or Python equality (True == 1); no reopening paths after approval.
    with store._connect(readonly=True) as db:
        permission, sources = authorized(db, assignment, speaker)
        require(hmac.compare_digest(package, package_id(db, permission, stamp, package[:24])))
        expected = _descriptor(package, stamp, permission, hashes)
        require(canonical(meta) == canonical(expected))
        require(canonical(tables) == canonical(_tables(package, assignment, speaker, sources)))
        require(all(waves[s.key] == s.wav and s.captured <= stamp for s in sources))
    return Batch(package, "dev", manifest, {k: v[44:] for k, v in waves.items()},
                 tables["references"])
