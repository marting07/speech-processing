"""Studio-only origin and revocable, snapshot-specific local pilot permissions."""
from dataclasses import dataclass
import re
from uuid import uuid4

import numpy as np

from .corpus_archive import _has, _revision
from .corpus_capture import _wav
from .corpus_ledger import _pcm_hash, _stamp
from .corpus_plan import PROTOCOL, design
from .corpus_review import Review
from .corpus_split import digest
from ..dsp.corpus_quality import PROFILE as QUALITY_PROFILE

PROFILE = "C-pilot5-v1"
SCOPE = "Speech Processing + HTK-Digits / local pilot dev only / positions 1-5"
PLAN = design(50, 42)


def _check(value):
    if not value:
        raise ValueError("Pilot requires the original five takes and current verified reviews.")


def _audio(data, checksum, *, room=False):
    pcm_hash = _pcm_hash(data, checksum, room=room)
    # Studio writes exactly one canonical data chunk. Reject even trailing bytes.
    _check(_wav(np.frombuffer(data, dtype="<i2", offset=44)) == data)
    return pcm_hash


@dataclass(frozen=True)
class Source:
    key: str
    run: str
    ordinal: int
    captured: str
    wav: bytes
    pcm_hash: str
    revision: int
    review: Review
    fingerprint: str


def _first_five(db, assignment, speaker):
    row = db.execute("""SELECT a.protocol,a.size,a.seed,a.digest,a.payload
        FROM assignments a JOIN speakers s ON s.id=a.speaker
        WHERE a.id=? AND s.id=? AND s.withdrawn IS NULL""", (assignment, speaker)).fetchone()
    _check(row == (PROTOCOL, 50, 42, PLAN.digest, PLAN.serialize()))
    _check(all(_has(db, t) for t in ("studio_takes_v1", "studio_runs_v1", "studio_reviews_v1")))
    rows = db.execute("""SELECT t.id,t.run,t.ordinal,t.saved_utc,t.wav,t.sha256,t.quality,
                         r.authorized_utc,r.profile,r.room_wav,r.room_sha256,r.background
        FROM studio_takes_v1 t JOIN studio_runs_v1 r
          ON r.id=t.run AND r.assignment=t.assignment AND r.day=t.day
        WHERE t.assignment=? AND t.day=1 AND t.ordinal BETWEEN 1 AND 5
        ORDER BY t.ordinal""", (assignment,))
    sources = []
    room_hashes = set()
    for key, run, ordinal, saved, wav, checksum, quality, start, profile, room, room_sha, bg in rows:
        _check(ordinal == len(sources)+1 and profile == QUALITY_PROFILE)
        _check(all(re.fullmatch("[0-9a-f]{32}", v) for v in (assignment, speaker, key, run)))
        room_hashes.add(_audio(room, room_sha, room=True))
        pcm = _audio(wav, checksum)
        latest = db.execute("""SELECT revision,created,source,digits,status,reviewer,literal,
                               speed,pause,reason FROM studio_reviews_v1
                               WHERE take=? ORDER BY revision DESC LIMIT 1""", (key,)).fetchone()
        _check(latest and type(latest[0]) is int and latest[0] > 0)
        rev = _revision(latest, checksum)
        _check(rev.review.status == "verified" and _stamp(start) <= _stamp(saved) <= _stamp(rev.created))
        fingerprint = digest([key, run, ordinal, saved, checksum, quality, start, profile,
                              room_sha, bg, latest])
        sources.append(Source(key, run, ordinal, _stamp(saved).isoformat()+"Z", wav, pcm,
                              rev.number, rev.review, fingerprint))
    hashes = {s.pcm_hash for s in sources}
    _check(len(sources) == len(hashes) == 5 and not hashes.intersection(room_hashes))
    return tuple(sources)


def _snapshot(assignment, speaker, sources):
    return digest([PROFILE, SCOPE, PLAN.digest, assignment, speaker,
                   [s.fingerprint for s in sources]])


def preview(store, assignment):
    with store._connect(readonly=True) as db:
        sources = _first_five(db, assignment.id, assignment.speaker)
        return _snapshot(assignment.id, assignment.speaker, sources)


def grant(store, assignment, snapshot, *, confirmed=False):
    if confirmed is not True:
        raise ValueError("Separate permission for both local engines is required.")
    with store._connect() as db:
        sources = _first_five(db, assignment.id, assignment.speaker)
        _check(snapshot == _snapshot(assignment.id, assignment.speaker, sources))
        db.execute("""CREATE TABLE IF NOT EXISTS studio_pilot5_grants_v1 (
            id TEXT PRIMARY KEY, assignment TEXT NOT NULL REFERENCES assignments(id),
            speaker TEXT NOT NULL REFERENCES speakers(id), profile TEXT NOT NULL,
            scope TEXT NOT NULL, snapshot TEXT NOT NULL, secret BLOB NOT NULL,
            granted TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, revoked TEXT)""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS studio_pilot5_active_v1
                      ON studio_pilot5_grants_v1(assignment) WHERE revoked IS NULL""")
        if _active(db, assignment.id):
            raise ValueError("Revoke the existing permission before granting another.")
        db.execute("""INSERT INTO studio_pilot5_grants_v1
            (id,assignment,speaker,profile,scope,snapshot,secret) VALUES (?,?,?,?,?,?,randomblob(32))""",
                   (uuid4().hex, assignment.id, assignment.speaker, PROFILE, SCOPE, snapshot))


def _active(db, assignment):
    if _has(db, "studio_pilot5_grants_v1"):
        return db.execute("""SELECT id,speaker,snapshot FROM studio_pilot5_grants_v1
            WHERE assignment=? AND profile=? AND scope=? AND revoked IS NULL""",
                          (assignment, PROFILE, SCOPE)).fetchone()


def revoke(store, assignment):
    # Revocation must work even after a withdrawal, invalid review or damaged WAV.
    with store._connect() as db:
        if not _active(db, assignment.id):
            raise ValueError("No active pilot permission.")
        db.execute("""UPDATE studio_pilot5_grants_v1 SET revoked=CURRENT_TIMESTAMP
                      WHERE assignment=? AND revoked IS NULL""", (assignment.id,))


def authorized(db, assignment, speaker):
    active = _active(db, assignment)
    if not active or active[1] != speaker:
        raise ValueError("Current local permission for both engines is required.")
    _check(re.fullmatch("[0-9a-f]{32}", active[0]))
    sources = _first_five(db, assignment, speaker)
    if active[2] != _snapshot(assignment, speaker, sources):
        raise ValueError("Pilot changed. Review again and renew permission.")
    return active[0], sources


def package_id(db, permission, stamp, nonce):
    """Opaque issuance tag over a unique nonce and creation time, not an access token."""
    import hmac

    _check(re.fullmatch("[0-9a-f]{24}", nonce))
    secret, = db.execute("SELECT secret FROM studio_pilot5_grants_v1 WHERE id=?",
                         (permission,)).fetchone()
    _check(isinstance(secret, bytes) and len(secret) == 32)
    payload = digest([PROFILE, permission, stamp, nonce]).encode("ascii")
    return nonce + hmac.digest(secret, payload, "sha256").hex()[:40]
