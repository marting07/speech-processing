"""Private Studio explorer. Read metadata in bulk; decode just one selected WAV."""
from hashlib import sha256
from io import BytesIO
import json
import wave

import numpy as np

from .corpus_plan import PROTOCOL
from .corpus_review import Review, Revision, Take
from ..dsp.corpus_quality import MAX_TAKE, RATE


def _has(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                      (table,)).fetchone() is not None


def _revision(row, digest):
    number, created, source, digits, *fields = row
    review = Review(*fields)
    review.validate()
    if source != digest or digits != review.digits:
        raise ValueError("Review does not match the stored source or transcript.")
    return Revision(number, created, review)


def _warnings(raw):
    try:
        items = json.loads(raw)["warnings"]
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Invalid quality record.") from exc
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError("Invalid quality warnings.")
    return tuple(items)


class ReviewArchive:
    def __init__(self, store, assignment):
        self.store = store
        self.assignment = assignment

    def _active(self, db):
        a = self.assignment
        row = db.execute("""SELECT protocol,digest,payload FROM assignments a
            JOIN speakers s ON s.id=a.speaker
            WHERE a.id=? AND s.id=? AND s.withdrawn IS NULL""", (a.id, a.speaker)).fetchone()
        if row != (PROTOCOL, a.plan.digest, a.plan.serialize()):
            raise ValueError("Inactive speaker or changed plan. Reopen Studio.")

    def _history(self, db, take):
        if not _has(db, "studio_reviews_v1"):
            return []
        rows = db.execute("""SELECT revision,created,source,digits,status,reviewer,literal,
                                    speed,pause,reason FROM studio_reviews_v1
                             WHERE take=? ORDER BY revision""", (take.id,))
        return [_revision(row, take.digest) for row in rows]

    def list_takes(self):
        with self.store._connect() as db:
            self._active(db)
            if not _has(db, "studio_takes_v1"):
                return []
            latest = {}
            if _has(db, "studio_reviews_v1"):
                rows = db.execute("""SELECT r.take,r.revision,r.created,r.source,r.digits,
                                            r.status,r.reviewer,r.literal,r.speed,r.pause,r.reason
                                     FROM studio_reviews_v1 r JOIN studio_takes_v1 t ON t.id=r.take
                                     WHERE t.assignment=? AND r.revision=(
                                         SELECT max(revision) FROM studio_reviews_v1 WHERE take=t.id)
                                  """, (self.assignment.id,))
                latest = {key: row for key, *row in rows}
            rows = db.execute("""SELECT t.id,t.day,t.ordinal,t.sha256,t.quality,r.background
                                 FROM studio_takes_v1 t JOIN studio_runs_v1 r ON r.id=t.run
                                 WHERE t.assignment=? ORDER BY t.day,t.ordinal""",
                              (self.assignment.id,))
            takes = []
            sessions = self.assignment.plan.sessions
            for key, day, ordinal, digest, quality, room in rows:
                if not (1 <= day <= len(sessions) and 1 <= ordinal <= len(sessions[day - 1])):
                    raise ValueError("Recording outside plan.")
                revision = _revision(latest[key], digest) if key in latest else None
                takes.append(Take(key, day, ordinal, digest,
                                  _warnings(room) + _warnings(quality), revision))
            return takes

    def _samples(self, db, take):
        self._active(db)
        row = db.execute("""SELECT wav,sha256 FROM studio_takes_v1
                            WHERE assignment=? AND id=? AND day=? AND ordinal=?""",
                         (self.assignment.id, take.id, take.day, take.ordinal)).fetchone()
        if not row or row[1] != take.digest or sha256(row[0]).hexdigest() != take.digest:
            raise ValueError("Recording unavailable or checksum mismatch.")
        try:
            with wave.open(BytesIO(row[0]), "rb") as stream:
                n = stream.getnframes()
                if stream.getparams()[:3] != (1, 2, RATE) or not 0 < n <= MAX_TAKE:
                    raise ValueError("Unexpected recording format.")
                raw = stream.readframes(n)
                if len(raw) != 2*n:
                    raise ValueError("Incomplete recording.")
        except (wave.Error, EOFError) as exc:
            raise ValueError("Invalid WAV.") from exc
        return np.frombuffer(raw, dtype="<i2")

    def samples(self, take):
        with self.store._connect() as db:
            return self._samples(db, take)

    def history(self, take):
        with self.store._connect() as db:
            self._active(db)
            if not db.execute("SELECT 1 FROM studio_takes_v1 WHERE id=? AND assignment=?",
                              (take.id, self.assignment.id)).fetchone():
                raise ValueError("Unknown recording.")
            return self._history(db, take)

    def append(self, take, review, *, confirmed=False):
        review.validate()
        if review.status == "verified" and confirmed is not True:
            raise ValueError("Confirm the transcription by listening first.")
        with self.store._connect() as db:
            self._samples(db, take)
            history = self._history(db, take)
            if (history[-1] if history else None) != take.revision:
                raise ValueError("Review changed. Refresh before saving.")
            db.execute("""CREATE TABLE IF NOT EXISTS studio_reviews_v1 (
                take TEXT NOT NULL REFERENCES studio_takes_v1(id),
                revision INTEGER NOT NULL, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                source TEXT NOT NULL, digits TEXT, status TEXT NOT NULL,
                reviewer TEXT NOT NULL, literal TEXT NOT NULL, speed TEXT NOT NULL,
                pause TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(take,revision))""")
            db.execute("""INSERT INTO studio_reviews_v1
                (take,revision,source,digits,status,reviewer,literal,speed,pause,reason)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (take.id, len(history)+1, take.digest, review.digits, review.status,
                 review.reviewer, review.literal, review.speed, review.pause, review.reason))
