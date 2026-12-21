"""Private, append-only recording sessions attached to immutable Studio plans."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from uuid import uuid4
import wave

from .corpus_plan import PROTOCOL, design
from ..dsp.corpus_quality import PROFILE, RATE, calibrate, inspect_take


def _wav(pcm):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return buffer.getvalue()


def _tables(db):
    # Additive extension: old planners still read the original two tables.
    db.execute("""CREATE TABLE IF NOT EXISTS studio_runs_v1 (
        id TEXT PRIMARY KEY, assignment TEXT NOT NULL REFERENCES assignments(id),
        day INTEGER NOT NULL, authorized_utc TEXT NOT NULL, profile TEXT NOT NULL,
        background TEXT NOT NULL, room_wav BLOB NOT NULL, room_sha256 TEXT NOT NULL,
        UNIQUE(id,assignment,day))""")
    db.execute("""CREATE TABLE IF NOT EXISTS studio_takes_v1 (
        id TEXT PRIMARY KEY, run TEXT NOT NULL, assignment TEXT NOT NULL,
        day INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        saved_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        quality TEXT NOT NULL, wav BLOB NOT NULL, sha256 TEXT NOT NULL,
        FOREIGN KEY(run,assignment,day) REFERENCES studio_runs_v1(id,assignment,day),
        UNIQUE(assignment,day,ordinal))""")


class CaptureSession:
    """One authorization and calibration per run; resume at the first missing row."""

    def __init__(self, store, assignment, day, *, pilot5=False):
        if type(day) is not int or not 1 <= day <= len(assignment.plan.sessions):
            raise ValueError("Invalid planned session.")
        self.store = store
        self.assignment = assignment
        self.day = day
        self.rows = assignment.plan.sessions[day - 1]
        if pilot5:
            if assignment.plan != design(50, 42) or day != 1:
                raise ValueError("Pilot 5 requires session 1 of the 50-prompt plan, seed 42.")
            self.rows = self.rows[:5]
        self.authorized = None
        self.background = self.room = self.run = None
        with store._connect() as db:
            self.ordinal = self._next(db)

    def _next(self, db):
        a = self.assignment
        row = db.execute("""SELECT protocol,digest,payload FROM assignments a
            JOIN speakers s ON a.speaker=s.id
            WHERE a.id=? AND s.id=? AND s.withdrawn IS NULL""", (a.id, a.speaker)).fetchone()
        if row != (PROTOCOL, a.plan.digest, a.plan.serialize()):
            raise ValueError("Inactive speaker or invalid plan. Close and reopen Studio.")
        if not db.execute("""SELECT 1 FROM sqlite_master WHERE type='table'
                            AND name='studio_takes_v1'""").fetchone():
            return 1
        saved = [r[0] for r in db.execute("""SELECT ordinal FROM studio_takes_v1
            WHERE assignment=? AND day=? ORDER BY ordinal""", (a.id, self.day))]
        if len(saved) > len(a.plan.sessions[self.day - 1]) or saved != list(range(1, len(saved) + 1)):
            raise ValueError("Inconsistent take history. Check the private registry.")
        return min(len(saved), len(self.rows)) + 1

    @property
    def prompt(self):
        return self.rows[self.ordinal - 1] if self.ordinal <= len(self.rows) else None

    def reset_room(self):
        self.background = self.room = self.run = None

    def revoke(self):
        self.authorized = None
        self.reset_room()

    def authorize(self, *, consent):
        self.revoke()
        if consent is not True:
            raise ValueError("Explicit recording consent required.")
        with self.store._connect() as db:
            self.ordinal = self._next(db)
            self.authorized = db.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]

    def _check(self, db):
        if not self.authorized or self.prompt is None:
            raise ValueError("Recording not authorized or session complete.")
        if self._next(db) != self.ordinal:
            raise ValueError("Session changed. Reopen to resume.")

    def check(self):
        with self.store._connect() as db:
            self._check(db)

    def set_room(self, pcm):
        self.check()
        self.reset_room()
        self.background = calibrate(pcm)
        self.room = _wav(pcm)
        self.run = uuid4().hex

    def assess(self, pcm):
        if self.background is None:
            raise ValueError("Calibrate the room first.")
        return inspect_take(pcm, self.background)

    def save(self, pcm, *, accept_warnings=False):
        quality = self.assess(pcm)
        if not quality.active_samples:
            raise ValueError("No activity. Repeat the take or recalibrate.")
        if (quality.warnings or self.background.warnings) and accept_warnings is not True:
            raise ValueError("Review the acoustic warnings before saving.")
        wav = _wav(pcm)
        with self.store._connect() as db:
            self._check(db)
            _tables(db)
            db.execute("""INSERT INTO studio_runs_v1
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                (self.run, self.assignment.id, self.day, self.authorized, PROFILE,
                 json.dumps(asdict(self.background)), self.room, sha256(self.room).hexdigest()))
            db.execute("""INSERT INTO studio_takes_v1
                (id,run,assignment,day,ordinal,quality,wav,sha256)
                VALUES (?,?,?,?,?,?,?,?)""",
                (uuid4().hex, self.run, self.assignment.id, self.day, self.ordinal,
                 json.dumps(asdict(quality)), wav, sha256(wav).hexdigest()))
        self.ordinal += 1
