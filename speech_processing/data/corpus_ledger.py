"""Private, append-only split ledger. No decoder, model fitting or audio export."""
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import wave

from .corpus_archive import _has, _revision
from .corpus_plan import PROTOCOL, design
from .corpus_split import INDEPENDENT, PERSONAL, VERSION, Source, digest, partition
from ..dsp.corpus_quality import CALIBRATION, MAX_TAKE, RATE


def _pcm_hash(data, expected, *, room=False):
    if sha256(data).hexdigest() != expected:
        raise ValueError("Recording checksum mismatch.")
    try:
        with wave.open(BytesIO(data), "rb") as stream:
            count = stream.getnframes()
            if (stream.getparams()[:3] != (1, 2, RATE) or not 0 < count <= MAX_TAKE
                    or (room and count != CALIBRATION)):
                raise ValueError("Unexpected recording format or duration.")
            pcm = stream.readframes(count)
            if len(pcm) != count * 2:
                raise ValueError("Incomplete recording.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid recording.") from exc
    return sha256(pcm).hexdigest()


def _stamp(value):
    try:
        result = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid UTC recording timestamp.") from exc
    if result.isoformat(" ") != value:
        raise ValueError("Noncanonical recording timestamp.")
    return result


def _sources(db, selected):
    if not _has(db, "studio_takes_v1"):
        return
    reviews = {}
    if _has(db, "studio_reviews_v1"):
        rows = db.execute("""SELECT v.take,v.revision,v.created,v.source,v.digits,v.status,
                                   v.reviewer,v.literal,v.speed,v.pause,v.reason
                              FROM studio_reviews_v1 v JOIN studio_takes_v1 t ON t.id=v.take
                              JOIN assignments a ON a.id=t.assignment
                              JOIN speakers s ON a.speaker=s.id
                              WHERE s.withdrawn IS NULL AND (? IS NULL OR a.id=? OR a.size=50)
                                AND v.revision=(SELECT max(revision) FROM studio_reviews_v1
                                                WHERE take=v.take)""", (selected, selected))
        reviews = {key: row for key, *row in rows}

    plans = db.execute("""SELECT a.id,a.speaker,a.protocol,a.seed,a.size,a.digest,a.payload
                          FROM assignments a JOIN speakers s ON s.id=a.speaker
                          WHERE s.withdrawn IS NULL AND (? IS NULL OR a.id=? OR a.size=50)
                          AND EXISTS (SELECT 1 FROM studio_takes_v1 WHERE assignment=a.id)""",
                       (selected, selected))
    for key, speaker, protocol, seed, size, plan_hash, payload in plans:
        plan = design(size, seed)
        if protocol != PROTOCOL or plan.digest != plan_hash or plan.serialize() != payload:
            raise ValueError("Changed assignment or unsupported plan.")
        runs = {}
        takes = db.execute("""SELECT id,run,day,ordinal,saved_utc,sha256,quality,wav
                              FROM studio_takes_v1 WHERE assignment=?""", (key,))
        for take, run, day, ordinal, saved, checksum, quality, wav in takes:
            if not (1 <= day <= len(plan.sessions) and 1 <= ordinal <= len(plan.sessions[day-1])):
                raise ValueError("Recording outside plan.")
            if run not in runs:
                record = db.execute("""SELECT day,authorized_utc,profile,background,
                                              room_sha256,room_wav FROM studio_runs_v1
                                       WHERE id=? AND assignment=?""", (run, key)).fetchone()
                if not record:
                    raise ValueError("Missing calibration record.")
                room = _pcm_hash(record[-1], record[-2], room=True)
                runs[run] = (record[0], record[1], room, digest(record[:-1]))
            run_day, start, room, run_hash = runs[run]
            if run_day != day or _stamp(saved) < _stamp(start):
                raise ValueError("Inconsistent session or capture timestamp.")
            review = reviews.get(take)
            obs = _revision(review, checksum).review if review else None
            fingerprint = digest([plan_hash, checksum, run_hash, quality, review])
            yield Source(take, speaker, key, day, ordinal, run, start, saved,
                         _pcm_hash(wav, checksum), room, fingerprint,
                         obs.status if obs else "pending",
                         obs.digits if obs and obs.status == "verified" else "", size == 50)


class SplitLedger:
    """A single immutable seal per full personal plan or global independent cohort."""

    def __init__(self, store, mode, assignment=None):
        if mode not in (PERSONAL, INDEPENDENT) or bool(assignment) != (mode == PERSONAL):
            raise ValueError("Invalid scope.")
        self.store = store
        self.mode = mode
        self.assignment = assignment
        self.scope = assignment or "global"

    def _build(self, db):
        used = set()
        audio = set()
        if _has(db, "studio_partitions_v1"):
            for checksum, payload in db.execute("""SELECT checksum,manifest
                    FROM studio_partitions_v1 WHERE scope<>?""", (self.scope,)):
                data = json.loads(payload)
                if digest(data) != checksum:
                    raise ValueError("An existing seal failed integrity checks.")
                for row in data["rows"]:
                    used.add(row["speaker"])
                    audio.update((row["pcm"], row["room"]))
        result = partition(_sources(db, self.assignment), self.mode, self.assignment,
                           reserved=used if self.mode == INDEPENDENT else ())
        if any(row.speaker in used or row.pcm in audio or row.room in audio for row in result.rows):
            raise ValueError("Speaker or audio already reserved by another sealed study.")
        return result

    def sealed(self):
        with self.store._connect() as db:
            return _has(db, "studio_partitions_v1") and bool(db.execute(
                "SELECT 1 FROM studio_partitions_v1 WHERE scope=?", (self.scope,)).fetchone())

    def preview(self):
        with self.store._connect() as db:
            return self._build(db)

    def seal(self, preview, *, confirmed=False):
        if confirmed is not True:
            raise ValueError("Explicit confirmation required.")
        with self.store._connect() as db:
            current = self._build(db)
            if current != preview:
                raise ValueError("Inventory changed. Preview again before sealing.")
            current.check_ready()
            db.execute("""CREATE TABLE IF NOT EXISTS studio_partitions_v1 (
                scope TEXT PRIMARY KEY, mode TEXT NOT NULL, version TEXT NOT NULL,
                created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                checksum TEXT NOT NULL, manifest TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS studio_members_v1 (
                scope TEXT NOT NULL REFERENCES studio_partitions_v1(scope),
                speaker TEXT NOT NULL UNIQUE REFERENCES speakers(id),
                PRIMARY KEY(scope,speaker))""")
            if db.execute("SELECT 1 FROM studio_partitions_v1 WHERE scope=?",
                          (self.scope,)).fetchone():
                raise ValueError("Already sealed. Verify the original instead.")
            db.execute("""INSERT INTO studio_partitions_v1(scope,mode,version,checksum,manifest)
                          VALUES (?,?,?,?,?)""",
                       (self.scope, self.mode, VERSION, current.checksum, current.serialize()))
            db.executemany("INSERT INTO studio_members_v1 VALUES (?,?)",
                           [(self.scope, s) for s in sorted({r.speaker for r in current.rows})])
        return current.checksum

    def verify(self):
        with self.store._connect() as db:
            if not _has(db, "studio_partitions_v1"):
                raise ValueError("No sealed partition for this protocol.")
            row = db.execute("""SELECT mode,version,checksum,manifest FROM studio_partitions_v1
                                WHERE scope=?""", (self.scope,)).fetchone()
            if not row:
                raise ValueError("No sealed partition for this protocol.")
            current = self._build(db)
            current.check_ready()
            members = {r[0] for r in db.execute(
                "SELECT speaker FROM studio_members_v1 WHERE scope=?", (self.scope,))}
            if (row != (self.mode, VERSION, current.checksum, current.serialize())
                    or members != {r.speaker for r in current.rows}):
                raise ValueError("Seal or source inventory changed. Do not use this partition.")
            return current
