"""Private local registry. Planned sessions do not imply recorded takes."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from uuid import uuid4

from .corpus_plan import PROTOCOL, Plan, design

DEFAULT_ROOT = Path("private_experiments/corpus_studio")
APP_ID = 0x53435331
SCHEMA = 1


@dataclass(frozen=True)
class Speaker:
    id: str
    enrolled: str
    withdrawn: str | None


@dataclass(frozen=True)
class Assignment:
    id: str
    speaker: str
    created: str
    plan: Plan


class CorpusStore:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else DEFAULT_ROOT
        self.path = self.root / "studio-v1.sqlite3"

    @contextmanager
    def _connect(self, *, create=False, readonly=False):
        if readonly and create:
            raise ValueError("Cannot create a read-only registry.")
        if self.root.is_symlink() or self.path.is_symlink():
            raise ValueError("Use a private directory and regular file.")
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.stat().st_mode & 0o077:
            raise ValueError("Studio requires a private directory (0700).")
        fresh = False
        if create:
            try:
                self.path.touch(mode=0o600, exist_ok=False)
                fresh = True
            except FileExistsError:
                pass
        if not self.path.is_file() or self.path.stat().st_mode & 0o077:
            raise ValueError("Studio requires a private database (0600).")
        mode = "ro" if readonly else "rw"
        db = sqlite3.connect(self.path.absolute().as_uri() + "?mode=" + mode, uri=True)
        try:
            with db:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("BEGIN IMMEDIATE" if create else "BEGIN")
                if fresh:
                    db.execute(f"PRAGMA application_id={APP_ID}")
                    db.execute(f"PRAGMA user_version={SCHEMA}")
                    db.execute("""CREATE TABLE speakers (
                        id TEXT PRIMARY KEY, enrolled TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        withdrawn TEXT)""")
                    db.execute("""CREATE TABLE assignments (
                        id TEXT PRIMARY KEY, speaker TEXT NOT NULL REFERENCES speakers(id),
                        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        protocol TEXT NOT NULL, size INTEGER NOT NULL, seed INTEGER NOT NULL,
                        digest TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(speaker, digest))""")
                if (db.execute("PRAGMA application_id").fetchone()[0] != APP_ID or
                        db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA):
                    raise ValueError("Unsupported studio database. Nothing was migrated.")
                yield db
        finally:
            db.close()

    def speakers(self):
        if not self.path.exists():
            return []
        with self._connect() as db:
            return [Speaker(*row) for row in db.execute(
                "SELECT id,enrolled,withdrawn FROM speakers ORDER BY rowid")]

    def enroll(self, *, adult, consent):
        if adult is not True or consent is not True:
            raise ValueError("Adult confirmation and voluntary participation required.")
        speaker = uuid4().hex
        with self._connect(create=True) as db:
            db.execute("INSERT INTO speakers(id) VALUES (?)", (speaker,))
        return speaker

    def withdraw(self, speaker):
        with self._connect() as db:
            result = db.execute("""UPDATE speakers SET withdrawn=CURRENT_TIMESTAMP
                                   WHERE id=? AND withdrawn IS NULL""", (speaker,))
            if not result.rowcount:
                raise ValueError("Speaker inactive or unknown.")

    def assign(self, speaker, plan):
        if plan != design(plan.size, plan.seed):
            raise ValueError("Plan does not match this protocol.")
        key = uuid4().hex
        with self._connect() as db:
            result = db.execute("""INSERT INTO assignments
                (id,speaker,protocol,size,seed,digest,payload)
                SELECT ?,id,?,?,?,?,? FROM speakers WHERE id=? AND withdrawn IS NULL
                ON CONFLICT(speaker,digest) DO NOTHING""",
                (key, PROTOCOL, plan.size, plan.seed, plan.digest, plan.serialize(), speaker))
            if not result.rowcount:
                raise ValueError("Plan already assigned or speaker inactive.")
        return key

    def assignments(self, speaker):
        with self._connect() as db:
            rows = db.execute("""SELECT id,created,protocol,size,seed,digest,payload
                                FROM assignments WHERE speaker=? ORDER BY rowid""", (speaker,))
            result = []
            for key, created, protocol, size, seed, digest, payload in rows:
                plan = design(size, seed)
                if protocol != PROTOCOL or plan.digest != digest or plan.serialize() != payload:
                    raise ValueError("Plan failed integrity check. No changes made.")
                result.append(Assignment(key, speaker, created, plan))
            return result
