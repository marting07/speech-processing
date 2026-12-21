"""Studio 8.C7: deterministic grouping, without scores, random clip splits or DSP."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

VERSION = "studio-split-v1"
PERSONAL = "personal"
INDEPENDENT = "independent"
ROLES = ("train", "dev", "test")
SEED = 42


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Source:
    take: str
    speaker: str
    assignment: str
    day: int
    ordinal: int
    run: str
    start: str
    saved: str
    pcm: str
    room: str
    fingerprint: str
    status: str
    digits: str
    pilot: bool


@dataclass(frozen=True)
class Partition:
    mode: str
    scope: str
    rows: tuple[Source, ...]
    roles: tuple[str, ...]
    excluded: tuple[tuple[str, int], ...]
    inventory: str

    def serialize(self):
        return canonical(dict(version=VERSION, seed=SEED, **asdict(self)))

    @property
    def checksum(self):
        return sha256(self.serialize().encode()).hexdigest()

    def role_for(self, *parents):
        """Derivatives inherit all parents' role or are unusable."""
        lookup = {row.take: role for row, role in zip(self.rows, self.roles, strict=True)}
        roles = {lookup.get(key) for key in parents}
        if len(roles) != 1 or None in roles:
            raise ValueError("Missing or mixed source partitions.")
        return roles.pop()

    def require_training(self, *parents):
        """Guard future fitting of transforms, templates, codebooks and models."""
        if self.role_for(*parents) != "train":
            raise ValueError("Only training sources may be used for fitting.")

    def counts(self):
        for role in ROLES:
            rows = [r for r, part in zip(self.rows, self.roles, strict=True) if part == role]
            yield (role, len(rows), len({r.speaker for r in rows}),
                   len({(r.assignment, r.day) for r in rows}),
                   len(set("".join(r.digits for r in rows))))

    def check_ready(self):
        if any(status in ("draft", "pending") for status, _ in self.excluded):
            raise ValueError("Resolve pending and draft recordings before sealing.")
        if any(n != 10 for _, _, _, _, n in self.counts()):
            raise ValueError("All ten observed digits are required in each partition.")


def _speaker_roles(rows):
    speakers = {r.speaker for r in rows}
    if len(speakers) < 3:
        raise ValueError("Need at least three eligible speakers, excluding pilot participants.")
    ordered = sorted(speakers, key=lambda key: (digest([VERSION, SEED, key]), key))
    n = max(1, (len(ordered) + 2) // 5)
    return {key: "test" if i < n else "dev" if i < 2*n else "train"
            for i, key in enumerate(ordered)}


def _personal_roles(rows, pilot):
    dates = defaultdict(set)
    for row in rows:
        dates[row.day].update((row.start[:10], row.saved[:10]))
    if set(dates) != set(range(1, 6)):
        raise ValueError("Personal protocol needs verified recordings in all five sessions.")
    if any(len(days) != 1 for days in dates.values()):
        raise ValueError("Each personal session must occupy one UTC date.")
    calendar = [min(dates[i]) for i in range(1, 6)]
    if calendar != sorted(set(calendar)):
        raise ValueError("Record sessions 1 to 5 on distinct, increasing UTC dates.")
    if any(p.saved[:10] >= calendar[0] for p in pilot if p.speaker == rows[0].speaker):
        raise ValueError("The pilot must precede the full personal plan.")
    return {1: "train", 2: "train", 3: "train", 4: "dev", 5: "test"}


def partition(sources, mode, assignment=None, *, reserved=()):
    """Personal: one full assignment. Independent: all eligible active full plans."""
    if mode not in (PERSONAL, INDEPENDENT) or bool(assignment) != (mode == PERSONAL):
        raise ValueError("Select one personal plan or the global speaker protocol.")
    sources = sorted((r for r in sources if mode == INDEPENDENT or r.pilot
                      or r.assignment == assignment), key=lambda r: r.take)
    if len({r.take for r in sources}) != len(sources):
        raise ValueError("Repeated take identifier.")
    pilot = [r for r in sources if r.pilot]
    exposed = {r.speaker for r in pilot}
    unavailable = exposed.union(reserved)
    excluded = defaultdict(int)
    eligible = []
    for r in sources:
        if r.pilot:
            excluded["pilot"] += 1
        elif r.speaker in reserved:
            excluded["reserved speaker"] += 1
        elif mode == INDEPENDENT and r.speaker in exposed:
            excluded["pilot speaker"] += 1
        elif r.status != "verified":
            excluded[r.status] += 1
        else:
            eligible.append(r)
    if mode == PERSONAL:
        if len({r.speaker for r in eligible}) != 1:
            raise ValueError("Select a full plan with verified takes from one active speaker.")
        mapping = _personal_roles(eligible, pilot)
        roles = tuple(mapping[r.day] for r in eligible)
    else:
        mapping = _speaker_roles(eligible)
        roles = tuple(mapping[r.speaker] for r in eligible)

    # Exact copies cannot bridge roles, even through a different WAV container.
    owners = {}
    for row in sources:
        if row.pilot or (mode == INDEPENDENT and row.speaker in unavailable):
            owners["pcm", row.pcm] = "excluded"
            owners["pcm", row.room] = "excluded"
    for r, role in zip(eligible, roles, strict=True):
        keys = [("pcm", r.pcm), ("pcm", r.room), ("run", r.run),
                ("session", r.assignment, r.day)]
        if mode == INDEPENDENT:
            keys.append(("speaker", r.speaker))
        if any(owners.setdefault(key, role) != role for key in keys):
            raise ValueError("Source overlap across partitions or with the development pilot.")
    if set(roles) != set(ROLES):
        raise ValueError("Three nonempty partitions required.")
    return Partition(mode, assignment or "global", tuple(eligible), roles,
                     tuple(sorted(excluded.items())), digest([asdict(r) for r in sources]))
