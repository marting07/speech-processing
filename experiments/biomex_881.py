"""8.8.1. Paced Spanish digit strings, independent of the 8.8 natural cohort."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import wave

import numpy as np

from experiments import frozen_digits_67 as corpus
from experiments import natural_digits_88 as natural
from experiments.frozen_digits_67 import LABELS, require

DOI = "10.17632/s7chktmb6x.1"
GROUPS = {"G04": 4, "G10": 10}
UNITS = {"seconds": 1, "samples": 16000, "htk": 10000000}
RATE = 16000
MAX_FRAMES = RATE*30
HASH = re.compile("[0-9a-f]{64}")


def decimate(samples):
    """Centered, unity-DC low-pass FIR. Retain samples 0, 2, ... on the original grid."""
    offset = np.arange(-80, 81, dtype=float)
    phase = np.pi*offset/80
    window = .42 + .5*np.cos(phase) + .08*np.cos(2*phase)
    cutoff = 2*3800/RATE
    ideal = np.full_like(offset, cutoff)
    np.divide(np.sin(np.pi*cutoff*offset), np.pi*offset, out=ideal, where=offset != 0)
    kernel = window*ideal
    kernel /= kernel.sum()
    padded = np.pad(samples, 80, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(kernel))[::2]
    return frames @ kernel


def read_pcm(path):
    data = corpus.profile._read_local_bytes(path, 2*MAX_FRAMES+65536, "Invalid WAV size")
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
                    == (RATE, 1, 2, "NONE"), "Expected mono PCM16 at 16 kHz")
            frames = wav.getnframes()
            require(1120 <= frames <= MAX_FRAMES, "Unsupported whole recording length")
            pcm = wav.readframes(frames)
            require(len(pcm) == 2*frames, "Truncated WAV")
            return pcm
    except (EOFError, wave.Error) as exc:
        raise ValueError("Invalid WAV") from exc


def transcript(raw, units, samples, group):
    """Strict interchange LAB; timestamps are validation metadata, never cuts."""
    words = []
    previous = 0
    for line in raw.decode("utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        if units == "tokens":
            require(len(fields) == 1, "Expected one label per line")
        else:
            require(units in UNITS and len(fields) == 3, "Unknown timed LAB layout")
            try:
                start, stop = map(float, fields[:2])
            except ValueError:
                raise ValueError("Invalid LAB timestamp") from None
            require(previous <= start < stop <= samples*UNITS[units]/RATE,
                    "Invalid LAB intervals")
            previous = stop
        label = fields[-1].lower()
        if label == "sil":
            continue
        if re.fullmatch("[0-9]", label):
            label = LABELS[int(label)]
        require(label in LABELS, "Unknown LAB token")
        words.append(label)
    require(len(words) == GROUPS[group], "Wrong digit count for paced series")
    return tuple(words)


@dataclass(frozen=True)
class Take:
    path: Path
    speaker: str
    group: str
    pcm_sha256: str
    lab_sha256: str
    units: str

    def read(self):
        pcm = read_pcm(self.path)
        raw = corpus.profile._read_local_bytes(self.path.with_suffix(".lab"), 65536, "Invalid LAB size")
        require(sha256(pcm).hexdigest() == self.pcm_sha256
                and sha256(raw).hexdigest() == self.lab_sha256, "Changed WAV or LAB")
        words = transcript(raw, self.units, len(pcm)//2, self.group)
        samples = decimate(np.frombuffer(pcm, dtype="<i2").astype(float)/32768)
        return samples, Reference(self.speaker, words)


@dataclass(frozen=True)
class Reference:
    speaker: str
    words: tuple[str, ...]


def preflight(ledger, expected, historical=(), *, prepare=False):
    raw = corpus.profile._read_local_bytes(ledger, 2**22, "Invalid BIOMEX ledger size")
    require(sha256(raw).hexdigest() == expected, "Changed BIOMEX ledger")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=natural._unique)
    flags = {"authorized", "adults_verified", "independent_of_cv7", "independent_of_natural"}
    require(isinstance(doc, dict) and set(doc) == flags | {"doi", "units", "rows"}
            and doc["doi"] == DOI and all(doc[k] is True for k in flags)
            and doc["units"] in (*UNITS, "tokens") and isinstance(doc["rows"], list),
            "Expected authorized, verified BIOMEX-DB v1 ledger")
    owners, sessions, sources, hashes = {}, {}, set(), set()
    for old in historical:
        owners[old["speaker"].casefold()] = "cv7"
        sources.add(old["clip"].casefold())
        hashes.add(old["pcm_sha256"])
    counts, names, slots, takes = Counter(), set(), set(), []
    common = {"speaker", "session", "source", "pcm_sha256", "split"}
    development = []
    for row in doc["rows"]:
        require(isinstance(row, dict) and row.get("split") in ("dev", "test"),
                "Expected dev or sealed test")
        split = row["split"]
        require(set(row) == (common if split == "test" else
                             common | {"stem", "lab_sha256", "group", "series", "verified"}),
                "Unexpected fields or exposed test information")
        require(all(natural._id(row[k]) for k in ("speaker", "session", "source")),
                "Missing global participant, session or source")
        speaker, session, source = (row[k].casefold() for k in ("speaker", "session", "source"))
        require(owners.setdefault(speaker, split) == split
                and sessions.setdefault(session, speaker) == speaker, "Participant or session overlap")
        if split == "dev":
            stem, group = row["stem"], row["group"]
            require(row["verified"] is True and group in tuple(GROUPS)
                    and natural._id(stem) and stem.casefold() not in names,
                    "Invalid development pair")
            series = row["series"]
            require(type(series) is int and 1 <= series <= 10
                    and (speaker, group, series) not in slots, "Invalid or duplicate series")
            slots.add((speaker, group, series))
            names.add(stem.casefold())
            counts[speaker, group] += 1
            development.append(row)
            if prepare:
                require(row["pcm_sha256"] is None and row["lab_sha256"] is None,
                        "Preparation expects null development hashes")
        require(source not in sources, "Duplicate source")
        sources.add(source)
    require(development and "test" in owners.values(), "Missing dev or sealed test")
    require(all(counts[speaker, g] == 10 for speaker, split in owners.items()
                if split == "dev" for g in GROUPS),
            "Each development speaker needs ten complete pairs per group")
    for row in doc["rows"]:
        if row["split"] == "dev" and prepare:
            path = ledger.parent/(row["stem"]+".wav")
            row["pcm_sha256"] = sha256(read_pcm(path)).hexdigest()
            lab = corpus.profile._read_local_bytes(path.with_suffix(".lab"), 65536, "Invalid LAB size")
            row["lab_sha256"] = sha256(lab).hexdigest()
        pcm = row["pcm_sha256"]
        require(isinstance(pcm, str) and HASH.fullmatch(pcm) and pcm not in hashes,
                "Duplicate or invalid PCM fingerprint")
        hashes.add(pcm)
        if row["split"] == "test":
            continue
        stem, group, lab = row["stem"], row["group"], row["lab_sha256"]
        require(isinstance(lab, str) and HASH.fullmatch(lab), "Invalid LAB digest")
        takes.append(Take(ledger.parent/(stem+".wav"), row["speaker"].casefold(),
                          group, pcm, lab, doc["units"]))
    for take in takes:
        take.read()
    return doc if prepare else takes


@dataclass(frozen=True)
class PacedBank:
    """Preserve the frozen MFCC profile and normalization beyond 8.8's length guard."""
    bank: object

    @property
    def models(self):
        return self.bank.models

    def observations(self, samples):
        require(560 <= len(samples) <= MAX_FRAMES//2, "Invalid paced recording")
        cfg = corpus.profile.PROFILE["extraction"]
        raw = corpus.profile.extract_with_config(samples, 8000, cfg).astype(np.float32)
        require(raw.shape == (1+(len(samples)-240)//80, 15) and np.isfinite(raw).all(),
                "Incomplete MFCC grid")
        x = (raw-self.bank.mean)/self.bank.scale
        return {"discrete": self.bank.symbols(x), "continuous": x}


def measure(bank, profile, takes):
    acoustic = PacedBank(bank)
    totals = {(group, kind, name): natural.Scores() for group in GROUPS
              for kind in ("discrete", "continuous") for name in ("control", "C")}
    for take in takes:
        samples, ref = take.read()
        paths = natural.recognize(acoustic, profile, samples, "free")
        for (kind, name), predicted in paths.items():
            totals[take.group, kind, name].add(ref, predicted, paths[kind, "C"])
    rows = []
    for (group, kind, name), score in totals.items():
        free = totals[group, kind, "C"]
        require(score.takes == free.takes == sum(t.group == group for t in takes)
                and score.words.reference == score.takes*GROUPS[group]
                and score.exact == free.exact+score.recovered-score.regressed, "Unpaired comparison")
        rows.append(dict(panel="biomex_paced", **score.row(group, kind, name)))
    return rows
