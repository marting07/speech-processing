"""Natural Spanish digit strings: private inputs, frozen search, no word cuts."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from experiments import connected_digits_83 as digits
from experiments import connected_duration_85 as duration
from experiments import connected_grammar_87 as grammar
from experiments import frozen_digits_67 as corpus
from experiments.frozen_digits_67 import require
from speech_processing.recognition.connected_hmm import decode
from speech_processing.recognition.sequence_metrics import Counts, align


def bank_digest(bank, profile):
    """Canonical digest of both acoustic banks and the duration parameters."""
    h = sha256()

    def add(name, value):
        array = np.ascontiguousarray(value, dtype="<f8")
        require(np.isfinite(array).all(), "Nonfinite frozen parameter")
        h.update(json.dumps([name, array.shape]).encode())
        h.update(array.tobytes())

    for name in ("mean", "scale", "codebook"):
        add(name, getattr(bank, name))
    for family, models in sorted(bank.models.items()):
        for label, model in sorted(models.items()):
            for name, value in sorted(model.items()):
                add((family, label, name), value)
    for label, values in sorted(profile.items()):
        add(label, values)
    return h.hexdigest()


TASKS = {"free": None, "wide": (1, 6), "short": (2, 4)}
SPEEDS = ("slow", "normal", "fast")
GROUPS = ("all", *SPEEDS, "paused", "unpaused", "repeat", "nonrepeat")
COMMON = {"speaker", "session", "source", "pcm_sha256", "split"}
DEV = {"wav", "words", "speed", "pause", "verified"}


@dataclass(frozen=True)
class Take:
    path: Path
    pcm_sha256: str
    speaker: str
    words: tuple[str, ...]
    speed: str
    pause: bool

    def groups(self):
        repeated = any(a == b for a, b in zip(self.words, self.words[1:]))
        return ("all", self.speed, "paused" if self.pause else "unpaused",
                "repeat" if repeated else "nonrepeat")

    def samples(self):
        data = corpus.profile._read_local_bytes(self.path, corpus.profile.MAX_AUDIO_BYTES,
                                                "Invalid development WAV size")
        pcm = corpus.profile._read_wav(data)
        require(len(pcm) >= 2*560 and sha256(pcm).hexdigest() == self.pcm_sha256,
                "Short or mismatched development PCM")
        return np.frombuffer(pcm, dtype="<i2").astype(float)/32768


def _unique(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate manifest key")
    return dict(pairs)


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)


def preflight(path, expected_sha256, historical=()):
    """Check the entire split ledger before opening any development recording."""
    raw = corpus.profile._read_local_bytes(path, 16*1024**2, "Invalid ledger size")
    require(sha256(raw).hexdigest() == expected_sha256, "Changed natural ledger")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    keys = {"protocol", "authorized", "independent_of_cv7", "provenance", "task", "rows"}
    require(isinstance(doc, dict) and set(doc) == keys and doc["protocol"] == "natural-es-8.8"
            and doc["authorized"] is True and doc["independent_of_cv7"] is True
            and _id(doc["provenance"]), "Expected authorized independent natural Spanish data")
    task = doc["task"]
    require(isinstance(task, str) and task in TASKS and isinstance(doc["rows"], list),
            "Invalid task or ledger")
    owners = {key: {} for key in ("speaker", "session", "source")}
    hashes, files, takes = set(), set(), []
    for old in historical:
        owners["speaker"][old["speaker"].casefold()] = "cv7"
        owners["source"][old["clip"].casefold()] = "cv7"
        hashes.add(old["pcm_sha256"])
    reserved = False
    for row in doc["rows"]:
        require(isinstance(row, dict) and row.get("split") in ("train", "dev", "test"),
                "Invalid split")
        split = row["split"]
        reserved |= split == "test"
        require(set(row) == (COMMON | DEV if split == "dev" else COMMON),
                "Only development may supply audio and references")
        for key, mapping in owners.items():
            require(_id(row[key]) and mapping.setdefault(row[key].casefold(), split) == split,
                    "Missing identity or split leakage")
        fingerprint = row["pcm_sha256"]
        require(isinstance(fingerprint, str) and re.fullmatch("[a-f0-9]{64}", fingerprint)
                and fingerprint not in hashes, "Missing or duplicate PCM digest")
        hashes.add(fingerprint)
        if split != "dev":
            continue
        name, words = row["wav"], row["words"]
        require(_id(name) and name.endswith(".wav") and name.casefold() not in files,
                "Expected unique local WAV basenames")
        files.add(name.casefold())
        require(row["verified"] is True and isinstance(row["pause"], bool)
                and row["speed"] in SPEEDS, "Unverified take or missing annotations")
        require(isinstance(words, list) and len(words) >= 2 and all(w in digits.LABELS for w in words),
                "Expected a verified sequence of Spanish digit words")
        if TASKS[task]:
            low, high = TASKS[task]
            require(low <= len(words) <= high, "Reference outside the declared task")
        takes.append(Take(path.parent/name, fingerprint, row["speaker"].casefold(),
                          tuple(words), row["speed"], row["pause"]))
    require(takes and reserved, "Need development and a sealed test partition")
    return task, takes


def searches(task, kind):
    names = ["control", "C"]
    if task != "free":
        names.append("C_wide")
    if task == "short" and kind == "continuous":
        names.append("C_short")
    return names


def recognize(bank, profile, samples, task="free"):
    """One waveform in, no transcript, timing, speaker or per-take format."""
    require(task in TASKS, "Unknown task")
    output = {}
    for kind, x in bank.observations(samples).items():
        models = bank.models[kind]
        paths = {"control": decode(models, x, silence=digits.SILENCE),
                 **duration.search(models, x, profile, silence=digits.SILENCE,
                                   variants={"C": duration.VARIANTS["C"]})}
        free = paths["C"]
        product = None
        for name in searches(task, kind)[2:]:
            fmt = name.removeprefix("C_")
            if free is None or grammar.FORMATS[fmt].accepts(free.segments):
                paths[name] = free
            else:
                if product is None:
                    product = grammar.bounded(models, x, profile)
                paths[name] = product[fmt]["C"]
        for name, result in paths.items():
            output[kind, name] = None if result is None else tuple(
                s.label for s in result.segments if s.label != digits.SILENCE)
    return output


@dataclass
class Scores:
    words: Counts = field(default_factory=Counts)
    chars: Counts = field(default_factory=Counts)
    speakers: set = field(default_factory=set)
    vocabulary: set = field(default_factory=set)
    takes: int = 0
    exact: int = 0
    length_correct: int = 0
    no_path: int = 0
    silence: int = 0
    recovered: int = 0
    regressed: int = 0

    def add(self, take, predicted, free):
        truth = take.words
        self.speakers.add(take.speaker)
        self.vocabulary.update(truth)
        self.takes += 1
        self.no_path += predicted is None
        self.silence += predicted == ()
        self.exact += predicted == truth
        self.length_correct += predicted is not None and len(predicted) == len(truth)
        self.recovered += predicted == truth and free != truth
        self.regressed += predicted != truth and free == truth
        self.words.add(align(truth, predicted or ()))
        self.chars.add(align("".join(truth), "".join(predicted or ())))

    def row(self, group, kind, name):
        return dict(group=group, kind=kind, decoder=name, takes=self.takes, speakers=len(self.speakers),
                    digits_covered=len(self.vocabulary), exact=self.exact, length_correct=self.length_correct,
                    no_path=self.no_path, silence=self.silence, recovered=self.recovered,
                    regressed=self.regressed, reference=self.words.reference, correct=self.words.correct,
                    substitutions=self.words.substitutions, deletions=self.words.deletions,
                    insertions=self.words.insertions, wer=self.words.rate, char_reference=self.chars.reference,
                    char_errors=self.chars.reference-self.chars.correct+self.chars.insertions, cer=self.chars.rate)


def measure(bank, profile, task, takes):
    scores = {(g, k, n): Scores() for g in GROUPS for k in ("discrete", "continuous")
              for n in searches(task, k)}
    for take in takes:
        paths = recognize(bank, profile, take.samples(), task)
        for group in take.groups():
            for (kind, name), prediction in paths.items():
                scores[group, kind, name].add(take, prediction, paths[kind, "C"])
    rows = []
    for (group, kind, name), score in scores.items():
        free = scores[group, kind, "C"]
        require(score.takes == free.takes and score.words.reference == free.words.reference
                and score.exact == free.exact+score.recovered-score.regressed, "Unpaired results")
        rows.append(dict(task=task, **score.row(group, kind, name)))
    return rows
