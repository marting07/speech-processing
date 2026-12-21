"""8.4: attribute frozen word-loop paths after decoding, never during search."""
from collections import Counter

import numpy as np

from experiments.connected_digits_83 import SILENCE
from experiments.frozen_digits_67 import profile, require
from speech_processing.recognition.connected_hmm import Segment, decode
from speech_processing.recognition.sequence_metrics import Evaluation

REGIONS = ("leading", "interior", "trailing", "full", "pause")
STATES = ("e1", "e2", "e3", "e4", "e5")


def core(samples, prepared):
    """Locate the energy interval relative to the actual (possibly clipped) crop."""
    if prepared is samples:
        return None
    trim = profile.PROFILE["trim"]
    spans = profile.detect_segments(
        samples, profile.RATE, method="energy", frame_ms=float(trim["frame_ms"]),
        hop_ms=float(trim["hop_ms"]), energy_threshold_ratio=trim["energy_threshold_ratio"])
    require(len(spans) == 1, "Expected a single energy span")
    start, stop = spans[0]
    pad = trim["pad_ms"]*profile.RATE//1000
    left = max(0, start-pad)
    require(np.array_equal(samples[left:stop+pad], prepared), "Inconsistent crop")
    return start-left, stop-left


def regions(tokens, cores, gap_ms, references, frames):
    """Classify centers on the original MFCC grid, including sub-hop crop offsets."""
    centers = 120+80*np.arange(frames)
    labels = np.full(frames, "pause", dtype=object)
    offset = 0
    for (_, samples), bounds, ref in zip(tokens, cores, references, strict=True):
        start, stop = centers.searchsorted([offset, offset+len(samples)])
        require((start, stop) == (ref.start, ref.stop), "Reference grid mismatch")
        if bounds is None:
            labels[start:stop] = "full"
        else:
            a, b = bounds
            require(0 <= a < b <= len(samples), "Invalid energy interval")
            i, j = centers.searchsorted([offset+a, offset+b])
            labels[start:i], labels[i:j], labels[j:stop] = "leading", "interior", "trailing"
        offset += len(samples)+gap_ms*8
    return labels


class Audit:
    def __init__(self):
        self.scores = Evaluation()
        self.available = Counter()
        self.counts = Counter()
        self.events = {op: Counter() for op in "CSI"}

    def add(self, reference, result, labels):
        segments = None if result is None else result.segments
        edits = self.scores.add(reference, segments, frames=len(labels), silence=SILENCE)
        self.available.update(labels)
        self.counts["frames"] += len(labels)
        n = 0
        if result is not None:
            require(len(result.path) == len(labels), "Incomplete state path")
            operations = [e.op for e in edits if e.hypothesis is not None]
            previous = None
            for s in segments:
                if s.label != SILENCE:
                    event = self.events[operations[n]]
                    event["words"] += 1
                    entry = ("initial" if previous is None else
                             "after_silence" if previous == SILENCE else "after_word")
                    event[entry] += 1
                    event["repeat"] += previous == s.label
                    event["start_"+labels[s.start]] += 1
                    event["center_"+labels[(s.start+s.stop-1)//2]] += 1
                    states = result.path[s.start:s.stop]
                    last = -1
                    for t, (word, state) in enumerate(states, s.start):
                        require(word == s.label and 0 <= state < len(STATES)
                                and state in (last, last+1), "Invalid state path")
                        last = state
                        event[STATES[state]] += 1
                        event["frames_"+labels[t]] += 1
                    require(last == len(STATES)-1, "Incomplete word")
                    event["frames"] += len(states)
                    n += 1
                previous = s.label
            require(n == len(operations), "Edit count mismatch")
        self.counts["zero" if n == 0 else "one" if n == 1 else "multiple"] += 1

    def rows(self, key):
        words = self.scores.words
        total = words.correct+words.substitutions+words.insertions
        require(sum(self.available.values()) == self.counts["frames"]
                and sum(self.counts[k] for k in ("zero", "one", "multiple")) == self.scores.speech,
                "Missing frame or sequence")
        summary = dict(key, sequences=self.scores.speech, exact=self.scores.exact,
                       no_path=self.scores.no_path_speech, reference=words.reference, emitted=total,
                       substitutions=words.substitutions, deletions=words.deletions, insertions=words.insertions,
                       **{k: self.counts[k] for k in ("zero", "one", "multiple", "frames")},
                       **{k: self.available[k] for k in REGIONS})
        events = []
        columns = ("words", "initial", "after_word", "after_silence", "repeat", "frames", *STATES)
        for op, count in zip("CSI", (words.correct, words.substitutions, words.insertions)):
            event = self.events[op]
            require(event["words"] == count == sum(event[k] for k in ("initial", "after_word", "after_silence"))
                    and sum(event[k] for k in STATES) == event["frames"], "Incomplete event accounting")
            data = {k: event[k] for k in columns}
            for prefix in ("start_", "center_", "frames_"):
                fields = {prefix+k: event[prefix+k] for k in REGIONS}
                require(sum(fields.values()) == (event["frames"] if prefix == "frames_" else count),
                        "Missing region")
                data.update(fields)
            events.append(dict(key, edit=op, **data))
        for region in REGIONS:
            require(sum(r["frames_"+region] for r in events) <= self.available[region],
                    "Overlapping word paths")
        return summary, events


def compare(full, reset, models, observations, reference, labels):
    result = decode(models, observations, silence=SILENCE)
    full.add(reference, result, labels)
    # No target count or forced transcript, even in the known-interval control.
    for s in reference:
        x = observations[s.start:s.stop]
        single = decode(models, x, silence=SILENCE)
        reset.add([Segment(s.label, 0, len(x))], single, labels[s.start:s.stop])
