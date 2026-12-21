"""Edit alignment and frame-level evaluation for connected words, independent of decoding."""
from dataclasses import dataclass, field
from numbers import Integral
from unicodedata import normalize

from .connected_hmm import Segment


@dataclass(frozen=True)
class Edit:
    """C = correct, S = substitution, D = deletion, I = insertion."""
    op: str
    reference: int | None
    hypothesis: int | None


def align(reference, hypothesis) -> tuple[Edit, ...]:
    """Minimize edits, then maximize matches, then prefer diagonal, D, I."""
    # Each score is (distance, negative matches). Keep two rows plus byte backpointers.
    width = len(hypothesis)+1
    previous = [(j, 0) for j in range(width)]
    trace = [bytearray(b"I"*width)]
    for a in reference:
        row = [(previous[0][0]+1, 0)]
        steps = bytearray(b"D")
        for j, b in enumerate(hypothesis, 1):
            same = a == b
            diagonal = (previous[j-1][0]+(not same), previous[j-1][1]-same)
            deletion = (previous[j][0]+1, previous[j][1])
            insertion = (row[-1][0]+1, row[-1][1])
            best = min(diagonal, deletion, insertion)
            row.append(best)
            if best == diagonal:
                steps.append(ord("C" if same else "S"))
            else:
                steps.append(ord("D" if best == deletion else "I"))
        trace.append(steps)
        previous = row

    i, j = len(reference), len(hypothesis)
    edits = []
    while i or j:
        op = chr(trace[i][j])
        i -= op != "I"
        j -= op != "D"
        edits.append(Edit(op, i if op != "I" else None, j if op != "D" else None))
    return tuple(reversed(edits))


@dataclass
class Counts:
    correct: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    def add(self, edits):
        for e in edits:
            if e.op == "C":
                self.correct += 1
            elif e.op == "S":
                self.substitutions += 1
            elif e.op == "D":
                self.deletions += 1
            elif e.op == "I":
                self.insertions += 1
            else:
                raise ValueError("Unknown edit operation")

    @property
    def reference(self):
        return self.correct+self.substitutions+self.deletions

    @property
    def rate(self):
        errors = self.substitutions+self.deletions+self.insertions
        return errors/self.reference if self.reference else None


def _words(segments, frames, silence):
    words = []
    previous = 0
    for segment in segments:
        if not isinstance(segment, Segment):
            raise ValueError("Expected frame segments")
        label, start, stop = segment.label, segment.start, segment.stop
        if (not isinstance(label, str) or not label or any(c.isspace() for c in label)
                or any(not isinstance(n, Integral) or isinstance(n, bool) for n in (start, stop))
                or not previous <= start < stop <= frames):
            raise ValueError("Expected ordered, non-overlapping tokens within the recording")
        label = normalize("NFC", label)
        if label != silence:
            words.append(Segment(label, int(start), int(stop)))
        previous = stop
    return words


def _silence_overlap(reference, hypothesis):
    """Predicted speech outside reference word intervals. Both lists are disjoint."""
    covered = sum(s.stop-s.start for s in hypothesis)
    i = j = 0
    while i < len(reference) and j < len(hypothesis):
        r, h = reference[i], hypothesis[j]
        covered -= max(0, min(r.stop, h.stop)-max(r.start, h.start))
        if r.stop <= h.stop:
            i += 1
        else:
            j += 1
    return covered


@dataclass
class Evaluation:
    """Corpus totals. Pure silence is excluded from speech edit and boundary scores."""
    words: Counts = field(default_factory=Counts)
    characters: Counts = field(default_factory=Counts)
    speech: int = 0
    exact: int = 0
    no_path_speech: int = 0
    start_error: int = 0
    stop_error: int = 0
    exact_bounds: int = 0
    pause_frames: int = 0
    pause_false_frames: int = 0
    quiet: int = 0
    quiet_false: int = 0
    quiet_words: int = 0
    quiet_frames: int = 0
    quiet_false_frames: int = 0
    no_path_quiet: int = 0

    def add(self, reference, hypothesis, *, frames: int, silence: str | None = None):
        """Add one recording. Gaps denote silence; None means no complete hypothesis."""
        if not isinstance(frames, Integral) or isinstance(frames, bool) or frames <= 0:
            raise ValueError("Expected a positive frame count")
        if silence is not None:
            if not isinstance(silence, str) or not silence or any(c.isspace() for c in silence):
                raise ValueError("Expected a single silence label")
            silence = normalize("NFC", silence)
        ref = _words(reference, frames, silence)
        hyp = _words(() if hypothesis is None else hypothesis, frames, silence)
        false_frames = _silence_overlap(ref, hyp)
        if not ref:
            self.quiet += 1
            self.quiet_false += bool(hyp)
            self.quiet_words += len(hyp)
            self.quiet_frames += int(frames)
            self.quiet_false_frames += false_frames
            self.no_path_quiet += hypothesis is None
            return ()

        truth = tuple(s.label for s in ref)
        predicted = tuple(s.label for s in hyp)
        edits = align(truth, predicted)
        self.words.add(edits)
        self.characters.add(align("".join(truth), "".join(predicted)))
        self.speech += 1
        self.exact += truth == predicted
        self.no_path_speech += hypothesis is None
        self.pause_frames += int(frames)-sum(s.stop-s.start for s in ref)
        self.pause_false_frames += false_frames
        for edit in edits:
            if edit.op == "C":
                r, h = ref[edit.reference], hyp[edit.hypothesis]
                self.start_error += abs(h.start-r.start)
                self.stop_error += abs(h.stop-r.stop)
                self.exact_bounds += r.start == h.start and r.stop == h.stop
        return edits

    @property
    def sequence_accuracy(self):
        return self.exact/self.speech if self.speech else None

    @property
    def start_mae(self):
        return self.start_error/self.words.correct if self.words.correct else None

    @property
    def stop_mae(self):
        return self.stop_error/self.words.correct if self.words.correct else None
