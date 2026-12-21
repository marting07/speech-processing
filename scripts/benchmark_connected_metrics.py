"""8.2: deterministic synthetic transcription, timing and silence checks."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_connected_hmm as prior
from speech_processing.recognition.connected_hmm import Segment, decode
from speech_processing.recognition.hmm import _score_continuous, _score_discrete
from speech_processing.recognition.sequence_metrics import Evaluation, align

PROTOCOL = "32c119e1ec681f81c4c8a8ab9b7376155666c171fe2fa6415592151a0ebf2800"
CONTROLS = "639535c102b8fd5d9cfd17093f192d95b7b95c29df97f62d0f05fa62624f05a3"
SEEDS = (8201, 8202, 8203, 8204)
OUTPUT = "connected_metrics_82.csv"


def verify():
    prior.verify()
    manifest = prior.DOCS/"connected_metrics_controls_82.sha256"
    if (prior.digest(manifest) != CONTROLS
            or prior.digest(prior.DOCS/"connected_metrics_protocol_82.md") != PROTOCOL):
        raise ValueError("Changed 8.2 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(prior.ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def exhaustive(a, b):
    """Enumerate complete alignments of tiny strings without reusing the DP."""
    if len(a) > 4 or len(b) > 4:
        raise ValueError("Reference enumeration limited to four tokens per side")
    if not a or not b:
        yield "D"*len(a)+"I"*len(b)
        return
    for prefix in exhaustive(a[:-1], b[:-1]):
        yield prefix+("C" if a[-1] == b[-1] else "S")
    for prefix in exhaustive(a[:-1], b):
        yield prefix+"D"
    for prefix in exhaustive(a, b[:-1]):
        yield prefix+"I"


def check_alignments():
    strings = [s for n in range(5) for s in product("ab", repeat=n)]
    for a, b in product(strings, repeat=2):
        # Enumeration visits diagonal, deletion and insertion in reverse trace order.
        oracle = min(exhaustive(a, b), key=lambda s: (len(s)-s.count("C"), -s.count("C")))
        actual = align(a, b)
        if ("".join(e.op for e in actual) != oracle
                or [e.reference for e in actual if e.reference is not None] != list(range(len(a)))
                or [e.hypothesis for e in actual if e.hypothesis is not None] != list(range(len(b)))):
            raise ArithmeticError("Edit alignment mismatch")
    return len(strings)**2


def sample(models, kind, states, rng):
    """Generate observations only. The generator's state IDs are not decoded symbols."""
    values = []
    for state in states:
        model = models[(*prior.WORDS, prior.SILENCE)[state//2]]
        j = state % 2
        if kind == "discrete":
            values.append(int(rng.random() >= model["b"][j, 0]))
        else:
            values.append(rng.normal(model["mu"][j], np.sqrt(model["var"][j])))
    return np.asarray(values)


def panel(models, kind, separable):
    for seed in ((None,) if separable else SEEDS):
        rng = None if separable else np.random.Generator(np.random.PCG64(seed))
        for labels in prior.examples():
            states, regions = prior.sequence(labels)
            if not separable and labels == (prior.SILENCE,):
                for n in range(1, 17):
                    yield sample(models, kind, states*n, rng), [Segment(prior.SILENCE, 0, n)]
                continue
            x = prior.observations(kind, states) if separable else sample(models, kind, states, rng)
            yield x, [Segment(*region) for region in regions]


def known_cuts(models, kind, x, intervals):
    """Diagnostic only: one isolated Forward decision for each supplied word interval."""
    score = _score_discrete if kind == "discrete" else _score_continuous
    labels = sorted(set(models)-{prior.SILENCE})
    segments = []
    for start, stop in intervals:
        values = [score(x[start:stop], models[w]) for w in labels]
        if not np.isfinite(max(values)):
            raise ArithmeticError("No isolated model accepted a known word interval")
        segments.append(Segment(labels[int(np.argmax(values))], start, stop))
    return segments


def fmt(rate):
    return "" if rate is None else f"{rate:.10g}"


def row(panel_name, kind, method, scores):
    result = dict(panel=panel_name, kind=kind, method=method, speech=scores.speech,
                  exact=scores.exact, sequence_accuracy=fmt(scores.sequence_accuracy),
                  no_path_speech=scores.no_path_speech)
    for name, counts in (("word", scores.words), ("char", scores.characters)):
        result.update({name+"_"+k: getattr(counts, k) for k in
                       ("reference", "correct", "substitutions", "deletions", "insertions")})
    result.update(wer=fmt(scores.words.rate), cer=fmt(scores.characters.rate))
    timing = dict(exact_bounds=scores.exact_bounds, start_mae=fmt(scores.start_mae),
                  stop_mae=fmt(scores.stop_mae), pause_frames=scores.pause_frames,
                  pause_false_frames=scores.pause_false_frames, quiet=scores.quiet,
                  no_path_quiet=scores.no_path_quiet, quiet_false=scores.quiet_false,
                  quiet_words=scores.quiet_words, quiet_frames=scores.quiet_frames,
                  quiet_false_frames=scores.quiet_false_frames)
    result.update(timing if method == "viterbi" else dict.fromkeys(timing, ""))
    return result


def evaluate(kind, separable):
    # The isolated Forward routines expect arrays, including for pi and a.
    models = {label: {k: np.asarray(v) for k, v in model.items()}
              for label, model in prior.models_for(kind, True, separable).items()}
    connected, isolated = Evaluation(), Evaluation()
    for x, reference in panel(models, kind, separable):
        result = decode(models, x, silence=prior.SILENCE)
        connected.add(reference, None if result is None else result.segments,
                      frames=len(x), silence=prior.SILENCE)
        intervals = [(s.start, s.stop) for s in reference if s.label != prior.SILENCE]
        if intervals:
            control = known_cuts(models, kind, x, intervals)
            isolated.add(reference, control, frames=len(x), silence=prior.SILENCE)
    repeats = 1 if separable else len(SEEDS)
    if (connected.speech != isolated.speech or connected.speech != 168*repeats
            or connected.words.reference != isolated.words.reference
            or connected.characters.reference != isolated.characters.reference
            or connected.quiet != (1 if separable else 16*repeats)):
        raise ArithmeticError("Unpaired panel totals")
    if separable and (connected.exact_bounds != connected.words.reference
                      or connected.pause_false_frames or connected.quiet_false or connected.no_path_quiet
                      or any(s.sequence_accuracy != 1 or s.words.rate or s.characters.rate
                             for s in (connected, isolated))):
        raise ArithmeticError("Separable control failed")
    name = "separable" if separable else "overlap"
    return row(name, kind, "viterbi", connected), row(name, kind, "known_cuts", isolated)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    print("Alignment parity:", check_alignments())
    rows = [r for separable in (True, False) for kind in prior.KINDS for r in evaluate(kind, separable)]
    verify()
    output.mkdir(mode=0o700)
    prior.write_csv(output/OUTPUT, rows)
    for r in rows:
        print(r["panel"], r["kind"], r["method"], "WER", r["wer"], "CER", r["cer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
