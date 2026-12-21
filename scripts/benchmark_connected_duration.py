"""8.5: paired word opening and duration experiments on frozen CV7 development panels."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import connected_digits_83 as digits
from experiments import connected_duration_85 as duration
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_digits as baseline
from scripts import benchmark_connected_insertions as prior
from scripts import benchmark_connected_metrics as metrics
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv
from speech_processing.recognition.connected_hmm import decode
from speech_processing.recognition.sequence_metrics import Evaluation

CONTROLS = "c0b9c58698168cf66c994a27b2009308f51e02c08401dfcc0c90d0083aefc89f"
PROTOCOL = "cf5ce362f878000c5b0c843dd006e8ffe6c519790f419b01bf4327f212c3cd4f"
OUTPUT = "connected_duration_85.csv"
NAMES = ("control", *duration.VARIANTS)


def verify():
    prior.verify()
    manifest = DOCS/"connected_duration_controls_85.sha256"
    corpus.require(digest(manifest) == CONTROLS
                   and digest(DOCS/"connected_duration_protocol_85.md") == PROTOCOL,
                   "Changed 8.5 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        corpus.require(digest(ROOT/name) == expected, f"Changed control: {name}")


def train_profile(training):
    lengths = {word: [] for word in digits.LABELS}
    for word, samples in training:
        lengths[word].append(len(corpus.features(samples)))
    corpus.require(all(len(v) == digits.TRAIN_PER_DIGIT for v in lengths.values()), "Training count mismatch")
    return duration.fit_lengths(lengths)


def measure(acoustics, profile, examples, gap, panel):
    scores = {(kind, name): Evaluation() for kind in acoustics.models for name in NAMES}
    gained, lost = Counter(), Counter()
    for samples, reference in examples:
        observations = acoustics.observations(samples)
        for kind, models in acoustics.models.items():
            x = observations[kind]
            results = {"control": decode(models, x, silence=digits.SILENCE)}
            results.update(duration.search(models, x, profile, silence=digits.SILENCE))
            exact = {}
            for name, result in results.items():
                key = kind, name
                score = scores[key]
                before = score.exact
                score.add(reference, None if result is None else result.segments,
                          frames=len(x), silence=digits.SILENCE)
                exact[name] = score.exact > before
                gained[key] += exact[name] and not exact["control"]
                lost[key] += exact["control"] and not exact[name]

    for (kind, name), score in scores.items():
        control = scores[kind, "control"]
        corpus.require(score.exact == control.exact+gained[kind, name]-lost[kind, name]
                       and score.words.reference == control.words.reference
                       and score.pause_frames == control.pause_frames, "Unpaired evaluation")
        row = dict(gap_ms=gap, **metrics.row(panel, kind, "viterbi", score))
        yield dict(row, variant=name, gained=gained[kind, name], lost=lost[kind, name])


def accept(rows, kind, name):
    """Apply the predeclared gates separately for each family; never pool replicas."""
    def select(variant):
        return {(r["panel"], r["gap_ms"]): r for r in rows if r["kind"] == kind and r["variant"] == variant}

    control, candidate = select("control"), select(name)
    expected = {(p, gap) for p in ("same_speaker", "repeat_cross_speaker") for gap in (0, 80, 240)}
    expected.update(("digital_zero", gap) for gap in (80, 240))
    corpus.require(control.keys() == candidate.keys() == expected, "Incomplete comparison")
    failures = set()
    for key, r in candidate.items():
        base = control[key]
        if r["no_path_speech"] or r["no_path_quiet"] or r["quiet_false"]:
            failures.add("path_or_silence")
        if not r["speech"]:
            continue
        delta = {op: r["word_"+op]-base["word_"+op] for op in ("insertions", "deletions", "substitutions")}
        if key == ("same_speaker", 0) and (delta["insertions"] >= 0 or sum(delta.values()) >= 0):
            failures.add("primary")
        if sum(delta.values()) > 0:
            failures.add("wer")
        if r["exact"] < base["exact"]:
            failures.add("exact")
        if 100*delta["deletions"] > r["word_reference"]:
            failures.add("deletions")
    return sorted(failures)


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, validation = digits.selection(selection, corpus.metadata(models))
    print("Verifying development recordings:", len(train), len(validation), flush=True)
    waves = corpus.validation_audio(archive, train+validation)
    training, train_full = baseline.prepare(train, waves[:len(train)])
    tokens, validation_full = baseline.prepare(validation, waves[len(train):])
    profile = train_profile(training)
    acoustics = digits.fit(training)
    rows = []
    for panel, groups in digits.groups(validation).items():
        for gap in (0, 80, 240):
            examples = (digits.join([tokens[i] for i in group], gap) for group in groups)
            rows.extend(measure(acoustics, profile, examples, gap, panel))
            print(panel, gap, "ms complete", flush=True)
    for gap in (80, 240):
        rows.extend(measure(acoustics, profile, [(np.zeros(8*gap), [])], gap, "digital_zero"))
    replay = [{k: v for k, v in r.items() if k not in ("variant", "gained", "lost")}
              for r in rows if r["variant"] == "control"]
    prior.parity(replay, train_full, validation_full)
    print("8.3 parity: 16/16")
    for kind in acoustics.models:
        for name in duration.VARIANTS:
            print(kind, name, accept(rows, kind, name) or "pass")
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/OUTPUT, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
