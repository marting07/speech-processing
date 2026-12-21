"""8.7: paired digit grammar evaluation with digital silence and frozen C."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from experiments import connected_background_86 as background
from experiments import connected_digits_83 as digits
from experiments import connected_insertions_84 as audit
from experiments import connected_grammar_87 as grammar
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_background as base
from scripts import benchmark_connected_mixture as prior
from scripts import benchmark_connected_digits as baseline
from scripts import benchmark_connected_duration as duration
from scripts import benchmark_connected_metrics as metrics
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv
from speech_processing.recognition.sequence_metrics import Evaluation

CONTROLS = "260a083085e832f7293e98991d9c296b180898d8e3be36d2427dd0fd5a84bf08"
PROTOCOL = "3b7134c4f488633665ccb063418ca071d20f49d8071d310aef22c4b2e1a054c5"
OUTPUT = "connected_grammar_87.csv"


def verify():
    prior.verify()
    manifest = DOCS/"connected_grammar_controls_87.sha256"
    corpus.require(digest(manifest) == CONTROLS and digest(DOCS/"connected_grammar_protocol_87.md") == PROTOCOL,
                   "Changed 8.7 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        corpus.require(digest(ROOT/name) == expected, f"Changed control: {name}")


def parity(rows, stats):
    free = [r for r in rows if r["grammar"] == "free"]
    for file, actual, count in ((base.SELECTION, stats, 2), (prior.OUTPUT, free, 36)):
        with (DOCS/file).open(newline="") as stream:
            expected = [r for r in csv.DictReader(stream) if r.get("source", "digital") == "digital"]
        replay = [{k: str(r[k]) for k in expected[0]} for r in actual]
        corpus.require(len(replay) == count and replay == expected, "Digital replay mismatch")
    base.parity(free, stats[0]["fallback"], stats[1]["fallback"])


def words(path):
    if path is None:
        return None
    return tuple(s.label for s in path.segments if s.label != digits.SILENCE)


def measure(acoustics, profile, examples, gap, panel):
    scores = {(k, g, v): Evaluation() for k in acoustics.models
              for g in grammar.FORMATS for v in base.DECODERS}
    totals = {key: Counter() for key in scores}
    for samples, reference, masks in examples:
        for kind, x in acoustics.observations(samples).items():
            results = grammar.search(acoustics.models[kind], x, profile)
            exact = {}
            for g, paths in results.items():
                for v, path in paths.items():
                    key = kind, g, v
                    score, counts = scores[key], totals[key]
                    segments = None if path is None else path.segments
                    before = score.exact
                    score.add(reference, segments, frames=len(x), silence=digits.SILENCE)
                    exact[g, v] = score.exact > before
                    predicted = words(path)
                    counts["changed"] += predicted != words(results["free"][v])
                    if reference:
                        counts["covered"] += grammar.FORMATS[g].accepts(reference)
                        counts["length_correct"] += predicted is not None and len(predicted) == len(reference)
                    if masks and segments is not None:
                        counts.update(background.occupation(masks, segments, len(x)))
            for (g, v), correct in exact.items():
                counts = totals[kind, g, v]
                counts["gained"] += correct and not exact[g, "control"]
                counts["lost"] += exact[g, "control"] and not correct
                counts["recovered"] += correct and not exact["free", v]
                counts["regressed"] += exact["free", v] and not correct

    for (kind, g, v), score in scores.items():
        counts = totals[kind, g, v]
        ref = scores[kind, "free", v]
        corpus.require(score.exact == ref.exact+counts["recovered"]-counts["regressed"]
                       and score.words.reference == ref.words.reference
                       and score.pause_frames == ref.pause_frames and score.quiet_frames == ref.quiet_frames,
                       "Unpaired observations")
        fields = {r+s: counts[r+s] for r in background.REGIONS for s in ("_frames", "_silence")}
        row = metrics.row(panel, kind, "viterbi", score)
        yield dict(gap_ms=gap, **row, variant=v, source="digital", gained=counts["gained"],
                   lost=counts["lost"], recovered=counts["recovered"], regressed=counts["regressed"],
                   **fields, grammar=g, covered=counts["covered"], length_correct=counts["length_correct"],
                   changed=counts["changed"])


def failures(rows, kind, name):
    selected = [r for r in rows if r["kind"] == kind and r["variant"] == "C"
                and r["grammar"] in ("free", name)]
    pairs = {(r["panel"], r["gap_ms"], r["grammar"]): r for r in selected}
    expected = [(p, g) for p in ("same_speaker", "repeat_cross_speaker") for g in (0, 80, 240)]
    expected.extend([("digital_zero", 80), ("digital_zero", 240), ("recorded_background", 100)])
    corpus.require(len(selected) == 18 and set(pairs) == {(p, g, s) for p, g in expected
                                                         for s in ("free", name)}, "Incomplete panel")
    reasons = {"negative_control"} if name == "pairs" else set()
    for panel, gap in expected:
        ref, new = (pairs[panel, gap, s] for s in ("free", name))
        if new["no_path_speech"] or new["no_path_quiet"]:
            reasons.add("no_path")
        if panel == "recorded_background":
            if new["quiet_false"] > ref["quiet_false"]:
                reasons.add("background")
        elif panel == "digital_zero":
            if new["quiet_false"]:
                reasons.add("zero")
        else:
            if new["covered"] != new["speech"]:
                reasons.add("coverage")
            delta = sum(new["word_"+op]-ref["word_"+op] for op in ("insertions", "deletions", "substitutions"))
            if panel == "same_speaker" and gap == 0:
                if delta >= 0 or new["word_insertions"] >= ref["word_insertions"]:
                    reasons.add("primary")
            if delta > 0:
                reasons.add("wer")
            if new["exact"] < ref["exact"]:
                reasons.add("exact")
            if 100*(new["word_deletions"]-ref["word_deletions"]) > ref["word_reference"]:
                reasons.add("deletions")
    return sorted(reasons)


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, valid = digits.selection(selection, corpus.metadata(models))
    print("Verifying development recordings:", len(train), len(valid), flush=True)
    waves = corpus.validation_audio(archive, train+valid)
    training, _ = baseline.prepare(train, waves[:len(train)])
    _, train_stats = background.collect(waves[:len(train)], training)
    profile = duration.train_profile(training)
    acoustics = digits.fit(training)

    validation = waves[len(train):]
    tokens, _ = baseline.prepare(valid, validation)
    held, valid_stats = background.collect(validation, tokens)
    cores = [audit.core(x, cut) for x, (_, cut) in zip(validation, tokens, strict=True)]
    stats = [dict(split="train", **train_stats), dict(split="validation", **valid_stats)]
    rows = []
    for panel, groups in digits.groups(valid).items():
        for gap in (0, 80, 240):
            examples = base.joined(tokens, cores, groups, gap)
            rows.extend(measure(acoustics, profile, examples, gap, panel))
            print(panel, gap, "ms complete", flush=True)
    for gap in (80, 240):
        rows.extend(measure(acoustics, profile, [(np.zeros(8*gap), [], {})], gap, "digital_zero"))
    rows.extend(measure(acoustics, profile, ((b, [], {}) for b in held), 100, "recorded_background"))
    parity(rows, stats)
    print("Parity: 36/36 (8.6.1), 2/2 (8.6), 32/32 (8.5), 16/16 (8.3)")
    for kind in acoustics.models:
        for name in ("wide", "short", "pairs"):
            print(kind, name, failures(rows, kind, name) or "pass")
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/OUTPUT, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
