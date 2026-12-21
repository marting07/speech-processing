"""8.6: frozen word loops with digital or learned background silence."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from experiments import connected_background_86 as background
from experiments import connected_digits_83 as digits
from experiments import connected_duration_85 as duration
from experiments import connected_insertions_84 as audit
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_digits as baseline
from scripts import benchmark_connected_duration as prior
from scripts import benchmark_connected_insertions as insertions
from scripts import benchmark_connected_metrics as metrics
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv
from speech_processing.recognition.connected_hmm import decode
from speech_processing.recognition.sequence_metrics import Evaluation

CONTROLS = "03cc508a07d35b53e042330c8e4480528f2dfd7036aa8db9a185675584f0f115"
PROTOCOL = "9c2a4966cc202aa63b2d5be6edfee579d54288ef37e2bbabae8b43c24519b293"
OUTPUT = "connected_background_86.csv"
SELECTION = "connected_background_selection_86.csv"
DECODERS = ("control", "C")
SOURCES = ("digital", "learned")


def verify():
    prior.verify()
    manifest = DOCS/"connected_background_controls_86.sha256"
    corpus.require(digest(manifest) == CONTROLS
                   and digest(DOCS/"connected_background_protocol_86.md") == PROTOCOL,
                   "Changed 8.6 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        corpus.require(digest(ROOT/name) == expected, f"Changed control: {name}")


def parity(rows, train_full, validation_full):
    with (DOCS/prior.OUTPUT).open(newline="") as stream:
        expected = [r for r in csv.DictReader(stream) if r["variant"] in DECODERS]
    actual = [{k: str(r[k]) for k in expected[0]} for r in rows
              if r["source"] == "digital" and r["panel"] != "recorded_background"]
    corpus.require(len(actual) == 32 and actual == expected, "8.5 replay mismatch")
    replay = [{k: v for k, v in r.items() if k not in ("variant", "gained", "lost")}
              for r in actual if r["variant"] == "control"]
    insertions.parity(replay, train_full, validation_full)


def paths(models, x, profile):
    return {"control": decode(models, x, silence=digits.SILENCE),
            **duration.search(models, x, profile, silence=digits.SILENCE,
                              variants={"C": duration.VARIANTS["C"]})}


def joined(tokens, cores, groups, gap):
    for ids in groups:
        parts = [tokens[i] for i in ids]
        samples, reference = digits.join(parts, gap)
        frames = 1+(len(samples)-240)//80
        masks = background.scoring_masks(parts, [cores[i] for i in ids], gap, reference, frames)
        yield samples, reference, masks


def measure(acoustics, learned, profile, examples, gap, panel):
    banks = {"digital": acoustics.models, "learned": learned}
    scores = {(kind, source, name): Evaluation() for kind in acoustics.models
              for source in SOURCES for name in DECODERS}
    totals = {key: Counter() for key in scores}
    for samples, reference, masks in examples:
        for kind, x in acoustics.observations(samples).items():
            exact = {}
            for source, bank in banks.items():
                for name, result in paths(bank[kind], x, profile).items():
                    key = kind, source, name
                    score, counts = scores[key], totals[key]
                    before = score.exact
                    segments = None if result is None else result.segments
                    score.add(reference, segments, frames=len(x), silence=digits.SILENCE)
                    exact[source, name] = score.exact > before
                    # Historical 8.5 comparison and the new same-decoder contrast.
                    counts["gained"] += exact[source, name] and not exact[source, "control"]
                    counts["lost"] += exact[source, "control"] and not exact[source, name]
                    counts["recovered"] += exact[source, name] and not exact["digital", name]
                    counts["regressed"] += exact["digital", name] and not exact[source, name]
                    if masks and segments is not None:
                        counts.update(background.occupation(masks, segments, len(x)))

    for (kind, source, name), score in scores.items():
        counts = totals[kind, source, name]
        ref = scores[kind, "digital", name]
        corpus.require(score.exact == ref.exact+counts["recovered"]-counts["regressed"]
                       and score.words.reference == ref.words.reference
                       and score.quiet_frames == ref.quiet_frames
                       and score.pause_frames == ref.pause_frames, "Unpaired recordings")
        row = metrics.row(panel, kind, "viterbi", score)
        fields = {r+suffix: counts[r+suffix] for r in background.REGIONS
                  for suffix in ("_frames", "_silence")}
        yield dict(gap_ms=gap, **row, variant=name, source=source, gained=counts["gained"],
                   lost=counts["lost"], recovered=counts["recovered"], regressed=counts["regressed"], **fields)


def failures(rows, kind, variant):
    pairs = {(r["panel"], r["gap_ms"], r["source"]): r for r in rows
             if r["kind"] == kind and r["variant"] == variant}
    expected = [(p, g) for p in ("same_speaker", "repeat_cross_speaker") for g in (0, 80, 240)]
    expected.extend([("digital_zero", 80), ("digital_zero", 240), ("recorded_background", 100)])
    corpus.require(set(pairs) == {(p, g, s) for p, g in expected for s in SOURCES}, "Incomplete panel")
    reasons = set()
    for panel, gap in expected:
        base, new = (pairs[panel, gap, s] for s in SOURCES)
        if new["no_path_speech"] or new["no_path_quiet"]:
            reasons.add("no_path")
        if panel == "recorded_background":
            if new["quiet_false"] >= base["quiet_false"]:
                reasons.add("background")
        elif panel == "digital_zero":
            if new["quiet_false"]:
                reasons.add("zero")
        else:
            if sum(new["word_"+op]-base["word_"+op] for op in ("insertions", "deletions", "substitutions")) > 0:
                reasons.add("wer")
            if new["exact"] < base["exact"]:
                reasons.add("exact")
            for num, den in (("word_deletions", "word_reference"), ("pause_false_frames", "pause_frames"),
                             ("onset_silence", "onset_frames"), ("offset_silence", "offset_frames")):
                corpus.require(base[den] == new[den], "Mismatched exposure")
                if 100*(new[num]-base[num]) > base[den]:
                    reasons.add(num)
    return sorted(reasons)


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, valid = digits.selection(selection, corpus.metadata(models))
    print("Verifying development recordings:", len(train), len(valid), flush=True)
    waves = corpus.validation_audio(archive, train+valid)
    training, train_full = baseline.prepare(train, waves[:len(train)])
    blocks, train_stats = background.collect(waves[:len(train)], training)
    print("Training background:", train_stats, flush=True)
    profile = prior.train_profile(training)
    acoustics = digits.fit(training)
    learned = background.fit_background(acoustics, blocks)

    validation = waves[len(train):]
    tokens, valid_full = baseline.prepare(valid, validation)
    held, valid_stats = background.collect(validation, tokens)
    corpus.require(len(held) > 0, "No validation background")
    print("Validation background:", valid_stats, flush=True)
    cores = [audit.core(x, cut) for x, (_, cut) in zip(validation, tokens, strict=True)]
    rows = []
    for panel, groups in digits.groups(valid).items():
        for gap in (0, 80, 240):
            examples = joined(tokens, cores, groups, gap)
            rows.extend(measure(acoustics, learned, profile, examples, gap, panel))
            print(panel, gap, "ms complete", flush=True)
    for gap in (80, 240):
        rows.extend(measure(acoustics, learned, profile, [(np.zeros(8*gap), [], {})], gap, "digital_zero"))
    rows.extend(measure(acoustics, learned, profile, ((b, [], {}) for b in held), 100, "recorded_background"))
    parity(rows, train_full, valid_full)
    print("Parity: 32/32 (8.5), 16/16 (8.3)")
    for kind in acoustics.models:
        for name in DECODERS:
            print(kind, name, failures(rows, kind, name) or "pass")
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/OUTPUT, rows)
    write_csv(output/SELECTION, [dict(split="train", **train_stats), dict(split="validation", **valid_stats)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
