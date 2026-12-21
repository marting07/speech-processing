"""8.6.1: one fixed mixture, paired with both frozen silence emissions."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from experiments import connected_background_86 as background
from experiments import connected_digits_83 as digits
from experiments import connected_insertions_84 as audit
from experiments import connected_mixture_861 as mixture
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_background as prior
from scripts import benchmark_connected_digits as baseline
from scripts import benchmark_connected_duration as duration
from scripts import benchmark_connected_metrics as metrics
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv
from speech_processing.recognition.sequence_metrics import Evaluation

CONTROLS = "300e1f341b32b4fa5331666407e05875f26824551fd7d32858fee4b6a53b0447"
PROTOCOL = "56038c768423dd8c32268c2e64bb2273af916fc325da3b056f27e681addfd89a"
OUTPUT = "connected_mixture_861.csv"
SOURCES = (*prior.SOURCES, "mixed")


def verify():
    prior.verify()
    manifest = DOCS/"connected_mixture_controls_861.sha256"
    corpus.require(digest(manifest) == CONTROLS and digest(DOCS/"connected_mixture_protocol_861.md") == PROTOCOL,
                   "Changed 8.6.1 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        corpus.require(digest(ROOT/name) == expected, f"Changed control: {name}")


def parity(rows, stats):
    original = [row for row in rows if row["source"] in prior.SOURCES]
    for name, actual, count in ((prior.SELECTION, stats, 2), (prior.OUTPUT, original, 72)):
        with (DOCS/name).open(newline="") as stream:
            expected = list(csv.DictReader(stream))
        replay = [{k: str(v) for k, v in r.items()} for r in actual]
        corpus.require(len(replay) == count and replay == expected, "8.6 replay mismatch")
    prior.parity(original, stats[0]["fallback"], stats[1]["fallback"])


def measure(acoustics, learned, profile, examples, gap, panel):
    scores = {(kind, source, name): Evaluation() for kind in acoustics.models
              for source in SOURCES for name in prior.DECODERS}
    totals = {key: Counter() for key in scores}
    for samples, reference, masks in examples:
        for kind, x in acoustics.observations(samples).items():
            digital = acoustics.models[kind]
            results = {"digital": prior.paths(digital, x, profile),
                       "learned": prior.paths(learned[kind], x, profile),
                       "mixed": mixture.paths(digital, learned[kind][digits.SILENCE], x, profile)}
            exact = {}
            for source, paths in results.items():
                for name, path in paths.items():
                    key = (kind, source, name)
                    score = scores[key]
                    before = score.exact
                    segments = None if path is None else path.segments
                    score.add(reference, segments, frames=len(x), silence=digits.SILENCE)
                    exact[source, name] = score.exact > before
                    if masks and segments is not None:
                        totals[key].update(background.occupation(masks, segments, len(x)))
            for (source, name), correct in exact.items():
                counts = totals[kind, source, name]
                counts["gained"] += correct and not exact[source, "control"]
                counts["lost"] += exact[source, "control"] and not correct
                counts["recovered"] += correct and not exact["digital", name]
                counts["regressed"] += exact["digital", name] and not correct

    for (kind, source, name), score in scores.items():
        counts = totals[kind, source, name]
        ref = scores[kind, "digital", name]
        corpus.require(score.exact == ref.exact+counts["recovered"]-counts["regressed"]
                       and score.words.reference == ref.words.reference
                       and score.pause_frames == ref.pause_frames and score.quiet_frames == ref.quiet_frames,
                       "Unpaired observations")
        fields = {r+suffix: counts[r+suffix] for r in background.REGIONS
                  for suffix in ("_frames", "_silence")}
        row = metrics.row(panel, kind, "viterbi", score)
        yield dict(gap_ms=gap, **row, variant=name, source=source, gained=counts["gained"],
                   lost=counts["lost"], recovered=counts["recovered"], regressed=counts["regressed"], **fields)


def failures(rows, kind, variant):
    # Map the candidate to the slot used by 8.6's unmodified digital-vs-learned gates.
    paired = [r if r["source"] == "digital" else dict(r, source="learned")
              for r in rows if r["source"] in ("digital", "mixed")]
    return prior.failures(paired, kind, variant)


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, valid = digits.selection(selection, corpus.metadata(models))
    print("Verifying development recordings:", len(train), len(valid), flush=True)
    waves = corpus.validation_audio(archive, train+valid)
    training, _ = baseline.prepare(train, waves[:len(train)])
    blocks, train_stats = background.collect(waves[:len(train)], training)
    print("Training background blocks:", len(blocks), flush=True)
    profile = duration.train_profile(training)
    acoustics = digits.fit(training)
    learned = background.fit_background(acoustics, blocks)

    validation = waves[len(train):]
    tokens, _ = baseline.prepare(valid, validation)
    held, valid_stats = background.collect(validation, tokens)
    cores = [audit.core(x, cut) for x, (_, cut) in zip(validation, tokens, strict=True)]
    stats = [dict(split="train", **train_stats), dict(split="validation", **valid_stats)]
    rows = []
    for panel, groups in digits.groups(valid).items():
        for gap in (0, 80, 240):
            examples = prior.joined(tokens, cores, groups, gap)
            rows.extend(measure(acoustics, learned, profile, examples, gap, panel))
            print(panel, gap, "ms complete", flush=True)
    for gap in (80, 240):
        rows.extend(measure(acoustics, learned, profile, [(np.zeros(8*gap), [], {})], gap, "digital_zero"))
    rows.extend(measure(acoustics, learned, profile, ((b, [], {}) for b in held), 100, "recorded_background"))
    parity(rows, stats)
    print("Parity: 72/72 and 2/2 (8.6), 32/32 (8.5), 16/16 (8.3)")
    for kind in acoustics.models:
        for name in prior.DECODERS:
            print(kind, name, failures(rows, kind, name) or "pass")
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/OUTPUT, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
