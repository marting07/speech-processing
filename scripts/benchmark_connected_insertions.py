"""8.4: paired full-loop and per-take diagnostics on pinned CV7 development data."""
import argparse
import csv
from pathlib import Path

from experiments import connected_digits_83 as digits
from experiments import connected_insertions_84 as audit
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_digits as prior
from scripts import benchmark_connected_metrics as metrics
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv

CONTROLS = "45f8580eff36a9edbb88f71293244fd11d9667dda9bf011a8efee22ac0a6a545"
PROTOCOL = "e74e75fdd061d48c09ad5e2f9e35ccf6c795e590cd9ee5dd3be75d15995497d6"
SUMMARY = "connected_insertions_84.csv"
EVENTS = "connected_events_84.csv"


def verify():
    prior.verify()
    manifest = DOCS/"connected_insertions_controls_84.sha256"
    corpus.require(digest(manifest) == CONTROLS
                   and digest(DOCS/"connected_insertions_protocol_84.md") == PROTOCOL,
                   "Changed 8.4 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        corpus.require(digest(ROOT/name) == expected, f"Changed control: {name}")


def parity(rows, train_full, validation_full):
    with (DOCS/prior.OUTPUT).open(newline="") as stream:
        baseline = [r for r in csv.DictReader(stream) if r["method"] == "viterbi"]
    replay = [dict({k: str(v) for k, v in row.items()}, train_full=str(train_full),
                   validation_full=str(validation_full)) for row in rows]
    corpus.require(len(replay) == 16 and replay == baseline, "8.3 Viterbi replay mismatch")


def measure(acoustics, tokens, cores, groups, gap, panel):
    pairs = {kind: (audit.Audit(), audit.Audit()) for kind in acoustics.models}
    for group in groups:
        parts = [tokens[i] for i in group]
        samples, reference = digits.join(parts, gap)
        observations = acoustics.observations(samples)
        labels = audit.regions(parts, [cores[i] for i in group], gap, reference,
                               len(observations["continuous"]))
        for kind, models in acoustics.models.items():
            audit.compare(*pairs[kind], models, observations[kind], reference, labels)
    for kind, (full, reset) in pairs.items():
        corpus.require(full.scores.words.reference == reset.scores.speech == sum(map(len, groups))
                       and full.scores.speech == len(groups)
                       and reset.available["pause"] == 0 and full.available["pause"] ==
                       (reset.scores.speech-full.scores.speech)*(gap//10), "Mismatched panels")
        yield kind, full, reset


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, validation = digits.selection(selection, corpus.metadata(models))
    print("Verifying development recordings:", len(train), len(validation), flush=True)
    waves = corpus.validation_audio(archive, train+validation)
    training, train_full = prior.prepare(train, waves[:len(train)])
    valid = waves[len(train):]
    tokens, validation_full = prior.prepare(validation, valid)
    cores = [audit.core(samples, cut) for samples, (_, cut) in zip(valid, tokens, strict=True)]
    corpus.require(cores.count(None) == validation_full, "Inconsistent fallback count")
    acoustics = digits.fit(training)
    summaries, events, replay = [], [], []
    for panel, groups in digits.groups(validation).items():
        for gap in (0, 80, 240):
            for kind, full, reset in measure(acoustics, tokens, cores, groups, gap, panel):
                replay.append(dict(gap_ms=gap, **metrics.row(panel, kind, "viterbi", full.scores)))
                for mode, result in (("joined", full), ("per_take", reset)):
                    key = dict(panel=panel, gap_ms=gap, kind=kind, mode=mode)
                    summary, rows = result.rows(key)
                    summaries.append(summary)
                    events.extend(rows)
            print(panel, gap, "ms complete", flush=True)
    parity(replay+prior.quiet(acoustics), train_full, validation_full)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/SUMMARY, summaries)
    write_csv(output/EVENTS, events)
    print("8.3 Viterbi parity: 16/16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
