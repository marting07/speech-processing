"""8.3: paired development evaluation on joined real Spanish digit recordings."""
import argparse
from pathlib import Path

import numpy as np

from experiments import connected_digits_83 as digits
from experiments import frozen_digits_67 as corpus
from scripts import benchmark_connected_metrics as prior
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv
from speech_processing.recognition.connected_hmm import decode
from speech_processing.recognition.sequence_metrics import Evaluation

PROTOCOL = "2d4ae4d79dfce5242e0722c36e5205c5aff94d2fc90252746ab750ed887f990c"
CONTROLS = "ca13479067c1c4c12f877ffbf237ec9e9dacec5ecf88439acffeeda903d83026"
OUTPUT = "connected_digits_83.csv"


def verify():
    prior.verify()
    manifest = DOCS/"connected_digits_controls_83.sha256"
    if (digest(manifest) != CONTROLS
            or digest(DOCS/"connected_digits_protocol_83.md") != PROTOCOL):
        raise ValueError("Changed 8.3 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def prepare(rows, waves):
    tokens = []
    fallback = 0
    for row, samples in zip(rows, waves, strict=True):
        cut, _ = corpus.profile.energy_cut(samples)
        fallback += cut is None
        tokens.append((row["label"], samples if cut is None else cut))
    return tokens, fallback


def evaluate(acoustics, tokens, groups, gap_ms, panel):
    scores = {kind: (Evaluation(), Evaluation()) for kind in acoustics.models}
    for group in groups:
        samples, reference = digits.join([tokens[i] for i in group], gap_ms)
        observations = acoustics.observations(samples)
        for kind, models in acoustics.models.items():
            x = observations[kind]
            connected, isolated = scores[kind]
            result = decode(models, x, silence=digits.SILENCE)
            connected.add(reference, None if result is None else result.segments,
                          frames=len(x), silence=digits.SILENCE)
            intervals = [(s.start, s.stop) for s in reference]
            isolated.add(reference, prior.known_cuts(models, kind, x, intervals), frames=len(x))
    rows = []
    for kind, pair in scores.items():
        for method, score in zip(("viterbi", "known_cuts"), pair):
            corpus.require(score.speech == len(groups) and score.words.reference == sum(map(len, groups)),
                           "Unpaired observations")
            rows.append(dict(gap_ms=gap_ms, **prior.row(panel, kind, method, score)))
    return rows


def quiet(acoustics):
    rows = []
    for duration in (80, 240):
        for kind, x in acoustics.observations(np.zeros(8*duration)).items():
            score = Evaluation()
            result = decode(acoustics.models[kind], x, silence=digits.SILENCE)
            score.add([], None if result is None else result.segments, frames=len(x), silence=digits.SILENCE)
            rows.append(dict(gap_ms=duration, **prior.row("digital_zero", kind, "viterbi", score)))
    return rows


def run(models, selection, archive, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    train, validation = digits.selection(selection, corpus.metadata(models))
    panels = digits.groups(validation)
    print("Reading verified development audio:", len(train), len(validation), flush=True)
    waves = corpus.validation_audio(archive, train+validation)
    training, train_full = prepare(train, waves[:len(train)])
    tokens, validation_full = prepare(validation, waves[len(train):])
    print("Full-wave fallbacks:", train_full, validation_full, flush=True)
    acoustics = digits.fit(training)
    rows = []
    for panel, groups in panels.items():
        for gap in (0, 80, 240):
            block = evaluate(acoustics, tokens, groups, gap, panel)
            print(panel, gap, "WER:", *(r["wer"] for r in block), flush=True)
            rows.extend(block)
    rows.extend(quiet(acoustics))
    for r in rows:
        r.update(train_full=train_full, validation_full=validation_full)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/OUTPUT, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
