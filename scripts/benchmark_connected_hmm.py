"""8.1: exact path parity and segment recovery on synthetic observations only."""
import argparse
from itertools import product
from math import isclose, log, pi
from pathlib import Path

import numpy as np

from scripts import benchmark_transformation_closure as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from speech_processing.recognition.connected_hmm import decode

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/"docs/recognition"
PROTOCOL = "cef0b1cc2dc46f4bbcc53ce798591316bb38a507a3f7d4fd98174ee2d43221ec"
CONTROLS = "8226739be6018623315b656a471075053e425ab20d3ff28d9336a8b711936cb8"
WORDS = ("tres", "uno")
SILENCE = "sil"
KINDS = ("discrete", "continuous")


def verify():
    prior.verify()
    manifest = DOCS/"connected_hmm_controls_81.sha256"
    if digest(manifest) != CONTROLS or digest(DOCS/"connected_hmm_protocol_81.md") != PROTOCOL:
        raise ValueError("Changed 8.1 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def exhaustive(models, x, silence, exit_prob=.4, end_prob=.25):
    """Visit every legal arc sequence, directly from probabilities, for tiny cases."""
    if not 1 <= len(x) <= 6:
        raise ValueError("Enumeration is limited to 1-6 frames")
    best, tie_key, winner = -np.inf, None, None
    count = 0

    def visit(label, j, score, path, starts):
        nonlocal best, tie_key, winner, count
        t = len(path)
        m = models[label]
        if "b" in m:
            likelihood = m["b"][j, x[t]]
            if not likelihood:
                return
            score += log(likelihood)
        else:
            score += -.5*sum(log(2*pi*v)+(y-u)**2/v
                             for y, u, v in zip(x[t], m["mu"][j], m["var"][j], strict=True))
        path = path+((label, j),)
        final = j == len(m["pi"])-1
        if len(path) == len(x):
            if not final:
                return
            count += 1
            score += log(exit_prob*end_prob)
            key = path[-1], tuple((i in starts, path[i-1]) for i in range(t, 0, -1))
            if score > best or (score == best and key < tie_key):
                best, tie_key, winner = score, key, (path, starts)
            return
        if not final:
            for k, probability in enumerate(m["a"][j]):
                if probability:
                    visit(label, k, score+log(probability), path, starts)
            return
        if exit_prob < 1:
            visit(label, j, score+log(1-exit_prob), path, starts)
        options = set(models)
        if label == silence:
            options.remove(silence)
        for word in sorted(options):
            p = exit_prob*(1-end_prob)/len(options)
            visit(word, 0, score+log(p), path, starts+(t+1,))

    for word in models:
        visit(word, 0, log(1/len(models)), (), (0,))
    return best, winner, count


def models_for(kind, with_silence, separable):
    labels = (*WORDS, SILENCE) if with_silence else WORDS
    models = {}
    for i, label in enumerate(labels):
        stay = (.57, .31)[i] if label != SILENCE else 1.
        model = (dict(pi=[1., 0.], a=[[stay, 1-stay], [0., 1.]])
                 if label != SILENCE else dict(pi=[1.], a=[[1.]]))
        indices = np.arange(len(model["pi"]))+2*i
        if kind == "discrete":
            if separable:
                model["b"] = np.eye(5)[indices]
            else:
                left = np.array([.88, .26, .34, .75, .59])[indices]
                model["b"] = np.column_stack((left, 1-left))
        else:
            means = np.arange(5.) if separable else np.array([.08, .83, .72, .14, .43])
            model["mu"] = means[indices, None]
            model["var"] = np.full((len(indices), 1), .001 if separable else .12)
        models[label] = model
    return models


def observations(kind, symbols):
    x = np.asarray(symbols)
    return x if kind == "discrete" else x[:, None].astype(float)


def parity(kind, with_silence):
    models = models_for(kind, with_silence, False)
    silence = SILENCE if with_silence else None
    cases = paths = impossible = 0
    for length in range(1, 7):
        for bits in product(range(2), repeat=length):
            x = observations(kind, bits)
            expected, winner, count = exhaustive(models, x, silence)
            result = decode(models, x, silence=silence)
            paths += count
            cases += 1
            if winner is None:
                if result is not None:
                    raise ArithmeticError("Accepted an incomplete path")
                impossible += 1
                continue
            if result is None or not isclose(result.log_score, expected, rel_tol=0, abs_tol=1e-10):
                raise ArithmeticError("Viterbi score mismatch")
            if (result.path, tuple(s.start for s in result.segments)) != winner:
                raise ArithmeticError(f"Viterbi traceback mismatch: {kind}, {silence}, {bits}")
    return dict(panel="parity", kind=kind, silence=int(with_silence), cases=cases,
                paths=paths, impossible=impossible, passed=cases)


def examples():
    yield (SILENCE,)
    for n in range(1, 4):
        for words in product(WORDS, repeat=n):
            for pauses in product((False, True), repeat=n+1):
                labels = []
                for word, pause in zip(words, pauses[:-1], strict=True):
                    if pause:
                        labels.append(SILENCE)
                    labels.append(word)
                if pauses[-1]:
                    labels.append(SILENCE)
                yield tuple(labels)


def sequence(labels):
    symbols, expected = [], []
    for i, label in enumerate(labels):
        start = len(symbols)
        for j in range(1 if label == SILENCE else 2):
            symbol = 2*(*WORDS, SILENCE).index(label)+j
            symbols.extend([symbol]*(1+(i+j)%3))
        expected.append((label, start, len(symbols)))
    return symbols, expected


def recovery(kind):
    models = models_for(kind, True, True)
    cases = 0
    for labels in examples():
        symbols, expected = sequence(labels)
        result = decode(models, observations(kind, symbols), silence=SILENCE)
        words = tuple(w for w in labels if w != SILENCE)
        if (result is None or result.words != words or
                [(s.label, s.start, s.stop) for s in result.segments] != expected):
            raise ArithmeticError("Word or boundary mismatch")
        cases += 1
    return dict(panel="recovery", kind=kind, silence=1, cases=cases,
                paths="", impossible=0, passed=cases)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    rows = [parity(kind, pauses) for kind in KINDS for pauses in (False, True)]
    rows.extend(recovery(kind) for kind in KINDS)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"connected_hmm_81.csv", rows)
    for row in rows:
        print(row["panel"], row["kind"], "silence", row["silence"], row["passed"], "/", row["cases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
