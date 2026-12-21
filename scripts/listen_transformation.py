"""7.2: prepare or rate the paired synthetic transformations locally."""
import argparse
import csv
from secrets import SystemRandom

import numpy as np

from scripts import listen_synthesis as blind
from scripts.benchmark_transformation_closure import ROUTES
from signal_lab import controlled_speech as speech, psola, voice_transform


def trials():
    items = []
    for i, vowel in enumerate("aeiou"):
        design = speech.Condition(vowel, "frication", 1., 115, 1., 0)
        x = speech.synthesize(design, 720001+i)
        x *= .8/max(abs(x))
        for p, d, f in ROUTES:
            base = psola.transform(x, pitch=p, duration=d)
            shifted = voice_transform.transform(x, pitch=p, duration=d, formants=f)
            for method, result in (("PSOLA", base), ("7.1", shifted)):
                y = result.samples
                if len(y) != round(d*len(x)) or not np.isfinite(y).all():
                    raise ArithmeticError("Invalid listening stimulus")
                items.append((vowel, f"{method}:p{p}:d{d}:target{f}", y))
    gain = .95/max(.95, *(max(abs(y)) for _, _, y in items))
    SystemRandom().shuffle(items)
    return [(v, label, gain*y) for v, label, y in items]


def run(session=None):
    if session is not None:
        if not session.isidentifier():
            raise ValueError("Choose a local session name such as voice_01")
        folder = blind.ROOT/session
        if folder.exists():
            raise FileExistsError("Choose a new session name")
    items = trials()
    if session is None:
        print(f"{len(items)} synthetic items ready. No playback, ratings or files.")
        return
    print("Enter to play, q to cancel. Score naturalness, clean transients and continuity (1-5).")
    scores = blind.collect(items)
    if not scores:
        return
    folder.mkdir(mode=0o700, parents=True)
    with (folder/"scores.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("trial", "vowel", "method", *blind.FIELDS))
        writer.writerows(scores)
    print("Completed. Private results:", folder/"scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--session")
    run(parser.parse_args().session)
