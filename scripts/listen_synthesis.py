"""Blind, local phase-5 listening exercise; no playback without explicit input."""
import argparse
import csv
from pathlib import Path
from secrets import SystemRandom

import numpy as np

from signal_lab import cepstral, controlled_speech as speech, griffin_lim, psola, vocoder
from speech_processing.data import audio

ROOT = Path(__file__).resolve().parents[1]/"private_experiments"
FIELDS = ("naturalness", "transients", "continuity")


def trials():
    items = []
    for i, vowel in enumerate("aeiou"):
        condition = speech.Condition(vowel, "frication", 1., 115, 1., 0)
        x = speech.synthesize(condition, 580001+i)
        x *= .8/np.max(abs(x))
        controls = cepstral.compare(x)
        gl = griffin_lim.recover(griffin_lim.magnitude(x), len(x))
        waves = {"original": x, "residual": controls.lpc,
                 "LPC1": vocoder.decode(vocoder.encode(x)).output,
                 "CEP1": controls.synthetic, "GL32": gl.snapshots[32],
                 "PSOLA125": psola.transform(x, pitch=1.25).samples}
        if any(y.shape != x.shape or not np.isfinite(y).all() for y in waves.values()):
            raise ArithmeticError("Invalid listening stimulus")
        if np.max(abs(controls.lpc-x)) > 1e-8:
            raise ArithmeticError("Residual control failed")
        items.extend((vowel, name, wave) for name, wave in waves.items())
    gain = .95/max(.95, *(np.max(abs(w)) for _, _, w in items))
    SystemRandom().shuffle(items)
    return [(v, name, gain*wave) for v, name, wave in items]


def collect(items, ask=input):
    scores = []
    for number, (vowel, method, wave) in enumerate(items, 1):
        played = False
        while True:
            answer = ask(f"{number}/{len(items)} [Enter: play, q: cancel, 3 scores]: ").strip()
            if answer.lower() == "q":
                return []
            if not answer:
                audio.play_audio(wave, speech.FS, blocking=True)
                played = True
                continue
            values = answer.split()
            if played and len(values) == 3 and all(v in ("1", "2", "3", "4", "5") for v in values):
                scores.append((number, vowel, method, *map(int, values)))
                break
            print("Play the item first, then enter three integers from 1 to 5.")
    return scores


def run(folder, check=False):
    items = trials()
    if check:
        print(f"{len(items)} synthetic items ready. No playback, ratings or files.")
        return
    if folder.exists():
        raise FileExistsError("Choose a new session name")
    print("1 (poor) to 5 (excellent): naturalness, clean transients, continuity.")
    print("Use a comfortable volume. Press Enter to play or replay. No scores saved if cancelled.")
    scores = collect(items)
    if not scores:
        return
    folder.mkdir(mode=0o700, parents=True)
    with (folder/"scores.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("trial", "vowel", "method", *FIELDS))
        writer.writerows(scores)
    print("Completed. Private results:", folder/"scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Prepare all signals without playing.")
    parser.add_argument("--session", default="listening_58")
    args = parser.parse_args()
    if not args.session.isidentifier():
        parser.error("Use a local session name such as listening_01.")
    run(ROOT/args.session, args.check)
