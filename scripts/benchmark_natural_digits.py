"""8.8: evaluate authorized, naturally spoken Spanish digit sequences, development only."""
import argparse
from pathlib import Path
import sys

import numpy as np

from experiments import connected_digits_83 as digits
from experiments import frozen_digits_67 as corpus
from experiments import natural_digits_88 as natural
from experiments.frozen_digits_67 import require
from scripts import benchmark_connected_digits as baseline
from scripts import benchmark_connected_duration as duration
from scripts import benchmark_connected_grammar as prior
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv


PROTOCOL = "c3a1963fea2a20e35bd5c262d1939a7453cc2077372a255bd292580c6166e017"
CONTROLS = "b393ccd900f1eacea91a48c3d22a5e8d34b6bdcc8cbabc8baaf941ab2d814485"
BANK = "fb7436c4ba7d342f683851c4c224ce0bfca066fbd9b7c94c0f92abf7ee741a76"
OUTPUT = "natural_digits_88.csv"


def verify():
    prior.verify()
    manifest = DOCS/"connected_grammar_freeze_87.sha256"
    require(digest(manifest) == CONTROLS and digest(DOCS/"natural_digits_protocol_88.md") == PROTOCOL,
            "Changed protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        require(digest(ROOT/name) == expected, "Changed 8.7 control")


def reconstruct(train, archive):
    waves = corpus.validation_audio(archive, train)
    training, fallback = baseline.prepare(train, waves)
    require(len(training) == 480 and fallback == 25, "Training replay mismatch")
    profile = duration.train_profile(training)
    bank = digits.fit(training)
    require(natural.bank_digest(bank, profile) == BANK, "Frozen model mismatch")
    return bank, profile


def smoke(bank, profile):
    """Synthetic parity only. No natural data and no accuracy estimate."""
    t = np.arange(3200)/8000
    for samples in (np.zeros_like(t), .25*np.sin(2*np.pi*180*t)):
        paths = natural.recognize(bank, profile, samples, "short")
        for kind, x in bank.observations(samples).items():
            original = prior.grammar.search(bank.models[kind], x, profile)
            for name in natural.searches("short", kind):
                fmt = name[2:] if name.startswith("C_") else "free"
                key = "control" if name == "control" else "C"
                require(paths[kind, name] == prior.words(original[fmt][key]), "8.7 path mismatch")
                if not samples.any():
                    require(paths[kind, name] == (), "Unexpected zero response")


def run(models, selection, archive=None, ledger=None, sha256=None, output=None,
        check_bank=False, preflight=False):
    verify()
    train, validation = digits.selection(selection, corpus.metadata(models))
    if check_bank:
        require(archive and not any((ledger, sha256, output, preflight)), "Use only training inputs")
        bank, profile = reconstruct(train, archive)
        smoke(bank, profile)
        print("Frozen banks verified; synthetic parity only")
    else:
        require(ledger and sha256, "Supply a local ledger and its independently pinned SHA-256")
        require((preflight and not archive and not output) or (not preflight and archive and output),
                "Use --preflight alone or supply --archive and a new --output")
        if output and output.exists():
            raise FileExistsError("Choose a new output directory")
        task, takes = natural.preflight(ledger, sha256, train+validation)
        for take in takes:
            take.samples()
        print("Development recordings:", len(takes), "speakers:", len({t.speaker for t in takes}),
              "task:", task)
        if preflight:
            verify()
            return
        bank, profile = reconstruct(train, archive)
        rows = natural.measure(bank, profile, task, takes)
        require(digest(ledger) == sha256, "Changed ledger during evaluation")
    require(natural.bank_digest(bank, profile) == BANK, "Changed frozen parameters")
    verify()
    if not check_bank:
        output.mkdir(mode=0o700)
        write_csv(output/OUTPUT, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "ledger", "output"):
        parser.add_argument("--"+name, type=Path, required=name in ("models", "selection"))
    parser.add_argument("--sha256")
    parser.add_argument("--check-bank", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    try:
        run(**vars(parser.parse_args()))
    except OSError:
        sys.exit("Local input/output unavailable. Check files, permissions and new destination.")
    except (UnicodeError, ValueError) as error:
        if isinstance(error, UnicodeError):
            sys.exit("Expected a UTF-8 ledger")
        sys.exit(str(error))


if __name__ == "__main__":
    main()
