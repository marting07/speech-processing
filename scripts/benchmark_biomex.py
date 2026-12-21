"""8.8.1: private BIOMEX-DB v1 paced speech, never natural 8.8 results."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments import biomex_881 as paced
from experiments import connected_digits_83 as digits
from experiments import frozen_digits_67 as corpus
from experiments import natural_digits_88 as natural
from experiments.frozen_digits_67 import require
from scripts import benchmark_natural_digits as prior
from scripts.benchmark_connected_hmm import DOCS, ROOT, digest, write_csv

PROTOCOL = "d68d66a16eac77597137bd9044d6729b8b37f866dca6a4f771dd09bb73e02caf"
CONTROLS = "e6d63d8db81ae777a2a12c3f9daf895b1457d54b16a08c98e95eed6ff8083e9e"
OUTPUT = "biomex_paced_881.csv"


def verify():
    prior.verify()
    manifest = DOCS/"biomex_controls_881.sha256"
    require(digest(manifest) == CONTROLS and digest(DOCS/"biomex_protocol_881.md") == PROTOCOL,
            "Changed BIOMEX controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        require(digest(ROOT/name) == expected, "Changed 8.8 control")


def check_bank_parity(bank, profile):
    acoustic = paced.PacedBank(bank)
    for seconds in (8, 20):
        t = np.arange(16000*seconds)/16000
        samples = paced.decimate(.2*np.sin(2*np.pi*210*t)*(t % 2 < .5))
        observed = acoustic.observations(samples)
        require(len(observed["discrete"]) == seconds*100-2, "Unexpected frame count")
        paths = natural.recognize(acoustic, profile, samples)
        if seconds == 8:
            for kind, expected in bank.observations(samples).items():
                require(np.array_equal(observed[kind], expected), "Changed observations")
            require(paths == natural.recognize(bank, profile, samples), "Changed 8.8 results")
        require(len(paths) == 4 and all(p is not None for p in paths.values()),
                "Incomplete synthetic decoding")
        print("Synthetic seconds:", seconds, "frames:", len(observed["discrete"]), "paths:", len(paths))


def run(models, selection, archive=None, ledger=None, sha256=None, output=None,
        check_bank=False, preflight=False, prepare=False):
    verify()
    train, valid = digits.selection(selection, corpus.metadata(models))
    if prepare:
        require(ledger and sha256 and not any((archive, output, check_bank, preflight)),
                "Supply only the reviewed draft and hash for preparation")
        doc = paced.preflight(ledger, sha256, train+valid, prepare=True)
        verify()
        target = ledger.with_name("biomex-pinned.json")
        with os.fdopen(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
            json.dump(doc, stream, sort_keys=True, indent=2)
        print("Prepared private ledger. Review and pin its SHA-256 separately.")
        return
    if check_bank:
        require(archive and not any((ledger, sha256, output, preflight)), "Supply only historical inputs")
    else:
        require(ledger and sha256 and ((preflight and not archive and not output)
                                      or (not preflight and archive and output)),
                "Supply ledger and hash, plus --preflight or --archive and --output")
        if output and output.exists():
            raise FileExistsError("New destination required")
        takes = paced.preflight(ledger, sha256, train+valid)
        print("Paced development pairs:", len(takes), "speakers:", len({t.speaker for t in takes}))
        if preflight:
            verify()
            return
    bank, profile = prior.reconstruct(train, archive)
    if check_bank:
        check_bank_parity(bank, profile)
    else:
        rows = paced.measure(bank, profile, takes)
        require(digest(ledger) == sha256, "Changed BIOMEX ledger")
    require(natural.bank_digest(bank, profile) == prior.BANK, "Changed frozen parameters")
    verify()
    if not check_bank:
        output.mkdir(mode=0o700)
        write_csv(output/OUTPUT, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "selection", "archive", "ledger", "output"):
        parser.add_argument("--"+name, type=Path, required=name in ("models", "selection"))
    parser.add_argument("--sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-bank", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    try:
        run(**vars(parser.parse_args()))
    except OSError:
        sys.exit("Check local inputs, permissions and new destination")
    except ValueError as error:
        if type(error) is ValueError:
            sys.exit(str(error))
        sys.exit("Check ledger, encoding and LAB layout")


if __name__ == "__main__":
    main()
