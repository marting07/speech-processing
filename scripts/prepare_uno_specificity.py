"""4.4.8: prepare anonymous consonant sheets and seal independent readings."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import verify_freeze
from scripts.prepare_vowels_437 import digest, panel, sheet, write_csv
from scripts.score_vowels_437 import FREEZE, parse, shared

WORDS = ("uno", "canción", "dos")
FROZEN = {
    "signal_lab/uno_bands.py": "3bfbe11f8135f0e944fcc5d2112a043e1a9cb812d120639c676ebd76a7a627d1",
    "signal_lab/uno_short.py": "e3bb6fd2c889fe48a17eaeac4354f6ad7c83ac982a17ee85f513bd76f264905f",
    "trained_models/private_vowels_447/final/pooled.csv":
        "1493bdb06fccb91b32422ef7810b5b1808958cf9fbec405d66449314646a52e8",
}


def cases():
    verify_freeze(ROOT/"trained_models")
    for name, expected in FROZEN.items():
        if digest(ROOT/name) != expected:
            raise ValueError("Changed frozen spectrum or 4.4.7 result")
    lock = ROOT/"trained_models/private_vowels_437/panel/freeze.json"
    if digest(lock) != FREEZE:
        raise ValueError("Unexpected 4.3.7 panel")
    data, signature = panel(ROOT/"mswc_microset/es")
    if signature != json.loads(lock.read_text())["panel"]:
        raise ValueError("Different development clips")
    return [(key, word, x) for key, word, x in data if word in WORDS]


def seal(folder):
    paths = [ROOT/"docs/vowels_protocol_448.md", ROOT/"docs/vowels_reader_448.md",
             folder/"blank.csv", *(folder/f"sheet{i:02}.png" for i in range(1, 10))]
    return {p.name: digest(p) for p in paths}


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")


def prepare(folder):
    if folder.exists():
        raise FileExistsError("Use a new folder")
    data = cases()
    folder.mkdir(mode=0o700)
    write_csv(folder/"blank.csv", [dict(case=k, start_ms="", end_ms="", status="")
                                   for k, _, _ in data])
    for i in range(0, len(data), 4):
        sheet(data[i:i+4], folder/f"sheet{i//4+1:02}.png")
    save(folder/"seal.json", seal(folder))


def readings(folder, keys):
    if json.loads((folder/"seal.json").read_text()) != seal(folder):
        raise ValueError("Changed sheets or protocol")
    files = [folder/name for name in ("a.csv", "b.csv")]
    a, b = (parse(p.read_bytes(), keys) for p in files)
    if a == b:
        raise ValueError("Identical readings")
    lock = dict(seal=digest(folder/"seal.json"), readers=[digest(p) for p in files])
    return lock, {k: (shared(a[k], b[k]), a[k], b[k]) for k in keys}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seal-readers", action="store_true")
    args = parser.parse_args()
    if args.seal_readers:
        lock, _ = readings(args.folder, {k for k, _, _ in cases()})
        save(args.folder/"readers.json", lock)
    else:
        prepare(args.folder)
