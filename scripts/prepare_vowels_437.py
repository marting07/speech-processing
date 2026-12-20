"""Freeze a new, speaker-disjoint development panel and anonymous reading sheets."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from unicodedata import normalize

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_vowel_space import decode, select_dev
from scripts.validate_uno_b import write_csv
from scripts.vowel_plates import display_spectrum
from signal_lab.uno_adaptive import check_baseline, localize
from signal_lab.uno_compression import compare

MANIFEST = "0b80a1c9aa559b85945adca822ef79c62f4a4e060666eff4200987a6cc1da5a5"
WORDS = {"canción": "a", "tres": "e", "vida": "i", "dos": "o", "uno": "u"}
METHODS = ("B", "B2", "B3")
COUNT = 12


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_model():
    manifest = ROOT/"docs/vowels_437.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Invalid 4.3.7 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen dependency: {name}")


def ordered_rows(root, previous, count=COUNT):
    with (root/"es_dev.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("WORD", "LINK", "SPEAKER"):
            row[field] = normalize("NFC", row[field])
    links = Counter(row["LINK"] for row in rows)
    used = {normalize("NFC", s.strip()) for _, s, _ in previous}
    paths = {path.resolve() for _, _, path in previous}
    clips = (root/"clips").resolve()
    chosen = []
    for word in WORDS:
        pool = [r for r in rows if r["WORD"] == word and r["VALID"] == "True"]
        pool.sort(key=lambda r: sha256(("vowels-437:"+r["LINK"]).encode()).digest())
        accepted = 0
        for row in pool:
            speaker = row["SPEAKER"].strip()
            link = row["LINK"]
            if (speaker.lower() in ("", "none", "unknown", "nan", "n/a", "null")
                    or speaker in used or links[link] != 1):
                continue
            path = (clips/link).resolve()
            if (len(Path(link).parts) != 2 or Path(link).parts[0] != word
                    or path.suffix != ".opus" or not path.is_relative_to(clips)
                    or not path.is_file() or path in paths):
                raise ValueError("Invalid or repeated local development clip")
            chosen.append((word, speaker, link, path))
            paths.add(path)
            used.add(speaker)
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError("Insufficient distinct development speakers")
    return sorted(chosen, key=lambda r: sha256(("blind-437:"+r[2]).encode()).digest())


def panel(root):
    previous = select_dev(root)
    selected = ordered_rows(root, previous)
    seen = set()
    signature = sha256()

    def checked(word, speaker, link, path):
        x = decode(path)
        key = sha256(np.asarray(x, dtype="<f4").tobytes()).digest()
        if len(x) != 8000 or key in seen:
            raise ValueError("Unexpected length or repeated decoded waveform")
        seen.add(key)
        signature.update(json.dumps([word, speaker, link]).encode() + key)
        return x

    for word, speaker, path in previous:
        checked(word, speaker, path.name, path)
    data = [(f"F{i:02}", word, checked(word, speaker, link, path))
            for i, (word, speaker, link, path) in enumerate(selected, 1)]
    return data, signature.hexdigest()


def centers(x):
    b = localize(x)
    check_baseline(x, b)
    _, decisions = compare(x, b["early"])
    return {m: decisions[m].center if decisions[m] else "" for m in METHODS}


def sheet(cases, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 15), dpi=100)
    grid = fig.add_gridspec(4, 1, top=.98, bottom=.03, left=.055, right=.98, hspace=.28)
    for i, (code, word, x) in enumerate(cases):
        sub = grid[i].subgridspec(2, 1, height_ratios=(1, 4), hspace=.04)
        wave, spec = (fig.add_subplot(ax) for ax in sub)
        time = np.arange(len(x))/8
        active = time[abs(x) > abs(x).max()*10**(-2.5)]
        start, end = (0, 1000) if not active.size else (
            max(0, 10*np.floor(active[0]/10)-40), min(1000, 10*np.ceil(active[-1]/10)+40))
        wave.plot(time, x, lw=.7, color="#174663")
        wave.set(yticks=[], xticks=[], xlim=(start, end))
        wave.set_title(f"{code}     {word}     /{WORDS[word]}/     ms", loc="left")
        spec.imshow(display_spectrum(x), origin="lower", cmap="inferno", vmin=-48, vmax=0,
                    extent=(-1, 999, -15.625, 4015.625), aspect="auto")
        step = 10 if end-start <= 300 else 20 if end-start <= 600 else 50
        spec.set_xticks(np.arange(step*np.ceil(start/step), end+1, step))
        spec.set(xlim=(start, end), ylim=(0, 4000))
        spec.grid(alpha=.35, lw=.6, color="white")
    fig.savefig(path)
    fig.clear()


def seal(folder, signature):
    files = [folder/"centers.csv", folder/"blind/blank.csv",
             *(folder/f"blind/sheet{i:02}.png" for i in range(1, 16))]
    return dict(model=MANIFEST, panel=signature,
                protocol=digest(ROOT/"docs/vowels_protocol_437.md"),
                guide=digest(ROOT/"docs/vowels_reader_437.md"),
                files={p.name: digest(p) for p in files})


def prepare(folder):
    verify_model()
    if folder.exists():
        raise FileExistsError("Choose a new private directory")
    cases, signature = panel(ROOT/"mswc_microset/es")
    folder.mkdir(mode=0o700)
    blind = folder/"blind"
    blind.mkdir(mode=0o700)
    write_csv(folder/"centers.csv", [dict(case=k, vowel=WORDS[w], **centers(x))
                                     for k, w, x in cases])
    write_csv(blind/"blank.csv", [dict(case=k, start_ms="", end_ms="", status="")
                                   for k, _, _ in cases])
    for i in range(0, len(cases), 4):
        sheet(cases[i:i+4], blind/f"sheet{i//4+1:02}.png")
    with (folder/"freeze.json").open("x") as stream:
        json.dump(seal(folder, signature), stream, indent=2, sort_keys=True)
    print("Frozen: 60 clips, 60 distinct development IDs; no overlap with 150 pilot IDs or waveforms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
