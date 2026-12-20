"""4.6.2: select disjoint development speakers and seal blind materials."""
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
from scripts.benchmark_formant_strategies import verify as verify_prior
from scripts.prepare_vowels_437 import decode, digest, ordered_rows, select_dev, write_csv
from scripts.score_vowels_437 import FREEZE
from scripts.vowel_agreement import review
from scripts.vowel_plates import FIELDS, display_spectrum

MANIFEST = "4c5bfe0d22926239aee4db6f80be3dd5d425db9f8b1048dacaea0b06eb8cc495"
WORDS = dict(zip(("ciudad", "canción", "tres", "cero", "vida", "cinco",
                  "dos", "ocho", "uno", "número"), "aaeeiioouu", strict=True))
COUNT = 10
KEYS = [f"R{i:03}" for i in range(1, COUNT*len(WORDS)+1)]


def verify():
    verify_prior()
    manifest = ROOT/"docs/formant_strategies_461.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.6.1 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def select(root, prior, count=COUNT):
    with (root/"es_dev.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key in ("WORD", "SPEAKER", "LINK"):
            r[key] = normalize("NFC", r[key])
    links = Counter(r["LINK"] for r in rows)
    speakers = {normalize("NFC", s.strip()) for _, s, _, _ in prior}
    paths = {p.resolve() for _, _, _, p in prior}
    if len(speakers) != len(prior) or len(paths) != len(prior):
        raise ValueError("Invalid earlier panel")
    clips = (root/"clips").resolve()
    chosen = []
    for word in WORDS:
        pool = [r for r in rows if r["VALID"] == "True" and r["WORD"] == word]
        pool.sort(key=lambda r: sha256(("formants-462:"+r["LINK"]).encode()).digest())
        accepted = 0
        for r in pool:
            speaker, link = r["SPEAKER"].strip(), r["LINK"]
            if (speaker.lower() in ("", "unknown", "none", "null", "n/a", "nan")
                    or speaker in speakers or links[link] != 1):
                continue
            path = (clips/link).resolve()
            if (len(Path(link).parts) != 2 or Path(link).parts[0] != word
                    or not path.is_relative_to(clips) or path.suffix != ".opus"
                    or not path.is_file() or path in paths):
                raise ValueError("Invalid or repeated development path")
            chosen.append((word, speaker, link, path))
            speakers.add(speaker)
            paths.add(path)
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError("Insufficient distinct development IDs")
    return sorted(chosen, key=lambda item: sha256(("blind-462:"+item[2]).encode()).digest())


def panel():
    root = ROOT/"mswc_microset/es"
    pilot = select_dev(root)
    prior = [(w, s, p.name, p) for w, s, p in pilot]+ordered_rows(root, pilot)
    chosen = select(root, prior)
    seen, signature = set(), sha256()

    def checked(word, speaker, link, path):
        x = decode(path)
        key = sha256(np.asarray(x, dtype="<f4").tobytes()).digest()
        if x.shape != (8000,) or not np.isfinite(x).all() or key in seen:
            raise ValueError("Repeated or invalid PCM")
        seen.add(key)
        signature.update(json.dumps([word, speaker, link]).encode()+key)
        return x

    for item in prior:
        checked(*item)
    old = ROOT/"trained_models/private_vowels_437/panel/freeze.json"
    if digest(old) != FREEZE or json.loads(old.read_text())["panel"] != signature.hexdigest():
        raise ValueError("Previous 210 development recordings changed")
    cases = [(code, item[0], checked(*item)) for code, item in zip(KEYS, chosen, strict=True)]
    return cases, signature.hexdigest()


def sheet(cases, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 15), dpi=100)
    grid = fig.add_gridspec(4, 1, top=.976, bottom=.03, left=.06, right=.98, hspace=.28)
    for i, (code, word, x) in enumerate(cases):
        axes = grid[i].subgridspec(2, 1, height_ratios=(1, 4), hspace=.04)
        wave, spec = (fig.add_subplot(ax) for ax in axes)
        time = np.arange(len(x))/8
        active = time[abs(x) > abs(x).max()*10**(-48/20)]
        start, end = (0, 1000) if not active.size else (
            max(0, 10*np.floor(active[0]/10)-50), min(1000, 10*np.ceil(active[-1]/10)+50))
        wave.plot(time, x, lw=.6, color="#174663")
        wave.set(yticks=[], xticks=[], xlim=(start, end))
        pos = "final" if word == "ciudad" else "primera"
        wave.set_title(f"{code}   {word}   {pos} /{WORDS[word]}/     ms, Hz", loc="left")
        spec.imshow(display_spectrum(x), origin="lower", cmap="inferno", vmin=-48, vmax=0,
                    extent=(-1, 999, -15.625, 4015.625), aspect="auto")
        step = 10 if end-start <= 300 else 20 if end-start <= 650 else 40
        spec.set_xticks(np.arange(step*np.ceil(start/step), end+1, step))
        spec.set(xlim=(start, end), ylim=(0, 4000), yticks=np.arange(0, 4001, 500))
        spec.grid(alpha=.3, lw=.6, color="white")
    fig.savefig(path)
    fig.clear()


def seal(folder, signature):
    files = [folder/"blind/blank.csv", ROOT/"docs/formant_reader_462.md",
             ROOT/"docs/formant_validation_protocol_462.md", Path(__file__)]
    files.extend(folder/f"blind/sheet{i:02}.png" for i in range(1, 26))
    return dict(panel=signature, model=MANIFEST, files={p.name: digest(p) for p in files})


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def prepare(folder):
    if folder.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    cases, signature = panel()
    folder.mkdir(mode=0o700)
    blind = folder/"blind"
    blind.mkdir(mode=0o700)
    write_csv(blind/"blank.csv", [dict(zip(FIELDS, [k]+[""]*6)) for k in KEYS])
    for i in range(0, len(cases), 4):
        sheet(cases[i:i+4], blind/f"sheet{i//4+1:02}.png")
    save(folder/"freeze.json", seal(folder, signature))
    print("Sealed 100 clips, 100 IDs, 20 per vowel. No overlap with 210 prior IDs or PCM.")


def readers(folder):
    frozen = folder/"freeze.json"
    lock = json.loads(frozen.read_text())
    if lock != seal(folder, lock["panel"]):
        raise ValueError("Changed blind materials")
    return review(folder/"a.csv", folder/"b.csv", digest(frozen), set(KEYS))


def close(folder):
    verify()
    _, _, lock = readers(folder)
    save(folder/"readings.json", lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "close"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else close)(args.folder)
