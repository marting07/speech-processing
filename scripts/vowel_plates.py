"""Make private inspection sheets without LPC estimates or automatic boundaries."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_vowel_space import WORDS, decode, select_dev
from signal_lab.transforms import fft, window
from signal_lab.vowel_space import FS

FIELDS = ("case", "start_ms", "end_ms", "f1", "f2", "f3", "status")
TASK = {"uno": "first /u/", "vida": "first /i/", "ciudad": "last /a/",
        "tres": "/e/", "dos": "/o/"}


def cohort():
    selected = select_dev(ROOT / "mswc_microset/es")
    pool = [(i, word, path) for i, (word, _, path) in enumerate(selected)
            if word == "uno" or i % 30 < 5]
    pool.sort(key=lambda row: sha256(f"plates-431:{row[0]}".encode()).digest())
    seen = set()
    for number, (_, word, path) in enumerate(pool, 1):
        x = decode(path)
        digest = sha256(x.tobytes()).digest()
        if digest in seen or len(x) != FS:
            raise ValueError("Duplicate or unexpected duration in development subset")
        seen.add(digest)
        yield f"V{number:02}", word, x


def fingerprint(cases):
    digest = sha256()
    for key, word, x in cases:
        digest.update(f"{key}:{word}:".encode())
        digest.update(np.asarray(x, dtype="<f4").tobytes())
    return digest.hexdigest()


def display_spectrum(x):
    # 9 ms wideband view every 2 ms; zero padding only interpolates the display.
    y = x - .97 * np.r_[0., x[:-1]]
    starts = np.arange(0, len(x), 16)
    frames = np.pad(y, 36)[starts[:, None] + np.arange(72)]
    bins = fft(np.pad(frames * window("Hamming", 72), ((0, 0), (0, 184))))
    power = abs(bins[:, :129].T) ** 2
    peak = max(float(power.max()), 1e-20)
    return 10 * np.log10(np.maximum(power / peak, 1e-6))


def plate(cases, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 3.25 * len(cases)), dpi=100)
    grid = fig.add_gridspec(len(cases), 1, left=.065, right=.98, top=.98,
                            bottom=.035, hspace=.28)
    for row, (case, word, x) in enumerate(cases):
        axes = grid[row].subgridspec(2, 1, height_ratios=(1, 5), hspace=.04)
        wave, spec = (fig.add_subplot(ax) for ax in axes)
        wave.plot(np.arange(len(x)) / 8, x, color="#1c4356", lw=.55)
        wave.text(0, 1.04, f"{case}   {word}   {TASK[word]}     ms / Hz",
                  transform=wave.transAxes, weight="bold")
        wave.set(xlim=(0, 1000), xticks=[], yticks=[])
        spec.imshow(display_spectrum(x), origin="lower", cmap="inferno", vmin=-48,
                    vmax=0, extent=(-1, 999, -15.625, 4015.625), aspect="auto")
        spec.set(xticks=np.arange(0, 1001, 50), yticks=np.arange(0, 4001, 500),
                 xlim=(0, 1000), ylim=(0, 4000))
        spec.grid(alpha=.3, color="white", lw=.6)
    fig.savefig(path)


def prepare(folder):
    cases = list(cohort())
    folder.mkdir(mode=0o700, exist_ok=False)
    (folder / "cohort.sha256").write_text(fingerprint(cases) + "\n")
    with (folder / "blank.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for key, _, _ in cases:
            writer.writerow([key] + [""] * (len(FIELDS) - 1))
    for i in range(0, len(cases), 5):
        plate(cases[i:i+5], folder / f"sheet{i//5+1:02}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    prepare(parser.parse_args().new_directory)
