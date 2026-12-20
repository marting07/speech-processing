"""4.7.3: paired spectral diagnostics, not a new estimator."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_motion as prior
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.formant_energy import BANDS, correlation, measure, spectra
from signal_lab.formant_motion import anchor, extract, motion

MANIFEST = "db972cccc1fa089eb5620f92bf41c3e8dbc622b353b42a401a00285f701f1e80"
GEOMETRY = ("delta_hz", "abs_hz", "delta_r", "delta_bw")
LEVEL_FIELDS = ("raw_snr", "pre_snr", "snr_change", "signal_gain", "noise_gain")
CHANGE_FIELDS = ("raw_mix_contrast", "pre_mix_contrast", "raw_mix_tilt", "pre_mix_tilt")


def verify():
    prior.verify()
    digest = prior.origins.prior.digest
    manifest = ROOT/"docs/formant_motion_472.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.2 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def check_prior(groups, old):
    prior.check_origins(old)
    for name, rows in prior.tables(groups, old).items():
        with (ROOT/f"docs/formant_motion_{name}_472.csv").open(newline="") as stream:
            for expected, row in zip(csv.DictReader(stream), rows, strict=True):
                if expected != {k: str(v) for k, v in row.items()}:
                    raise ValueError(f"4.7.2 parity failure in {name}")


def observation(src, clean, noisy, target, values):
    retained = anchor(noisy, target) is not None
    m = motion(clean, noisy, src)
    if m["pairs"]:
        values.update({k: m[k] for k in GEOMETRY})
    return ("retained" if retained else "lost"), values


def difference(first, second):
    """Signed change from 20 to 10 dB, keeping only double matches for motion."""
    names = CHANGE_FIELDS
    if "delta_hz" in first and "delta_hz" in second:
        names += GEOMETRY
    return {key: second[key]-first[key] for key in names}


def collect(data, condition, level, regions, fit, ref, clean, bank, dry, audio, previous):
    indices = np.flatnonzero(regions["transition"] | regions["steady"])
    mixture = spectra(audio)
    if not np.allclose(mixture-dry, spectra(audio-previous["audio"]), atol=1e-11, rtol=1e-10):
        raise ValueError("Nonlinear spectral decomposition")
    metrics = measure(dry, mixture, ref, indices, fit.magnitude)
    for band in BANDS:
        for name in ("raw_snr", "pre_snr"):
            values = metrics[band][name]
            if level == 20:
                previous[band, name] = values
            elif not np.allclose(previous[band, name]-values, 10., atol=1e-7, rtol=0):
                raise ValueError("Noise or gain pairing mismatch")
    for j, i in enumerate(indices):
        region = "transition" if regions["transition"][i] else "steady"
        cuts = tuple(product(("all", condition.vowel), ("voiced", region)))
        for band in BANDS:
            vals = {k: series[j] for k, series in metrics[band].items()}
            for v, part in cuts:
                data["bands"][level, v, part, band].append(vals)
            if band not in ("F2", "F3"):
                continue
            target = ref[i, int(band[1])-1]
            src = anchor(clean[i][12], target)
            if src is None:
                continue
            status, obs = observation(src, clean[i][12], bank[i][12], target, vals.copy())
            for v, part in cuts:
                for label in (status, "all"):
                    data["groups"][level, v, part, band, label].append(obs)
            if level == 20:
                previous[i, band] = status, obs
            else:
                before, original = previous[i, band]
                delta = difference(original, obs)
                for v, part in cuts:
                    for label in (before+"_"+status, "all"):
                        data["changes"][v, part, band, label].append(delta)


def mean_fields(items, names):
    return {k: round(float(np.mean([x[k] for x in items])), 6) if items else "" for k in names}


def summary(items, changes=False):
    matched = [x for x in items if "delta_hz" in x]
    fields = CHANGE_FIELDS if changes else tuple(k for k in items[0] if k not in GEOMETRY)
    result = dict(frames=len(items), pairs=len(matched), **mean_fields(items, fields),
                  **mean_fields(matched, GEOMETRY))

    def corr(key, outcome):
        x = np.array([r[key] for r in matched])
        if key == "pre_mix_tilt" and not changes:
            x -= np.array([r["pre_clean_tilt"] for r in matched])
        value = correlation(x, np.array([r[outcome] for r in matched]))
        return "" if value is None else round(value, 6)

    result["r_contrast_abs"] = corr("pre_mix_contrast", "abs_hz")
    result["r_tilt_signed"] = corr("pre_mix_tilt", "delta_hz")
    if not changes:
        result["r_snr_abs"] = corr("pre_snr", "abs_hz")
        result["r_snr_width"] = corr("pre_snr", "delta_bw")
    return result


def tables(data, groups):
    out = dict(bands=[], groups=[], changes=[])
    for (level, v, part, band), items in data["bands"].items():
        n = (240 if v == "all" else 48)*dict(transition=6, steady=14, voiced=20)[part]
        if len(items) != n:
            raise ArithmeticError("Missing spectral frames")
        out["bands"].append(dict(snr=level, vowel=v, region=part, band=band, frames=n,
                                 **mean_fields(items, LEVEL_FIELDS)))
    for (level, v, part, band, status), items in data["groups"].items():
        key = str(level), v, part, band, 12
        row = summary(items)
        expected = groups["availability"][key]["clean" if status == "all" else status]
        statuses = ("retained", "lost") if status == "all" else (status,)
        pairs = sum(groups["motion"][key+(s,)]["pairs"] for s in statuses)
        if (row["frames"], row["pairs"]) != (expected, pairs):
            raise ArithmeticError("Unpaired spectral summary")
        out["groups"].append(dict(snr=level, vowel=v, region=part, role=band, status=status, **row))
    for (v, part, band, status), items in data["changes"].items():
        if status == "all":
            for j, level in enumerate((20, 10)):
                for label in ("retained", "lost"):
                    n = sum(len(data["changes"].get((v, part, band, "_".join(pair)), ()))
                            for pair in product(("retained", "lost"), repeat=2) if pair[j] == label)
                    if n != len(data["groups"].get((level, v, part, band, label), ())):
                        raise ArithmeticError("Incorrect paired transition counts")
        out["changes"].append(dict(vowel=v, region=part, role=band, status=status,
                                   **summary(items, changes=True)))
    return out


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    old = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    data = {name: defaultdict(list) for name in ("bands", "groups", "changes")}
    expected = product(conditions(), SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(stimuli(), expected, strict=True), 1):
        if key != (condition, level):
            raise ValueError("Unpaired conditions")
        fit, frames = prior.origins.replay(audio)
        bank = extract(audio, frames)
        regions = prior.origins.prior.masks(fit.times)
        ref = condition.reference(fit.times)
        if level is None:
            clean, clean_out, previous = bank, {}, {"audio": audio}
            baseline = abs(fit.smoothed-ref) <= 100
            dry = spectra(audio)
            if not np.allclose(abs(dry[1]), fit.magnitude, atol=1e-11, rtol=1e-10):
                raise ValueError("Clean magnitude mismatch")
        else:
            prior.collect(groups, str(level), condition.vowel, regions, fit, frames, ref,
                          clean, bank, baseline)
            collect(data, condition, level, regions, fit, ref, clean, bank, dry, audio, previous)
        prior.origins.collect(old, condition, str(level or "clean"), regions, fit, frames, ref, clean_out)
        if i % 120 == 0:
            print(f"Processed {i} stimuli", flush=True)
    check_prior(groups, old)
    results = tables(data, groups)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        prior.origins.prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
