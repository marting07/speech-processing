"""6.5: RLS versus both frozen adaptive filters, including numerical audits."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import benchmark_lms as fixed, benchmark_nlms as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import adaptive_panel as panel, controlled_speech as speech
from signal_lab.rls import FORGETTING, RIDGE, RLS, TAPS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "f50972f97d39efec2d438fab0c751e40f0332e6be20379530d410066460a8fa0"
CONTROLS = "77216a34eedaef4b78110d937608eefb640b616b158ead127ea9ca74539680df"
REFERENCES = ("lms", "nlms")


def verify():
    prior.verify()
    manifest = ROOT/"docs/rls_controls_65.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/rls_protocol_65.md") != PROTOCOL:
        raise ValueError("Changed 6.5 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_replay(name, rows):
    with (ROOT/"docs"/name).open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    if len(expected) != 72 or len(rows) != len(expected):
        raise ValueError("Incomplete NLMS replay")
    for row, original in zip(rows, expected, strict=True):
        for key, value in original.items():
            actual = str(row[key])
            if actual == value:
                continue
            if (actual and value and key.startswith(("median_", "p10_", "max_", "reduction_"))
                    and abs(float(actual)-float(value)) <= 1e-8):
                continue
            raise ArithmeticError(f"Changed {name} aggregate: {key}")


def smallest_pivot(matrix):
    """Cholesky without a library solver; report the smallest squared diagonal."""
    lower = np.zeros_like(matrix, dtype=float)
    smallest = float("inf")
    for i in range(len(matrix)):
        pivot = matrix[i, i] - lower[i, :i] @ lower[i, :i]
        if not np.isfinite(pivot) or pivot <= 0:
            raise ArithmeticError("Nonpositive RLS pivot")
        smallest = min(smallest, pivot)
        lower[i, i] = np.sqrt(pivot)
        column = matrix[i+1:, i] - lower[i+1:, :i] @ lower[i, :i]
        lower[i+1:, i] = column/lower[i, i]
    return smallest


def audit_blocks(primary, aux):
    """Accumulate weighted normal equations independently from RLS."""
    stream = RLS()
    identity = np.eye(TAPS)
    a, b = RIDGE*identity, np.zeros(TAPS)
    history = np.pad(aux, (TAPS-1, 0))
    rows = history[np.arange(len(aux))[:, None]+np.arange(TAPS-1, -1, -1)]
    maximum = dict(symmetry=0., inverse=0., normal=0.)
    pivot = float("inf")
    joined = np.empty(len(primary))
    for start in range(0, len(aux), panel.BLOCK):
        block = slice(start, start+panel.BLOCK)
        joined[block] = stream.process(primary[block], aux[block]).samples
        design = rows[block]
        n = len(design)
        weights = FORGETTING**np.arange(n-1, -1, -1)
        weighted = design.T*weights
        a = FORGETTING**n*a + weighted @ design
        b = FORGETTING**n*b + weighted @ primary[block]
        p = stream.inverse
        pivot = min(pivot, smallest_pivot(p))
        for key, error in (("symmetry", p-p.T), ("inverse", p @ a-identity),
                           ("normal", a @ stream.weights-b)):
            value = np.max(abs(error))
            if not value <= 1e-8:
                raise ArithmeticError(f"Failed RLS check: {key}")
            maximum[key] = max(maximum[key], value)
    return joined, dict(**maximum, pivot=pivot, denominator=stream.min_denominator)


def measure(pair, arm):
    result = panel.responses(pair, arm, RLS)
    joined, audit = audit_blocks(pair.mixture, pair.auxiliary(arm))
    if any(a.shape != pair.clean.shape or not np.isfinite(a).all()
           for a in (result.samples, result.voice, result.residual, joined)):
        raise ArithmeticError("Invalid RLS response")
    additive = np.max(abs(result.samples-(result.voice+result.residual)))
    chunk = np.max(abs(result.samples-joined))
    if max(additive, chunk) > 1e-8:
        raise ArithmeticError("Invalid RLS decomposition or block state")
    noise = pair.mixture-pair.clean
    error = result.voice-pair.clean
    first, last = slice(None, 2*panel.BLOCK), slice(-2*panel.BLOCK, None)
    return dict(delta=panel.attenuation(noise, result.samples-pair.clean),
                distortion=100*np.sqrt((error @ error)/(pair.clean @ pair.clean)),
                attenuation=panel.attenuation(noise, result.residual),
                change=(panel.attenuation(noise[last], result.residual[last])
                        - panel.attenuation(noise[first], result.residual[first])),
                curve=panel.curve(noise, result.residual), additive=additive, chunk=chunk,
                over=int(np.max(abs(result.samples)) > 1), **audit)


def evaluate(indexed):
    index, condition = indexed
    cases = panel.panel(index, condition)
    clean = next(iter(cases.values())).clean
    zero = np.zeros_like(clean)
    for factory in (fixed.LMS, prior.NLMS, RLS):
        if not np.max(abs(factory().process(clean, zero).samples-clean)) <= 1e-8:
            raise ArithmeticError("Failed null-reference control")
    results = {name: {} for name in (*REFERENCES, "rls")}
    for (kind, level), pair in cases.items():
        if not abs(panel.attenuation(pair.clean, pair.mixture-pair.clean)-level) <= 1e-8:
            raise ArithmeticError("Wrong primary SNR")
        for arm in panel.ARMS:
            key = kind, level, arm
            results["lms"][key] = fixed.measure(pair, arm)
            results["nlms"][key] = prior.measure(pair, arm)
            results["rls"][key] = measure(pair, arm)
        for rows in results.values():
            target = rows[kind, level, "synchronous"]
            target["advantage"] = target["delta"]-rows[kind, level, "independent"]["delta"]
    return condition, results


def cases_for(group, row):
    vowels = "aeiou" if row["vowel"] == "all" else row["vowel"]
    return [case for v in vowels for case in group[row["noise"], row["snr_db"], row["arm"], v]]


def summarize(groups):
    prior.check_replay(list(fixed.summarize(groups["lms"])))
    check_replay("nlms_64.csv", list(fixed.summarize(groups["nlms"])))
    check_replay("nlms_pairs_64.csv", list(prior.comparisons(groups["lms"], groups["nlms"])))
    rows = list(fixed.summarize(groups["rls"]))
    comparisons = []
    for row in rows:
        cases = cases_for(groups["rls"], row)
        for key in ("symmetry", "inverse", "normal"):
            row["max_"+key] = fixed.fmt(max(c[key] for c in cases))
        for key in ("pivot", "denominator"):
            row["min_"+key] = fixed.fmt(min(c[key] for c in cases))
        for name in REFERENCES:
            pairs = list(zip(cases_for(groups[name], row), cases, strict=True))
            initial = np.median([new["curve"][0]-old["curve"][0] for old, new in pairs])
            comparisons.append(dict(noise=row["noise"], snr_db=row["snr_db"], arm=row["arm"],
                                    vowel=row["vowel"], reference=name,
                                    median_initial_diff_db=fixed.fmt(initial), **prior.paired(pairs)))
    return rows, comparisons


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = {name: defaultdict(list) for name in (*REFERENCES, "rls")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, enumerate(speech.conditions()), chunksize=2)
        for expected, (condition, values) in zip(speech.conditions(), results, strict=True):
            if condition != expected:
                raise ValueError("Unexpected design order")
            for name, group in groups.items():
                for key, row in values[name].items():
                    group[(*key, condition.vowel)].append(row)
    rows, comparisons = summarize(groups)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"rls_65.csv", rows)
    write_csv(output/"rls_pairs_65.csv", comparisons)
    print("Frozen LMS and NLMS replays matched.")
    for key in ("snr_goal", "convergence_goal"):
        goals = [r[key] for r in rows if r[key] != ""]
        print(key, sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
