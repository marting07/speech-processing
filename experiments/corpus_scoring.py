"""8.C8-v1: evaluate fixed outputs after decoding, without changing historical scores."""
from collections import Counter
from math import ceil
from statistics import median
import re

from speech_processing.recognition.sequence_metrics import align, Counts
from .corpus_exchange import (check_hash, directory, read_file, parse, lines, fields, indexed, require,
                              identifier, integer)


def _time(value):
    return type(value) in (int, float) and value >= 0


def read_outputs(root, batch, *, pins=None):
    root = directory(root, ["profile.json", "hypotheses.jsonl"])
    raw_profile = read_file(root, "profile.json")
    raw_hypotheses = read_file(root, "hypotheses.jsonl")
    if pins is not None:
        check_hash(raw_profile, pins[0])
        check_hash(raw_hypotheses, pins[1])
    profile = parse(raw_profile)
    fields(profile, "execution_id engine engine_version variant model_sha256 config_sha256 "
           "input_rate_hz streaming block_samples", batch.package)
    execution = profile["execution_id"]
    require(identifier(execution) and all(isinstance(profile[k], str) and profile[k].strip()
            for k in ("engine", "engine_version", "variant")))
    require(all(row["run_id"] != execution for row in batch.inventory.values()))
    fixture = profile["engine"] == "fixture"
    streaming = profile["streaming"]
    require(type(streaming) is bool and integer(profile["input_rate_hz"]))
    require(integer(profile["block_samples"]) if streaming else profile["block_samples"] is None)
    for field in ("model_sha256", "config_sha256"):
        value = profile[field]
        require(value is None if fixture else
                isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
    results = indexed(lines(raw_hypotheses))
    require(results.keys() == batch.inventory.keys(), "Incomplete or extra output")
    for row in results.values():
        fields(row, "recording_id execution_id status digits first_partial_ms finalize_ms compute_ms",
               batch.package)
        require(row["execution_id"] == execution and row["status"] in ("ok", "no_path"))
        require(isinstance(row["digits"], str) and re.fullmatch("[0-9]*", row["digits"])
                and (row["status"] == "ok" or row["digits"] == ""), "Invalid hypothesis")
        require(row["compute_ms"] is None if fixture else _time(row["compute_ms"]))
        if streaming and not fixture:
            require(row["first_partial_ms"] is None or _time(row["first_partial_ms"]))
            require(_time(row["finalize_ms"]))
        else:
            require(row["first_partial_ms"] is row["finalize_ms"] is None)
    return results


def _latencies(rows, name):
    values = sorted(r[name] for r in rows if r[name] is not None)
    n = len(values)
    return dict(n=n, median=median(values) if n else None,
                p95=values[ceil(.95*n)-1] if n else None)


def score(batch, outputs):
    """Align each recording first. Pool raw denominators, never per-take rates."""
    require(outputs.keys() == batch.references.keys())
    words = Counts()
    quiet = Counter()
    false = Counter()
    spoken = exact = total = no_path = 0
    for key, row in outputs.items():
        reference = batch.references[key]
        samples = batch.inventory[key]["samples"]
        total += samples
        no_path += row["status"] == "no_path"
        kind = reference["kind"]
        if kind in ("silence", "noise"):
            for group in (kind, "combined"):
                quiet[group] += samples
                false[group] += len(row["digits"])
        else:
            spoken += 1
            exact += reference["digits"] == row["digits"]
            words.add(align(reference["digits"], row["digits"]))
    controls = {k: dict(samples=quiet[k], false_digits=false[k],
                        per_minute=960000*false[k]/quiet[k] if quiet[k] else None)
                for k in ("silence", "noise", "combined")}
    times = [r["compute_ms"] for r in outputs.values()]
    return dict(recordings=len(outputs), samples=total, spoken=spoken, no_path=no_path,
                S=words.substitutions, D=words.deletions, I=words.insertions,
                N=words.reference, wer=words.rate, exact=exact,
                exact_rate=exact/spoken if spoken else None, controls=controls,
                rtf=None if None in times else sum(times)*16/total,
                **{name: _latencies(outputs.values(), name)
                   for name in ("first_partial_ms", "finalize_ms")})
