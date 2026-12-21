"""Train-only background emissions and independent scoring masks for 8.6."""
from collections import Counter

import numpy as np

from experiments import connected_digits_83 as digits
from experiments import connected_insertions_84 as audit
from experiments.frozen_digits_67 import profile, require

BLOCK = 800
GUARD = 320
REGIONS = ("interior", "onset", "offset")


def windows(samples):
    return np.lib.stride_tricks.sliding_window_view(samples, 240)[::80]


def periodic(frames):
    """Compare overlapping parts of each mean-centered frame at 80-400 Hz."""
    x = frames-frames.mean(axis=1, keepdims=True)
    for lag in range(20, 101):
        a, b = x[:, :-lag], x[:, lag:]
        norm = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
        if np.any((norm > 0) & ((a*b).sum(axis=1) >= .8*norm)):
            return True
    return False


def classify(block, peak):
    if not np.any(block):
        return "zero"
    frames = windows(block)
    if np.max(np.mean(frames**2, axis=1)) > .01*peak:
        return "loud"
    if periodic(frames):
        return "periodic"
    return "accepted"


def collect(waves, tokens):
    """At most one block per side. 8.3 returns a slice, or the original on fallback."""
    stats = Counter()
    blocks = []
    for samples, (_, cut) in zip(waves, tokens, strict=True):
        stats["takes"] += 1
        if cut is samples:
            stats["fallback"] += 1
            continue
        trim = profile.PROFILE["trim"]
        spans = profile.detect_segments(
            samples, profile.RATE, method="energy", frame_ms=float(trim["frame_ms"]),
            hop_ms=float(trim["hop_ms"]), energy_threshold_ratio=trim["energy_threshold_ratio"])
        require(len(spans) == 1, "Expected a single accepted interval")
        start, stop = spans[0]
        pad = profile.RATE*trim["pad_ms"]//1000
        left, right = max(0, start-pad), min(len(samples), stop+pad)
        require(np.array_equal(cut, samples[left:right]), "Unexpected crop")
        peak = np.max(np.mean(windows(samples)**2, axis=1))
        before = len(blocks)
        for i in (left-GUARD-BLOCK, right+GUARD):
            if i < 0 or i+BLOCK > len(samples):
                stats["short"] += 1
                continue
            block = samples[i:i+BLOCK]
            status = classify(block, peak)
            stats[status] += 1
            if status == "accepted":
                blocks.append(block)
                stats["high_zcr"] += int(np.mean(np.diff(np.signbit(block))) >= .25)
        stats["contributors"] += int(len(blocks) > before)
    keys = ("takes", "fallback", "short", "zero", "loud", "periodic", "accepted", "high_zcr", "contributors")
    require(sum(stats[k] for k in keys[2:7]) == 2*(stats["takes"]-stats["fallback"]),
            "Incomplete side accounting")
    return blocks, {k: stats[k] for k in keys}


def fit_background(acoustics, training_blocks):
    """Copy only the silence dictionaries; never rebind the frozen quantizer."""
    require(len(training_blocks) > 0 and all(len(b) == BLOCK for b in training_blocks),
            "Expected nonempty training background")
    observations = [acoustics.observations(block) for block in training_blocks]
    x = np.concatenate([obs["continuous"] for obs in observations])
    require(np.isfinite(x).all() and len(x) == 8*len(training_blocks), "Invalid training frames")
    symbols = np.concatenate([obs["discrete"] for obs in observations])
    counts = np.bincount(symbols, minlength=digits.K+1)+.5
    mean = np.mean(x, axis=0, keepdims=True)
    variance = np.maximum(np.mean((x-mean)**2, axis=0, keepdims=True), .01)
    emissions = {"discrete": {"b": (counts/counts.sum())[None, :]},
                 "continuous": {"mu": mean, "var": variance}}
    return {kind: {**models, digits.SILENCE: {**models[digits.SILENCE], **emissions[kind]}}
            for kind, models in acoustics.models.items()}


def scoring_masks(tokens, cores, gap, reference, frames):
    interior = audit.regions(tokens, cores, gap, reference, frames) == "interior"
    onset = np.zeros(frames, dtype=bool)
    offset = np.zeros(frames, dtype=bool)
    for segment in reference:
        ids = segment.start+np.flatnonzero(interior[segment.start:segment.stop])
        if segment.label in ("seis", "siete"):
            onset[ids[:5]] = True
        if segment.label in ("seis", "tres"):
            offset[ids[-5:]] = True
    return dict(interior=interior, onset=onset, offset=offset)


def occupation(masks, segments, frames):
    silence = np.zeros(frames, dtype=bool)
    for segment in segments:
        if segment.label == digits.SILENCE:
            silence[segment.start:segment.stop] = True
    counts = {}
    for name, mask in masks.items():
        counts[name+"_frames"] = int(mask.sum())
        counts[name+"_silence"] = int(np.count_nonzero(silence & mask))
    return counts
