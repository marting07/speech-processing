"""4.5.3: attribute frozen DP costs without changing pole selection."""
from dataclasses import replace

import numpy as np

from .formant_assignment import EPS, costs
from .formant_context import loss_cost
from .formant_tracking import best_path
from .multiorder import support
from .pole_models import ORDERS, burg, information_scores, prepare
from .vocal_tract import FS

TERMS = ("width", "contrast", "mdl", "range", "support")


def check(actual, expected):
    if not np.allclose(actual, expected, atol=EPS, rtol=0):
        raise ArithmeticError("Mismatch with frozen cost")


def components(frame, spectrum, mdl):
    """Return [pole, role, term], reconstructing the 4.2 Consensus score."""
    grid = np.linspace(0., FS/2, len(spectrum))
    distance = abs(frame.hz[:, None]-grid)

    def power(radius):
        mask = distance <= radius
        return (mask @ (spectrum**2))/mask.sum(axis=1)

    ratio = np.clip(power(100)/np.maximum(power(500), 1e-30), 0., 3.)
    penalty = np.clip((mdl-mdl.min())/20., 0., 2.)
    lower, upper = [150, 500, 1700], [1050, 2800, 3500]
    outside = np.maximum(0, lower-frame.hz[:, None])+np.maximum(0, frame.hz[:, None]-upper)
    result = np.stack(np.broadcast_arrays(
        frame.bw[:, None]/450., -.4*ratio[:, None],
        .4*penalty[np.searchsorted(ORDERS, frame.order), None], outside/100.,
        -.6*support(frame.hz, frame.order)[:, None]), axis=-1)
    check(result[:, :, :4].sum(axis=2), frame.local)
    check(result.sum(axis=2), frame.consensus)
    return result


def term_bank(audio, fit, pools):
    panel = prepare(audio, FS)
    check(panel.magnitude, fit.magnitude)
    frames = panel.frames[panel.periodic]
    scores = information_scores(frames, dict(burg(frames)))["MDL"]
    return {i: components(pools[i], panel.magnitude[i], mdl)
            for i, mdl in zip(np.flatnonzero(panel.periodic), scores, strict=True)
            if pools[i] is not None}


def compare(pools, bank, start, previous, current):
    """Keep the last core fixed, not the exterior, and solve on the new window."""
    left, right = current.left, current.right
    end = left+len(current.picks)
    origin = start-left
    block = pools[origin:origin+end+right]
    if origin < 0 or len(block) != end+right or any(p is None for p in block):
        raise ValueError("Incomplete context")
    free = best_path(block)
    if not np.array_equal(free[left:end], current.picks):
        raise ValueError("Current core does not match the free path")
    forced = list(block)
    for j, pick in enumerate(previous.picks, left):
        frame = block[j]
        allowed = (frame.triples == pick).all(axis=1)
        if allowed.sum() != 1:
            raise ValueError("Unknown or non-unique core triplet")
        forced[j] = replace(frame, triples=frame.triples[allowed])
    fixed = best_path(forced)
    if not np.array_equal(fixed[left:end], previous.picks):
        raise ValueError("Core constraint not respected")

    def evaluate(path):
        local, edges = costs(block, path)
        terms = np.stack([bank[origin+j][pick, np.arange(3)] for j, pick in enumerate(path)])
        check(terms.sum(axis=(1, 2)), local)
        frequencies = np.array([frame.hz[pick] for frame, pick in zip(block, path, strict=True)])
        return terms, edges, abs(np.diff(frequencies, axis=0))

    base, base_edges, free_hz = evaluate(free)
    other, other_edges, fixed_hz = evaluate(fixed)
    delta, transitions = other-base, other_edges-base_edges
    # For each side, walk outwards; edge 1 crosses the core boundary.
    trace = []
    for side, length in (("left", left), ("right", right)):
        for d in range(1, length+1):
            j = left-d if side == "left" else end+d-1
            e = j if side == "left" else j-1
            trace.append((side, d, delta[j], transitions[e], base[j], base_edges[e],
                          free_hz[e], fixed_hz[e]))
    exterior = np.zeros((3, len(TERMS)))
    outer = np.zeros(3)
    crosses = {side: np.zeros(3) for side in ("left", "right")}
    for side, d, local, edge, *_ in trace:
        exterior += local
        if d == 1:
            crosses[side] = edge
        else:
            outer += edge
    inner = transitions[left:end-1].sum(axis=0)
    inside = delta[left:end].sum(axis=0)
    totals = dict(local_inside=inside.sum(), inner=inner.sum(),
                  left_cross=crosses["left"].sum(), right_cross=crosses["right"].sum(),
                  local_outside=exterior.sum(), outer_edges=outer.sum())
    totals["gap"] = sum(totals.values())
    reference = loss_cost(pools, start, previous, current)
    for key, value in totals.items():
        check(value, reference[key])

    roles = []
    for k in range(3):
        roles.append(dict(**dict(zip(TERMS, exterior[k], strict=True)),
                          local_outside=exterior[k].sum(), local_inside=inside[k].sum(),
                          inner=inner[k], left_cross=crosses["left"][k],
                          right_cross=crosses["right"][k], outer_edges=outer[k]))
    return totals, roles, trace


def acoustic(pair):
    """Total variation and energy ratio for a pair of one-sided FFT magnitudes."""
    power = np.square(np.asarray(pair, float))
    if power.ndim != 2 or len(power) != 2 or power.shape[1] < 2:
        raise ValueError("Expected two spectra")
    power[:, 1:-1] *= 2
    energy = power.sum(axis=1)
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Undefined spectral comparison")
    distribution = power/energy[:, None]
    return (.5*abs(distribution[1]-distribution[0]).sum(),
            10*np.log10(energy[1]/energy[0]))


def region(center_ms, marks):
    return next((phone for phone, (lo, hi) in marks.items() if lo <= center_ms < hi), None)
