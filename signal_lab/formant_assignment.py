"""4.5.1: read-only audit of the 4.5 path. References never enter track()."""
from dataclasses import replace

import numpy as np

from .formant_tracking import best_path, track
from .multiorder import _pools
from .pole_models import fit_bank, prepare
from .vowel_space import FRAME, FS, token

EPS = 1e-8


def replay(samples):
    fit = track(samples)
    panel = prepare(samples, FS)
    pools = _pools(panel, fit_bank(panel, "Burg"))
    path = best_path(pools)
    for i, (frame, pick) in enumerate(zip(pools, path, strict=True)):
        if frame is None:
            if pick is not None or not np.isnan(fit.measured[i]).all():
                raise ValueError("Gap mismatch")
        elif not (np.array_equal(frame.hz[pick], fit.measured[i])
                  and np.array_equal(frame.order[pick], fit.orders[i])
                  and np.array_equal(frame.bw[pick], fit.bandwidth[i])):
            raise ValueError("Replay differs from frozen observations")
    return fit, pools, path


def costs(pools, path):
    local = np.array([p.consensus[pick, np.arange(3)].sum()
                      for p, pick in zip(pools, path, strict=True)])
    hz = np.array([p.hz[pick] for p, pick in zip(pools, path, strict=True)])
    continuity = np.minimum(abs(np.diff(hz, axis=0))/150., 3.)
    return local, continuity


def contrast(pools, path, limits):
    """Reoptimize one contiguous run and return per-frame and per-edge deltas."""
    if not limits or any(not np.any(mask) for mask in limits.values()):
        raise ValueError("No feasible alternative")
    start, end = min(limits), max(limits)+1
    if any(p is None for p in pools[start:end]):
        raise ValueError("Restrictions must belong to one continuous run")
    while start and pools[start-1] is not None:
        start -= 1
    while end < len(pools) and pools[end] is not None:
        end += 1
    block = list(pools[start:end])
    old_local, old_edges = costs(block, path[start:end])
    # Preserve original pole indices and tie order; never mutate the frozen pools.
    for i, allowed in limits.items():
        block[i-start] = replace(pools[i], triples=pools[i].triples[allowed])
    alt = best_path(block)
    new_local, new_edges = costs(block, alt)
    local, edges = new_local-old_local, new_edges-old_edges
    if local.sum()+edges.sum() < -EPS:
        raise ArithmeticError("Constrained path beats original optimum")
    return start, local, edges


def explain(pools, path, i, allowed):
    """Minimum excess cost of requiring an allowed triple at i, free elsewhere."""
    start, delta, transitions = contrast(pools, path, {i: allowed})
    point = delta[i-start]
    local = delta.sum()
    edges = transitions.sum(axis=0)
    gap = local+edges.sum()
    if gap <= EPS:
        reason = "tie"
    elif local < -EPS:
        reason = "continuity"
    elif edges.sum() < -EPS:
        reason = "local"
    else:
        reason = "neither_improves"
    return dict(reason=reason, point=point, local=local, edge_f1=edges[0],
                edge_f2=edges[1], edge_f3=edges[2], gap=gap)


def classify(frame, pick, k, target):
    """Distinguish a missing supported pole from an inadmissible role."""
    near = abs(frame.hz-target) <= 100
    allowed = near[frame.triples[:, k]]
    if near[pick[k]]:
        return "hit", allowed
    if not near.any():
        return "absent", allowed
    return ("omitted" if allowed.any() else "blocked"), allowed


def contained(times, ref):
    starts = np.rint(times*FS-(FRAME-1)/2).astype(int)
    return (starts >= ref.start*FS/1000) & (starts+FRAME <= ref.end*FS/1000)


def joint_loss(fit, pools, path, ref):
    """Exploratory: require both roles throughout a jointly lost nucleus."""
    inside = contained(fit.times, ref)
    target = np.asarray(ref.hz[1:], float)
    frames = np.flatnonzero(inside)
    limits = {}
    stats = dict(frames=len(frames), valid=0, joint_possible=0, local_joint=0,
                 dp_joint=0, f2_at_f3=0, f3_at_f2=0, both_above=0, both_below=0)
    for i in frames:
        p = pools[i]
        if p is None:
            continue
        limits[i] = (abs(p.hz[p.triples[:, 1:]]-target) <= 100).all(axis=1)
        y = fit.measured[i, 1:]
        stats["valid"] += 1
        stats["joint_possible"] += int(limits[i].any())
        stats["local_joint"] += int((abs(fit.local[i, 1:]-target) <= 100).all())
        stats["dp_joint"] += int((abs(y-target) <= 100).all())
        stats["f2_at_f3"] += int(abs(y[0]-target[1]) <= 100)
        stats["f3_at_f2"] += int(abs(y[1]-target[0]) <= 100)
        stats["both_above"] += int((y > target+100).all())
        stats["both_below"] += int((y < target-100).all())
    if stats["joint_possible"] != len(frames) or not len(frames):
        return stats, None
    start, local, transitions = contrast(pools, path, limits)
    mask = inside[start:start+len(local)]
    delta = transitions.sum(axis=1)
    within = mask[1:] & mask[:-1]
    crossing = mask[1:] != mask[:-1]
    margin = dict(local_inside=local[mask].sum(), local_outside=local[~mask].sum(),
                  inner=delta[within].sum(), boundary=delta[crossing].sum(),
                  outer=delta[~(within | crossing)].sum())
    margin["gap"] = sum(margin.values())
    stats["better_inside"] = int(margin["local_inside"]+margin["inner"] < -EPS)
    stats["worse_boundary"] = int(margin["boundary"] > EPS)
    stats["strict_loss"] = int(margin["gap"] > EPS)
    # Remove exterior context without reframing or changing any candidate.
    core = [pools[i] for i in frames]
    picks = best_path(core)
    isolated = np.array([p.hz[j] for p, j in zip(core, picks, strict=True)])
    stats["isolated_hits"] = int((abs(isolated[:, 1:]-target) <= 100).all(axis=1).sum())
    stats["isolated_nuclei"] = int((abs(token(isolated)[1:]-target) <= 100).all())
    return stats, margin


def inspect(fit, pools, path, ref):
    """Yield nucleus decisions and their diagnostic frames, never clip IDs."""
    inside = contained(fit.times, ref)
    medians = [token(values[inside]) for values in (fit.local, fit.measured, fit.smoothed)]
    for k in (1, 2):
        target = ref.hz[k]
        if target is None:
            continue
        if medians[0] is None:
            yield k+1, "abstain", None, []
            continue
        local, dp, smooth = [abs(m[k]-target) <= 100 for m in medians]
        group = (("both_miss", "recovered"), ("lost", "both_hit"))[int(local)][int(dp)]
        frames = []
        for i in np.flatnonzero(inside):
            frame = pools[i]
            if frame is None:
                frames.append(dict(status="gap"))
                continue
            status, allowed = classify(frame, path[i], k, target)
            hz = fit.measured[i]
            row = dict(status=status, local_hit=abs(fit.local[i, k]-target) <= 100,
                       below=hz[k] < target-100, above=hz[k] > target+100)
            if status != "hit":
                for j in range(3):
                    if j != k:
                        row[f"in_f{j+1}"] = abs(hz[j]-target) <= 100
                others = [v for j, v in enumerate(ref.hz) if v is not None and j != k]
                row["matches_other"] = any(abs(hz[k]-v) <= 100 for v in others)
                row["no_known_match"] = bool(others) and not row["matches_other"]
                row["no_control"] = not others
            if status == "omitted":
                row.update(explain(pools, path, i, allowed))
            frames.append(row)
        yield k+1, group, int(smooth)-int(dp), frames
