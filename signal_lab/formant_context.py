"""4.5.2: change only the context of frozen 4.5 formant assignments."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .formant_assignment import contained, contrast
from .formant_tracking import best_path
from .vowel_space import token

ROLES = {"F2": (1,), "F3": (2,), "joint": (1, 2)}


def sweeps(left, right):
    return {
        "left": [(i, 0) for i in range(left+1)],
        "right": [(0, i) for i in range(right+1)],
        "both": [(min(i, left), min(i, right)) for i in range(max(left, right)+1)],
        "left_given_right": [(i, right) for i in range(left+1)],
        "right_given_left": [(left, i) for i in range(right+1)],
    }


@dataclass(frozen=True)
class Point:
    left: int
    right: int
    picks: np.ndarray
    hz: np.ndarray


def paths(pools, full, start, stop):
    """Compute each distinct window once. No target frequencies enter the DP."""
    if not 0 <= start < stop <= len(pools) or any(p is None for p in pools[start:stop]):
        raise ValueError("Expected an uninterrupted core")
    first, end = start, stop
    while first and pools[first-1] is not None:
        first -= 1
    while end < len(pools) and pools[end] is not None:
        end += 1
    left, right = start-first, end-stop

    @lru_cache(maxsize=None)
    def solve(l, r):
        selected = best_path(pools[start-l:stop+r])[l:l+stop-start]
        hz = np.array([p.hz[j] for p, j in zip(pools[start:stop], selected, strict=True)])
        return Point(l, r, np.array(selected), hz)

    if not np.array_equal(solve(left, right).picks, full[start:stop]):
        raise ValueError("Full-context solution does not reproduce 4.5")
    return {side: [solve(l, r) for l, r in steps]
            for side, steps in sweeps(left, right).items()}


def loss_cost(pools, start, previous, current):
    """Retain the previous core path, not its exterior, in the new window."""
    left, right = current.left, current.right
    n = len(current.picks)
    block = pools[start-left:start+n+right]
    path = best_path(block)
    limits = {left+i: (block[left+i].triples == pick).all(axis=1)
              for i, pick in enumerate(previous.picks)}
    _, local, edges = contrast(block, path, limits)
    edges = edges.sum(axis=1)
    end = left+n
    parts = dict(local_inside=local[left:end].sum(), inner=edges[left:end-1].sum(),
                 left_cross=edges[left-1] if left else 0.,
                 right_cross=edges[end-1] if right else 0.,
                 local_outside=local[:left].sum()+local[end:].sum(),
                 outer_edges=edges[:max(0, left-1)].sum()+edges[end:].sum())
    parts["gap"] = sum(parts.values())
    if not np.isclose(parts["gap"], local.sum()+edges.sum(), rtol=0, atol=1e-8):
        raise ArithmeticError("Incomplete loss decomposition")
    return parts


def decisions(points, roles, target):
    rows = []
    for i, p in enumerate(points):
        hz = p.hz[:, roles]
        hit = (abs(np.median(hz, axis=0)-target) <= 100).all()
        changed = i > 0 and not np.array_equal(p.picks[:, roles], points[i-1].picks[:, roles])
        rows.append(dict(left=p.left, right=p.right, frames=len(hz),
                         hits=int((abs(hz-target) <= 100).all(axis=1).sum()),
                         ok=int(hit), changed=int(changed)))
    return rows


def events(rows):
    first_change = next((i for i, r in enumerate(rows) if r["changed"]), None)
    good = [bool(r["ok"]) for r in rows]
    loss = good.index(False) if good[0] and not all(good) else None
    recovery = None
    persistent = None
    if loss is not None:
        recovery = next((i for i in range(loss+1, len(rows)) if good[i]), None)
        if not good[-1]:
            persistent = len(rows)-good[::-1].index(True)
    return dict(change=first_change, loss=loss, recovery=recovery, persistent=persistent)


def analyze(fit, pools, full, ref):
    inside = contained(fit.times, ref)
    local, dp = token(fit.local[inside]), token(fit.measured[inside])
    core = np.flatnonzero(inside)
    windows = None
    for name, roles in ROLES.items():
        if any(ref.hz[k] is None for k in roles):
            continue
        if local is None or dp is None:
            yield name, "abstain", {}
            continue
        target = np.array([ref.hz[k] for k in roles])
        before, after = [abs(hz[list(roles)]-target) <= 100 for hz in (local, dp)]
        if not before.all() or (after.any() and not after.all()):
            yield name, "other", {}
            continue
        if any(pools[i] is None for i in core):
            yield name, "interrupted", {}
            continue
        group = "control" if after.all() else "lost"
        if windows is None:
            windows = paths(pools, full, core[0], core[-1]+1)
        results = {}
        for direction, points in windows.items():
            rows = decisions(points, roles, target)
            timing = events(rows)
            i = timing["loss"]
            cost = None
            if name == "joint" and i is not None:
                cost = loss_cost(pools, core[0], points[i-1], points[i])
            results[direction] = rows, timing, cost
        yield name, group, results
