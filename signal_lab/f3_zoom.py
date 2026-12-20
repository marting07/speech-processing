"""4.9.8: compare nested noise grids over the same 0–25% interval."""
from .f3_ramp import Path, STEPS, accepted, agreement, events, follow
from .f3_roots import status
from .formant_motion import nearest

STRIDES = {"fine": 1, "middle": 2, "original": 4}
CHECKPOINTS = (4, 8)
SCALE = 32


def original_grid(groups, active, fine):
    """Replay the first two links of 4.9.7, not the rest of that experiment."""
    if not fine.points:
        return Path((), 4, fine.stop)
    points = [fine.points[0]]
    for k in CHECKPOINTS:
        current = groups[k]
        if current is None:
            return Path(tuple(points), 4, "unresolved" if active[k] else "gate")
        if not current:
            return Path(tuple(points), 4, "empty")
        dest = nearest(current, points[-1])
        if dest is None or nearest(groups[k-4], dest) is not points[-1]:
            return Path(tuple(points), 4, "ambiguous")
        points.append(dest)
    return Path(tuple(points), 4, "complete")


def prefix(path, k):
    if k not in CHECKPOINTS or k % path.stride:
        raise ValueError("Not a common checkpoint")
    n = 1+k//path.stride
    return Path(path.points[:n], path.stride, "complete" if len(path.points) >= n else path.stop)


def inspect(groups, active, target):
    states = [status(g, target, flag) for g, flag in zip(groups, active, strict=True)]
    fine = follow(groups, active, target)
    paths = dict(fine=fine, middle=follow(groups, active, target, 2),
                 original=original_grid(groups, active, fine))
    row = {}
    for mode, path in paths.items():
        row[mode+"_stop"] = path.stop
        row[mode+"_break"] = len(path.points)*path.stride if path.points and not path.endpoint else None
        for name, value in events(path, states, target).items():
            row[mode+"_"+name] = value
    for k in range(STEPS+1):
        pole = fine.points[k] if k < len(fine.points) else None
        row[f"state{k}"] = states[k]
        row[f"hz{k}"] = pole.hz if pole else None
        row[f"bw{k}"] = pole.bw if pole else None
        row[f"valid{k}"] = int(accepted(pole, target)) if pole else None
    for k in CHECKPOINTS:
        partial = {m: prefix(p, k) for m, p in paths.items()}
        for name, p in partial.items():
            row[f"{name}_step{k}"] = p.stop
            row[f"{name}_cross{k}"] = events(p, states, target)["first"]
        for left, right in (("fine", "original"), ("middle", "original"), ("fine", "middle")):
            row[f"{left}_{right}{k}"] = agreement(partial[left], partial[right])
    return row, paths["original"]


def check_original(row, path, old, target):
    """Check only the historical prefix; a later break must not censor it."""
    for j in range(3):
        pole = path.points[j] if j < len(path.points) else None
        expected = {f"state{j}": row[f"state{j*4}"], f"hz{j}": pole.hz if pole else "",
                    f"bw{j}": pole.bw if pole else "",
                    f"valid{j}": int(accepted(pole, target)) if pole else ""}
        if any(str(value) != old[key] for key, value in expected.items()):
            raise ArithmeticError("Different 4.9.7 prefix")
    stop = old["fine_stop"]
    if old["fine_break"] and int(old["fine_break"]) > 2:
        stop = "complete"
    if path.stop != stop:
        raise ArithmeticError("Different 4.9.7 stopping rule")
    for event in ("frequency", "width", "movement", "lost", "reentry", "replacement"):
        value = old["fine_"+event]
        k = int(value)*4 if value and int(value) <= 2 else None
        if row["original_"+event] != k:
            raise ArithmeticError("Different 4.9.7 crossing")
