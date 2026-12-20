"""4.9.7: follow a clean LPC anchor along a fixed noise-amplitude grid."""
from dataclasses import dataclass

from .f3_roots import status
from .formant_motion import Pole, anchor, nearest

STEPS = 8
CROSSES = ("frequency", "width", "same_step", "none", "censored")


@dataclass(frozen=True)
class Path:
    points: tuple[Pole, ...]
    stride: int
    stop: str

    @property
    def endpoint(self):
        return self.points[-1] if self.stop == "complete" else None


def follow(groups, active, target, stride=1):
    """No target enters a link decision. A broken link terminates this path."""
    if len(groups) != STEPS+1 or len(active) != len(groups) or stride not in (1, 2, STEPS):
        raise ValueError("Unexpected amplitude grid")
    source = anchor(groups[0], target)
    if source is None:
        return Path((), stride, "no_anchor")
    if sum(z.admitted and abs(z.hz-target) == abs(source.hz-target) for z in groups[0]) != 1:
        return Path((), stride, "source_tie")
    points = [source]
    for k in range(stride, STEPS+1, stride):
        current = groups[k]
        if current is None:
            return Path(tuple(points), stride, "unresolved" if active[k] else "gate")
        if not current:
            return Path(tuple(points), stride, "empty")
        dest = nearest(current, points[-1])
        if dest is None or nearest(groups[k-stride], dest) is not points[-1]:
            return Path(tuple(points), stride, "ambiguous")
        points.append(dest)
    return Path(tuple(points), stride, "complete")


def accepted(pole, target):
    return pole.admitted and abs(pole.hz-target) <= 100


def first_cross(frequency, width, complete):
    if frequency is None and width is None:
        return "none" if complete else "censored"
    if frequency == width:
        return "same_step"
    if width is None or (frequency is not None and frequency < width):
        return "frequency"
    return "width"


def events(path, states, target):
    if not path.points:
        return dict(first=None, frequency=None, width=None, movement=None, lost=None,
                    reentry=None, replacement=None, retained=None, uninterrupted=None)
    src = path.points[0]
    frequency = width = movement = lost = reentry = replacement = None
    for j, p in enumerate(path.points[1:], 1):
        k = j*path.stride
        if abs(p.hz-target) > 100:
            frequency = frequency or k
        if p.bw > 600:
            width = width or k
        if abs(p.hz-src.hz) > 100:
            movement = movement or k
        if not accepted(p, target):
            lost = lost or k
            if states[k] == "accepted":
                replacement = replacement or k
        elif lost:
            reentry = reentry or k
    complete = path.endpoint is not None
    return dict(first=first_cross(frequency, width, complete), frequency=frequency,
                width=width, movement=movement, lost=lost, reentry=reentry,
                replacement=replacement,
                retained=int(accepted(path.endpoint, target)) if complete else None,
                uninterrupted=int(complete and lost is None))


def agreement(a, b):
    if not a.points or not b.points:
        return "no_anchor"
    if a.endpoint is None:
        return "neither" if b.endpoint is None else "second_only"
    if b.endpoint is None:
        return "first_only"
    return "same" if a.endpoint is b.endpoint else "different"


def inspect(groups, active, target):
    states = [status(g, target, flag) for g, flag in zip(groups, active, strict=True)]
    fine, coarse, direct = (follow(groups, active, target, s) for s in (1, 2, STEPS))
    result = dict(fine_direct=agreement(fine, direct), coarse_direct=agreement(coarse, direct),
                  fine_coarse=agreement(fine, coarse))
    for prefix, path in (("fine", fine), ("coarse", coarse)):
        result[prefix+"_stop"] = path.stop
        result[prefix+"_break"] = len(path.points)*path.stride if path.points and not path.endpoint else None
        for name, value in events(path, states, target).items():
            result[prefix+"_"+name] = value
    for k, state in enumerate(states):
        p = fine.points[k] if k < len(fine.points) else None
        result[f"state{k}"] = state
        result[f"hz{k}"] = p.hz if p else None
        result[f"bw{k}"] = p.bw if p else None
        result[f"valid{k}"] = int(accepted(p, target)) if p else None
    return result
