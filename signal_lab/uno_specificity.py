"""4.4.8: fixed 500-1000 Hz comparisons, independent of the E selector."""
from .uno_bands import WIDTHS, contrast, spectrum

MODES = ("transition", "source_matched", "target_matched",
         "source_adjacent", "target_adjacent")


def pairs(samples, source, target, width):
    """Return non-overlapping, chronological windows with no boundary repair."""
    if width not in WIDTHS:
        raise ValueError("Unsupported width")
    for bounds in (source, target):
        if bounds is not None and not 0 <= bounds[0] < bounds[1] <= samples/8:
            raise ValueError("Invalid annotation")
    out = {}

    def frame(t):
        return slice(8*t, 8*(t+width))

    gap = None
    if source and target and source[1] <= target[0]:
        gap = target[0]-source[1]
        if min(source[1]-source[0], target[1]-target[0]) >= width:
            out["transition"] = frame(source[1]-width), frame(target[0])
    for mode, distance in (("adjacent", 0), ("matched", gap)):
        if distance is None:
            continue
        span = 2*width+distance
        if source and source[1]-source[0] >= span:
            out["source_"+mode] = frame(source[1]-span), frame(source[1]-width)
        if target and target[1]-target[0] >= span:
            out["target_"+mode] = frame(target[0]), frame(target[0]+span-width)
    return out


def measure(x, windows):
    """Reuse each frame across comparisons, keeping absolute and relative change."""
    profiles = {}
    result = {}
    for name, pair in windows.items():
        for s in pair:
            if s.start not in profiles:
                profiles[s.start] = spectrum(x[s])
        a, b = (profiles[s.start] for s in pair)
        if a is None or b is None:
            continue
        delta = contrast(a, b)
        if delta["pooled_db"] is not None:
            result[name] = delta["pooled_db"], float(delta["pp"][2:4].sum())
    return result
