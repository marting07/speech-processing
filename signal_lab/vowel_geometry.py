"""4.4.3: temporal geometry of frozen E scores, independent of annotations."""
from math import isfinite, log10


def db(a, b):
    return 10*log10(a/b)


def _peaks(times, scores):
    """Yield the first center and edge status of each maximal plateau."""
    i = 0
    while i < len(times):
        j = i+1
        value = scores[times[i]]
        while j < len(times) and scores[times[j]] == value:
            j += 1
        left, right = i == 0, j == len(times)
        if (left or scores[times[i-1]] < value) and (right or scores[times[j]] < value):
            yield times[i], left or right
        i = j


def geometry(scores):
    """Return clip-level measurements and a time-ordered path; no cross-gap slopes."""
    if not scores:
        return {}, []
    if any((t-35) % 10 or t < 35 or not isfinite(v) or v <= 0 for t, v in scores.items()):
        raise ValueError("Expected positive finite scores on the 70 ms window grid")
    times = sorted(scores)
    winner = max(times, key=scores.get)
    runs = []
    for t in times:
        if not runs or t != runs[-1][-1]+10:
            runs.append([])
        runs[-1].append(t)

    def slope(t):
        return db(scores[t], scores[t-10]) if t in scores and t-10 in scores else None

    stats = dict(winner_ms=winner, runs=len(runs), peaks=0, edge_peaks=0, valleys=0,
                 entry_db=slope(winner), exit_db=slope(winner+10), previous_ms=None,
                 previous_edge=None, separation_ms=None, margin_db=None, depth_db=None)
    path = []
    for number, run in enumerate(runs, 1):
        peaks = dict(_peaks(run, scores))
        stats["peaks"] += len(peaks)
        stats["edge_peaks"] += sum(peaks.values())
        stats["valleys"] += len(peaks)-1
        previous = None
        for t in run:
            depth = None
            if t in peaks and previous is not None:
                floor = min(scores[k] for k in range(previous, t+1, 10))
                depth = db(min(scores[previous], scores[t]), floor)
            if t == winner:
                stats.update(winner_edge=peaks[t], history_ms=t-run[0],
                             shape="start" if t == run[0] else "rise")
                if previous is not None:
                    stats.update(shape="valley", previous_ms=previous,
                                 previous_edge=peaks[previous], separation_ms=t-previous,
                                 margin_db=db(scores[t], scores[previous]), depth_db=depth)
            path.append(dict(run=number, center_ms=t, relative_db=db(scores[t], scores[winner]),
                             slope_db=slope(t), peak=t in peaks, edge=peaks.get(t),
                             preceding_valley_db=depth))
            if t in peaks:
                previous = t
    return stats, path
