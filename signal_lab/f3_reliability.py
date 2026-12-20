"""4.9.4: offline indicators of F3 risk, independent of evaluation labels."""
from itertools import groupby
from math import isfinite, sqrt

from .formant_history import forward
from .multiorder import ORDERS, support

INDICATORS = {
    "update": ("innovation", "discrepancy", "lack_support"),
    "restart": ("discrepancy", "lack_support"),
    "singleton": ("lack_support",),
}


def indicators(trace, history, frame, i):
    """No target, donor bank, smoothed trajectory or outcome is an input score."""
    start, stop = int(history.start[i]), int(history.stop[i])
    if frame is None or not 0 <= start <= i < stop <= len(trace.measured):
        raise ValueError("Missing F3 detection or interval")
    hz = trace.measured[:, 2]
    pick = int(trace.path[i, 2])
    if not 0 <= pick < len(frame.hz) or frame.hz[pick] != hz[i]:
        raise ValueError("Different F3 pole")
    risk = len(ORDERS)-1-float(support(frame.hz, frame.order)[pick])
    neighbors = [hz[j] for j in (i-1, i+1) if start <= j < stop]
    gap = abs(float(hz[i]-sum(neighbors)/len(neighbors))) if neighbors else None
    innovation = None
    if i > start:
        log = forward(hz[start:i+1], history.bw[start:i+1, 2])
        _, residual, s, _, filtered = log[-1]
        if filtered != history.filtered[i] or not isfinite(s) or s <= 0:
            raise ArithmeticError("Inconsistent frozen prediction")
        innovation = abs(float(residual))/sqrt(s)
    stratum = "update" if i > start else "restart" if neighbors else "singleton"
    scores = dict(innovation=innovation, discrepancy=gap, lack_support=risk)
    if not all(isfinite(scores[k]) and scores[k] >= 0 for k in INDICATORS[stratum]):
        raise ArithmeticError("Invalid risk indicator")
    return dict(stratum=stratum, start=start, stop=stop, dp=float(hz[i]),
                order=int(frame.order[pick]), neighbors=len(neighbors), **scores)


def upper_quartile(scores):
    values = sorted(scores)
    if not values or not all(map(isfinite, values)):
        raise ValueError("Expected a finite calibration sample")
    return values[(3*len(values)-1)//4]


def discrimination(scores, errors):
    """AUROC by concordant pairs; average precision at distinct thresholds."""
    pairs = list(zip(scores, errors, strict=True))
    if any(not isfinite(s) or y not in (0, 1) for s, y in pairs):
        raise ValueError("Expected finite scores and binary labels")
    pos = sum(y for _, y in pairs)
    neg = len(pairs)-pos
    if not pos or not neg:
        return None, None
    tp = seen = concordant = 0
    ap = 0.
    for _, block in groupby(sorted(pairs, reverse=True), key=lambda pair: pair[0]):
        labels = [y for _, y in block]
        n = sum(labels)
        concordant += (len(labels)-n)*(tp+n/2)
        tp += n
        seen += len(labels)
        ap += (n/pos)*(tp/seen)
    return concordant/(pos*neg), ap
