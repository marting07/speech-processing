"""4.8.12: topology and correspondence are separate diagnostics, not a tracker."""
from cmath import rect
from math import pi

from .burg_geometry import correspondence, topology
from .formant_motion import anchor, nearest
from .pole_models import FS, ORDERS

MATCHES = ("paired", "no_anchor", "empty", "forward_tie", "reverse_tie", "other_root")
MOVEMENT = ("delta_hz", "abs_hz", "delta_deg", "abs_deg", "delta_r", "delta_bw")


def closest_complex(poles, source):
    def point(z):
        return rect(z.radius, 2*pi*z.hz/FS)

    center = point(source)
    distances = [abs(point(z)-center) for z in poles]
    minimum = min(distances)
    return poles[distances.index(minimum)] if distances.count(minimum) == 1 else None


def reciprocal(clean, noisy, source, closest=nearest):
    if source is None:
        return "no_anchor", None
    if not noisy:
        return "empty", None
    candidate = closest(noisy, source)
    if candidate is None:
        return "forward_tie", None
    back = closest(clean, candidate)
    if back is None:
        return "reverse_tie", None
    if back is not source:
        return "other_root", None
    return "paired", candidate


def compare(clean, noisy, i, order, target):
    stats = topology(clean, noisy, i, order)
    if not stats["comparable"]:
        raise ArithmeticError("Cannot infer pair loss from a gated or unresolved polynomial")
    a, b = clean.rows[i][order], noisy.rows[i][order]
    src = anchor(a, target)
    match, dst = reciprocal(a, b, src)
    sensitivity, alt = reciprocal(a, b, src, closest_complex)
    movement = correspondence(a, b, src, target) if src is not None else {}
    if bool(movement.get("pairs")) != (dst is not None):
        raise ArithmeticError("Frequency match differs from 4.8.7")
    change = stats["noisy_pairs"]-stats["clean_pairs"]
    return dict(order=order, clean_pairs=stats["clean_pairs"], noisy_pairs=stats["noisy_pairs"],
                topology="fewer" if change < 0 else "more" if change > 0 else "same",
                match=match, complex_match=sensitivity, agree=int(dst is not None and dst is alt),
                source_hz=src.hz if src else "", dest_hz=dst.hz if dst else "",
                complex_hz=alt.hz if alt else "",
                outside=int(abs(dst.hz-target) > 100) if dst else "",
                wide=int(dst.bw > 600) if dst else "",
                **{k: movement.get(k, "") for k in MOVEMENT})


def cohort(row):
    if row["group"] == "missing" and row["stage_union"] == "absent":
        return "absent"
    if row["group"] == "available":
        return "control"
    return None


def measure(clean, noisy, row):
    i, target = row["frame"], row["f3_ref"]
    group = cohort(row)
    if group is None:
        return []
    results = []
    for order in ORDERS:
        obs = compare(clean, noisy, i, order, target)
        if group == "absent":
            distance = min((abs(z.hz-target) for z in noisy.rows[i][order]), default="")
            if distance != row[f"distance_{order}"] or (distance != "" and distance <= 100):
                raise ArithmeticError("Changed 4.8.11 stable pole distance")
        results.append(dict(config=row["config"], draw=row["draw"], frame=i, group=group,
                            f3_ref=target, **obs))
    return results
