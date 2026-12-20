"""4.8.9: compare frozen F3 competitors; no change to tracking or selection."""
import numpy as np

from .burg_geometry import acoustic
from .formant_assignment import EPS
from .formant_consensus import leading
from .formant_costs import TERMS, check
from .formant_energy import GRID, db, power
from .pole_models import ORDERS


def classify(correct, incorrect, outside, hit):
    if "F3" not in outside.split("+"):
        return None
    if hit:
        return "control"
    if outside == "F3":
        return "only_f3"
    if outside != "F2+F3":
        raise ValueError("Unexpected F1 error in frozen cohort")
    return "reassigned" if incorrect[2] == correct[1] else "other_double"


def votes(frame, pole, path):
    """Recompute the best proximity vote per other order for the F3 slot."""
    if path not in ("4.5", "D"):
        raise ValueError("Unknown path")
    indices = np.arange(len(frame.hz)) if path == "4.5" else np.unique(frame.triples[:, 2])
    per_order = []
    for order in ORDERS:
        if order == frame.order[pole]:
            continue
        group = indices[frame.order[indices] == order]
        if len(group):
            distance = abs(frame.hz[group]-frame.hz[pole]).min()
            per_order.append(max(0., 1.-distance/150.))
    total = sum(per_order)
    score = total/len(per_order) if path == "D" and per_order else total
    return dict(eligible=len(per_order), backing=sum(x > 0 for x in per_order), vote=float(score))


def continuity(pools, mask, i, hz, order):
    neighbors = same = any_order = 0
    for j in (i-1, i+1):
        if not 0 <= j < len(pools) or not mask[j]:
            continue
        neighbors += 1
        pool = pools[j]
        if pool is not None:
            indices = np.unique(pool.triples[:, 2])
            near = abs(pool.hz[indices]-hz) <= 100.
            any_order += int(near.any())
            same += int((near & (pool.order[indices] == order)).any())
    return dict(neighbors=neighbors, same_order=same, any_order=any_order)


def acoustic_features(clean, mixture, hz):
    base = acoustic(clean, mixture, hz)
    dist = abs(GRID-hz)
    local = dist <= 180
    for name, spectrum in (("clean", clean), ("noise", mixture-clean)):
        magnitude2 = abs(spectrum)**2
        base[name+"_power"] = float(power(spectrum)[local].sum())
        base[name+"_contrast"] = float(db(magnitude2[dist <= 100].mean(),
                                          magnitude2[dist <= 500].mean()))
    check(db(base["clean_power"], base["noise_power"]), base["local_snr_db"])
    return base


def fixed_lower(ranking, incorrect, target):
    """Cheapest compatible F3 within tolerance without moving either lower pole."""
    frame = ranking.frame
    pick = frame.triples[incorrect]
    eligible = ((frame.triples[:, :2] == pick[:2]).all(axis=1)
                & (abs(frame.hz[frame.triples[:, 2]]-target) <= 100.))
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        return dict(replacements=0, replacement_pole="", replacement_gap="")
    best = candidates[ranking.scores[candidates].argmin()]
    gap = float(ranking.scores[best]-ranking.scores[incorrect])
    check(gap, (ranking.values[best, 2]-ranking.values[incorrect, 2]).sum())
    return dict(replacements=len(candidates), replacement_pole=int(frame.triples[best, 2]),
                replacement_gap=gap)


def measure(path, ranking, comparison, ref, pools, mask, i, clean, mixture):
    frame = ranking.frame
    a, b = comparison.correct, comparison.incorrect
    if b is None:
        return None
    c, w = frame.triples[a], frame.triples[b]
    outside = "+".join(f"F{k+1}" for k in range(3) if abs(frame.hz[w[k]]-ref[k]) > 100)
    group = classify(c, w, outside, comparison.hit)
    if group is None:
        return None
    delta = ranking.values[a]-ranking.values[b]
    gap = float(delta[2].sum())
    lower = float(delta[:2].sum())
    check(gap+lower, ranking.scores[a]-ranking.scores[b])
    replacement = fixed_lower(ranking, b, ref[2])
    if not comparison.hit and replacement["replacements"] and replacement["replacement_gap"] < -EPS:
        raise ArithmeticError("Cheaper F3 at fixed lower poles")
    row = dict(group=group, outside=outside, dp_hit=int(comparison.dp_hit),
               final_hit=int(comparison.final_hit), f2_match=int(abs(frame.hz[w[2]]-ref[1]) <= 100.),
               f2_ref=ref[1], f3_ref=ref[2], f2_correct_pole=c[1], f2_incorrect_pole=w[1],
               joint_gap=gap+lower, lower_gap=lower, f3_gap=gap,
               leader=leading(-delta[2] if comparison.hit else delta[2]), **replacement)
    for term, value in zip(TERMS, delta[2], strict=True):
        row["cost_"+term] = float(value)
    for prefix, idx, pole in (("c", a, c[2]), ("i", b, w[2])):
        hz, order = frame.hz[pole], frame.order[pole]
        v = votes(frame, pole, path)
        check(-.6*v["vote"], ranking.values[idx, 2, TERMS.index("support")])
        metrics = dict(pole=pole, hz=hz, order=order, bw=frame.bw[pole], **v,
                       **acoustic_features(clean, mixture, hz),
                       **continuity(pools, mask, i, hz, order))
        row.update({prefix+"_"+k: value for k, value in metrics.items()})
    row["shared_bins"] = int(((abs(GRID-row["i_hz"]) <= 180)
                              & (abs(GRID-row["c_hz"]) <= 180)).sum())
    return row
