"""4.10.1: bookkeeping for paired, frozen formant hit paths."""
from typing import NamedTuple


class Hits(NamedTuple):
    available: int
    local_f3: int
    dp_f3: int
    final_f3: int
    final_f2: int
    final_joint: int

    @classmethod
    def read(cls, row):
        hit = cls(*(int(row[k]) for k in cls._fields))
        detected, f1 = int(row["detected"]), int(row["final_f1"])
        if any(x not in (0, 1) for x in (*hit, detected, f1)):
            raise ValueError("Nonbinary hit")
        if (max(hit.local_f3, hit.dp_f3) > hit.available or max(hit) > detected
                or f1 > detected or hit.final_joint != f1*hit.final_f2*hit.final_f3):
            raise ValueError("Inconsistent formant path")
        return hit

    def code(self):
        return "p" + "".join(map(str, self[:4]))


EDGES = ("local", "dp", "smooth")
ORIGINS = ("retained", "both_missed", "both_hit", "reversed")


def compare(burg, variant):
    """All changes are variant minus Burg; never condition on shared detection."""
    row = {"n": 1}
    for name, old, new in zip(Hits._fields, burg, variant, strict=True):
        row[name] = new-old
        row[name+"_gain"] = int(old < new)
        row[name+"_loss"] = int(old > new)
    for prefix, path in (("burg", burg), ("variant", variant)):
        row[prefix+"_without"] = path.final_f3*(1-path.available)
        for edge, old, new in zip(EDGES, path[:3], path[1:4], strict=True):
            row[f"{prefix}_{edge}_recover"] = int(old < new)
            row[f"{prefix}_{edge}_drop"] = int(old > new)
    for edge, start, end in zip(EDGES, Hits._fields[:3], Hits._fields[1:4], strict=True):
        row["delta_"+edge] = row[end]-row[start]

    # Classify final disagreements by the two earlier DP decisions.
    for label, winner, loser in (("gain", variant, burg), ("loss", burg, variant)):
        origin = (("both_missed", "reversed"), ("retained", "both_hit"))[winner.dp_f3][loser.dp_f3]
        for key in ORIGINS:
            row[label+"_"+key] = int(winner.final_f3 > loser.final_f3 and origin == key)
    row["f2_up_f3_down"] = int(row["final_f2"] == 1 and row["final_f3"] == -1)
    row["f2_down_f3_up"] = int(row["final_f2"] == -1 and row["final_f3"] == 1)
    return row


def reconcile(row):
    """Check aggregate accounting using within-bank transitions and between-bank pairs."""
    balance = row["available"]
    for edge, stage in zip(EDGES, Hits._fields[1:4], strict=True):
        shift = row["variant_"+edge+"_recover"]-row["variant_"+edge+"_drop"]
        shift -= row["burg_"+edge+"_recover"]-row["burg_"+edge+"_drop"]
        balance += shift
        if shift != row["delta_"+edge] or balance != row[stage]:
            raise ArithmeticError("Stage imbalance")
    for label in ("gain", "loss"):
        if sum(row[label+"_"+key] for key in ORIGINS) != row["final_f3_"+label]:
            raise ArithmeticError("Unclassified final disagreement")
    for name in Hits._fields:
        if row[name] != row[name+"_gain"]-row[name+"_loss"]:
            raise ArithmeticError("Pair imbalance")
