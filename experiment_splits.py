"""Deterministic grouped train/validation/test membership using metadata only."""
import hashlib
import numpy as np


def grouped_split(records, protocol, seed=13, restarts=24):
    if protocol not in ("clip", "speaker"):
        raise ValueError("Unknown protocol")
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, record in enumerate(records):
        keys = [("source", record["source"]), ("duplicate", record["duplicate"])]
        if protocol == "speaker":
            keys.append(("speaker", record["speaker"]))
        for key in keys:
            if key in seen:
                parents[find(i)] = find(seen[key])
            seen[key] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    labels = sorted({r["label"] for r in records})
    y = {label: i for i, label in enumerate(labels)}
    z = np.zeros((len(groups), len(labels)), dtype=int)
    for g, indices in enumerate(groups):
        for i in indices:
            z[g, y[records[i]["label"]]] += 1
    total = z.sum(axis=0)
    target = np.array([.6, .2, .2])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        fold = rng.choice(3, size=len(groups), p=target)
        counts = np.stack([z[fold == k].sum(axis=0) for k in range(3)])
        for _ in range(12):
            moved = False
            for g in rng.permutation(len(groups)):
                cols = np.flatnonzero(z[g])
                delta = z[g, cols]
                old_fold = fold[g]
                counts[old_fold, cols] -= delta
                old = counts[:, cols]
                new = old + delta
                def cost(c):
                    return (((c / total[cols] - target[:, None]) ** 2)
                            + 100 * (c == 0)
                            + 10 * ((c < 2) & (np.arange(3)[:, None] == 0))).sum(axis=1)
                score = cost(new) - cost(old)
                chosen = old_fold if score[old_fold] <= score.min() + 1e-10 else int(score.argmin())
                counts[chosen, cols] += delta
                fold[g] = chosen
                moved |= chosen != old_fold
            if not moved:
                break
        score = (int((counts == 0).sum()), int((counts[0] < 2).sum()),
                 float(((counts / total - target[:, None]) ** 2).sum()))
        if best is None or score < best[0]:
            best = score, fold.copy()
    if best[0][0] or best[0][1]:
        raise ValueError("Could not cover all classes with two training examples and separate validation/test")
    result = [[] for _ in range(3)]
    for g, indices in enumerate(groups):
        result[int(best[1][g])].extend(records[i]["id"] for i in indices)
    return [sorted(indices) for indices in result]


def leakage_counts(records, splits):
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate record identity")
    if len(set().union(*map(set, splits))) != sum(map(len, splits)):
        raise ValueError("Split membership overlaps")
    if set().union(*map(set, splits)) != set(by_id):
        raise ValueError("Split membership is incomplete")
    result = {}
    for field in ("source", "duplicate", "speaker"):
        sets = [{by_id[i][field] for i in split} for split in splits]
        result[field] = [len(sets[a] & sets[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    return result


def capped_membership(records, splits, caps=(5, 1, 1), seed=13):
    by_id = {r["id"]: r for r in records}
    result = []
    for split, cap in zip(splits, caps):
        selected = []
        for label in sorted({by_id[i]["label"] for i in split}):
            candidates = [i for i in split if by_id[i]["label"] == label]
            candidates.sort(key=lambda i: hashlib.sha256((str(seed) + i).encode()).hexdigest())
            selected.extend(candidates[:cap])
        result.append(sorted(selected))
    return result
