"""8.8.2: count session 01 from headers or stage explicitly approved development pairs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from zlib import crc32

from scripts import audit_biomex_headers as headers
from scripts import benchmark_biomex as frozen
from scripts.benchmark_biomex import paced, require
from scripts.inventory_biomex import list_headers

CONTROLS = {
    "scripts/audit_biomex_headers.py": "74e2892d6ec16983945262ed74cfc46df320e102d2418bffcbf0e81557514745",
    "scripts/inventory_biomex.py": "6fa8bc05cd6620d12437f0dcd27c09d7e25cc52b0388f1c4b8d923b933ca320b",
    "scripts/benchmark_biomex.py": "7f23e7dcfccf64aca300ec01db2ef4f80a35ef1ca86a3c83db88f8f3f7502f69",
    "experiments/biomex_881.py": "55e14be797f1532a6d4d8de4213d3cbb159adf0322271ea1119c28e6dfb07332",
}
SLOTS = {(group, n) for group in paced.GROUPS for n in range(1, 11)}
CODE = re.compile("[a-z][0-9]{3}")


def verify():
    frozen.verify()
    for name, expected in CONTROLS.items():
        require(frozen.digest(frozen.ROOT/name) == expected, "Changed 8.8.1 control")


def containers(archive):
    items = {}
    for item in archive.infolist():
        if item.is_dir():
            continue
        code = Path(item.filename).stem.lower()
        require(item.filename.lower().endswith(".rar") and CODE.fullmatch(code)
                and code not in items and 0 < item.file_size <= 512*1024**2,
                "Unexpected or ambiguous container")
        items[code] = item
    require(len(items) == 51, "Incomplete release")
    return items


def select(code, files):
    selected, excluded = {}, Counter()
    for name in files:
        m = headers.VOICE.fullmatch(name)
        require(m and m[1] == code.encode(), "Mismatched container or unexpected name")
        if m[5] or m[2] != b"01":
            excluded["suffix" if m[5] else "other_session"] += 1
            continue
        key = (m[3].decode().upper(), int(m[4]), m[6].decode())
        require(key not in selected, "Duplicate slot")
        selected[key] = name
    require(set(selected) == {(g, n, ext) for g, n in SLOTS for ext in ("wav", "lab")},
            "Incomplete session 01; no fallback")
    return selected, excluded


def coverage(archive):
    counts = Counter()
    for code, item in containers(archive).items():
        files = headers.voice_headers(archive.read(item))
        selected, excluded = select(code, files)
        counts["containers"] += 1
        counts.update(excluded)
        counts["review_pairs" if excluded else "standard_pairs"] += len(selected)//2
        for group, _, ext in selected:
            if ext == "wav":
                counts[group] += 1
    return dict(counts)


def normalize(raw, samples, group):
    """Preserve integer HTK boundaries, including intervals marked SILENCIO."""
    lines = []
    for line in raw.decode("utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        require(len(fields) == 3 and all(re.fullmatch("[0-9]{1,10}", t) for t in fields[:2]),
                "Expected integer HTK ticks")
        start, stop, label = fields
        label = label.lower()
        if label == "silencio":
            label = "sil"
        lines.append(f"{start} {stop} {label}\n")
    converted = "".join(lines).encode()
    paced.transcript(converted, "htk", samples, group)
    return converted


def reviewed_plan(path, expected, historical):
    raw = paced.corpus.profile._read_local_bytes(path, 2**22, "Invalid plan size")
    require(sha256(raw).hexdigest() == expected, "Unreviewed plan")
    plan = json.loads(raw.decode("utf-8"), object_pairs_hook=paced.natural._unique)
    flags = {"authorized", "adults_verified", "independent_of_cv7", "independent_of_natural"}
    require(isinstance(plan, dict) and set(plan) == flags | {"doi", "dev", "test"}
            and plan["doi"] == paced.DOI and all(plan[k] is True for k in flags)
            and all(isinstance(plan[k], list) and plan[k] for k in ("dev", "test")),
            "Expected reviewed adult development and sealed test")
    speakers = {r["speaker"].casefold(): "cv7" for r in historical}
    sources = {r["clip"].casefold() for r in historical}
    fingerprints = {r["pcm_sha256"] for r in historical}
    sessions, owners, by_code = {}, set(), {}
    rows = []
    for split in ("test", "dev"):
        for row in plan[split]:
            fields = {"speaker", "session", "source", "pcm_sha256"} if split == "test" else {
                "speaker", "session", "code", "rar_sha256", "verified", "sources"}
            require(isinstance(row, dict) and set(row) == fields
                    and all(paced.natural._id(row[k]) for k in ("speaker", "session")),
                    "Invalid row or exposed test data")
            speaker, session = row["speaker"].casefold(), row["session"].casefold()
            require(speakers.setdefault(speaker, split) == split
                    and sessions.setdefault(session, speaker) == speaker, "Participant or session overlap")
            if split == "test":
                h = row["pcm_sha256"]
                require(isinstance(h, str) and paced.HASH.fullmatch(h) and h not in fingerprints,
                        "Invalid sealed fingerprint")
                fingerprints.add(h)
                rows.append(dict(split=split, **row))
                ids = [row["source"]]
            else:
                require(row["verified"] is True and isinstance(row["code"], str)
                        and isinstance(row["rar_sha256"], str) and paced.HASH.fullmatch(row["rar_sha256"])
                        and CODE.fullmatch(row["code"].lower()), "Unverified participant")
                code = row["code"].lower()
                require(code not in by_code and speaker not in owners, "Duplicate development assignment")
                owners.add(speaker)
                by_code[code] = row
                mapping = row["sources"]
                require(isinstance(mapping, dict) and set(mapping) == {f"{g}_{i}" for g, i in SLOTS},
                        "Expected explicit source per slot")
                ids = mapping.values()
            for value in ids:
                require(paced.natural._id(value) and value.casefold() not in sources, "Duplicate source")
                sources.add(value.casefold())
    return by_code, dict(doi=paced.DOI, units="htk", rows=rows, **{k: True for k in flags})


def read_member(data, name, signature):
    size, crc = signature
    limit = 65536 + (2*paced.MAX_FRAMES if name.lower().endswith(b".wav") else 0)
    require(0 < size <= limit, "Unsupported member size")
    result = subprocess.run(["bsdtar", "-xOf", "-", "--", name.decode("ascii")],
                            input=data, capture_output=True, check=True, timeout=120)
    require(len(result.stdout) == size and crc32(result.stdout) == crc, "Changed member")
    return result.stdout


def save(path, data):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(data)


def stage(archive, by_code, ledger, output, historical):
    items = containers(archive)
    require(by_code.keys() <= items.keys(), "Missing approved code")
    # Inspect all requested headers before the first extraction. Never use a
    # different session or choose among alternate labels without adjudication.
    def reviewed_bytes(code):
        data = archive.read(items[code])
        require(sha256(data).hexdigest() == by_code[code]["rar_sha256"], "Changed development archive")
        return data

    approved = {}
    for code in sorted(by_code):
        files = headers.voice_headers(reviewed_bytes(code))
        selected, excluded = select(code, files)
        require(not excluded, "Container requires version review")
        approved[code] = selected, files
    output.mkdir(mode=0o700)
    for code, (selected, files) in approved.items():
        data = reviewed_bytes(code)
        paths = {p.lower(): p for p in list_headers(data)}
        row = by_code[code]
        for group, series in sorted(SLOTS):
            stem = f"pair{len(ledger['rows']):05}"
            for ext in ("wav", "lab"):
                key = selected[group, series, ext]
                require(key in paths, "Unexpected archive listing")
                raw = read_member(data, paths[key], files[key])
                if ext == "lab":
                    samples = len(paced.read_pcm(output/(stem+".wav")))//2
                    raw = normalize(raw, samples, group)
                save(output/(stem+"."+ext), raw)
            ledger["rows"].append(dict(split="dev", speaker=row["speaker"], session=row["session"],
                                       source=row["sources"][f"{group}_{series}"], verified=True,
                                       group=group, series=series, stem=stem,
                                       pcm_sha256=None, lab_sha256=None))
    draft = output/"draft.json"
    save(draft, json.dumps(ledger, sort_keys=True, indent=2).encode())
    pinned = paced.preflight(draft, frozen.digest(draft), historical, prepare=True)
    verify()
    save(output/"biomex-pinned.json", json.dumps(pinned, sort_keys=True, indent=2).encode())
    return {"dev_pairs": len(approved)*len(SLOTS)}


def run(path, plan=None, sha256=None, models=None, selection=None, output=None):
    verify()
    require(path.is_file() and not path.is_symlink(), "Expected local ZIP")
    with ZipFile(path) as archive:
        if all(v is None for v in (plan, sha256, models, selection, output)):
            result = coverage(archive)
        else:
            require(all((plan, sha256, models, selection, output)) and not output.exists(),
                    "Supply all preparation arguments and a new destination")
            train, valid = frozen.digits.selection(selection, frozen.corpus.metadata(models))
            by_code, ledger = reviewed_plan(plan, sha256, train+valid)
            with TemporaryDirectory(dir=output.parent) as tmp:
                stage_dir = Path(tmp)/"panel"
                result = stage(archive, by_code, ledger, stage_dir, train+valid)
                require(not output.exists() and not output.is_symlink(), "New destination required")
                stage_dir.rename(output)
    verify()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="path", type=Path, required=True)
    for key in ("plan", "models", "selection", "output"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--sha256")
    try:
        print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))
    except (OSError, RuntimeError, ValueError, BadZipFile, subprocess.SubprocessError):
        sys.exit("Check ZIP, permissions, approved plan, versions and development pairs")


if __name__ == "__main__":
    main()
