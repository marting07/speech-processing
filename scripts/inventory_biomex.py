"""8.8.1: count Voice pairs from official ZIP/RAR headers, never extract files."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

from experiments.biomex_881 import GROUPS, require

SHEETS = (b".xls", b".xlsx", b".ods")


def list_headers(container):
    require(container.startswith(b"Rar!\x1a\x07"), "Expected RAR")
    result = subprocess.run(["bsdtar", "-tf", "-"], input=container, capture_output=True,
                            timeout=120, check=True)
    return result.stdout.splitlines()


def voice_pairs(headers):
    """Inspect paths, not contents. The group marker is not a participant ID."""
    pairs = {}
    for raw in headers:
        path = raw.lower().replace(b"\\", b"/")
        if not path.endswith((b".wav", b".lab")):
            continue
        stem, suffix = path.rsplit(b".", 1)
        parts = stem.split(b"/")
        require(len(parts) == 3 and parts[1] == b"voice" and all(parts)
                and parts[0] not in (b".", b".."), "Unknown Voice layout")
        seen = pairs.setdefault(stem, set())
        require(suffix not in seen, "Duplicate Voice member")
        seen.add(suffix)
    counts, slots = Counter(), set()
    for stem, seen in pairs.items():
        counts["wav"] += b"wav" in seen
        counts["lab"] += b"lab" in seen
        if len(seen) != 2:
            counts["unpaired"] += 1
            continue
        match = re.fullmatch(rb"[^/_]+_[^/_]*(g04|g10)_(0?[1-9]|10)", stem.split(b"/")[-1])
        if not match:
            counts["other_pairs"] += 1
            continue
        slot = (match[1], int(match[2]))
        if slot in slots:
            counts["repeated_slots"] += 1
        slots.add(slot)
        counts[match[1].decode("ascii").upper()] += 1
    return counts


def inventory(path):
    require(not path.is_symlink() and path.is_file(), "Expected local ZIP")
    totals, names, complete, sheets = Counter(), set(), 0, 0
    with ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename.casefold()
            if name.encode().endswith(SHEETS):
                sheets += 1
                continue
            require(name.endswith(".rar") and name not in names and len(names) < 51
                    and 0 < member.file_size <= 512*1024**2, "Unexpected ZIP layout")
            names.add(name)
            # ZipFile.read validates the outer CRC. No inner payload is requested.
            headers = list_headers(archive.read(member))
            sheets += sum(h.lower().endswith(SHEETS) for h in headers)
            counts = voice_pairs(headers)
            totals.update(counts)
            complete += (all(counts[g] == 10 for g in GROUPS)
                         and counts["wav"] == counts["lab"] == 20 and not counts["repeated_slots"])
    require(names, "No RAR containers")
    return dict(containers=len(names), complete_containers=complete, spreadsheet_headers=sheets,
                **{key: totals[key] for key in (*GROUPS, "wav", "lab", "unpaired",
                                               "other_pairs", "repeated_slots")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = inventory(args.zip)
    except (OSError, RuntimeError, ValueError, BadZipFile, subprocess.SubprocessError):
        sys.exit("Check ZIP integrity, RAR layout and bsdtar availability")
    print(json.dumps(report, sort_keys=True))
    if report["containers"] != 51 or report["complete_containers"] != 51:
        sys.exit("Nonstandard package: review coverage privately")


if __name__ == "__main__":
    main()
