"""BIOMEX-DB v1: explain inventory anomalies without unpacking RAR members."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import struct
import sys
from zipfile import BadZipFile, ZipFile
from zlib import crc32

from scripts.inventory_biomex import GROUPS, require, voice_pairs


# Only the legacy, single-volume RAR layout used by this release.
MAGIC = b"Rar!\x1a\x07\x00"
BLOCK = struct.Struct("<HBHH")
VOICE = re.compile(rb"([^/]+)/voice/\1_([0-9]{2})(g04|g10)_(10|[1-9])( \([0-9]+\))?\.(wav|lab)")


def voice_headers(data):
    """Return normalized paths and declared (unpacked size, CRC32), never payloads."""
    require(data.startswith(MAGIC), "Unsupported RAR format")
    offset = len(MAGIC)
    files = {}
    while offset + BLOCK.size <= len(data):
        checksum, kind, flags, length = BLOCK.unpack_from(data, offset)
        header = data[offset:offset+length]
        require(length >= BLOCK.size and len(header) == length
                and crc32(header[2:]) & 0xffff == checksum, "Bad RAR header")
        offset += length
        if kind == 0x73:
            require(offset-length == len(MAGIC) and length >= 13 and not flags & 0x8081,
                    "Unsupported main header")
            continue
        require(offset-length > len(MAGIC), "Missing main header")
        if kind == 0x7b:
            require(offset == len(data) and not flags & 0x8001 and files, "Bad end marker")
            return files
        require(kind == 0x74 and length >= 32 and flags & 0x8000 and not flags & 0x107,
                "Unsupported file header")
        packed, size, checksum = struct.unpack_from("<IIxI", header, 7)
        name_size, = struct.unpack_from("<H", header, 26)
        require(0 < name_size <= length-32 and packed <= len(data)-offset, "Truncated member")
        offset += packed
        name = header[32:32+name_size].lower().replace(b"\\", b"/")
        if name.endswith((b".wav", b".lab")):
            require(name not in files and not flags & 0x200, "Ambiguous Voice header")
            files[name] = (size, checksum)
    raise ValueError("Missing end marker")


def summarize(files):
    baseline = voice_pairs(files)
    slots = defaultdict(set)
    extra, unpaired = Counter(), Counter()
    tags = set()
    for path, signature in files.items():
        match = VOICE.fullmatch(path)
        require(match, "Unexpected voice path")
        _, tag, group, index, suffix, ext = match.groups()
        key = group.decode().upper()
        tags.add(tag)
        other = path[:-3] + (b"lab" if ext == b"wav" else b"wav")
        if other not in files:
            unpaired[f"{key}_{ext.decode()}"] += 1
        if suffix:
            plain = path[:match.start(5)]+path[match.end(5):]
            require(plain in files, "Suffix without base file")
            result = "same" if signature == files[plain] else "different"
            extra[f"{key}_{ext.decode()}_{result}"] += 1
        else:
            slots[tag, key, int(index)].add(ext)
    complete = sum(all(slots.get((tag, g, n)) == {b"wav", b"lab"}
                       for g in GROUPS for n in range(1, 11)) for tag in tags)
    return dict(inventory=dict(baseline), tags=len(tags), complete_tags=complete,
                suffix_comparisons=dict(extra), unpaired=dict(unpaired),
                distinct_wav=len({v for k, v in files.items() if k.endswith(b".wav")}),
                distinct_lab=len({v for k, v in files.items() if k.endswith(b".lab")}))


def audit(path):
    require(not path.is_symlink() and path.is_file(), "Expected local ZIP")
    names, signatures = set(), set()
    cross = set()
    cases, totals = [], Counter()
    with ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = item.filename.casefold()
            require(name.endswith(".rar") and name not in names and len(names) < 51
                    and 0 < item.file_size <= 512*1024**2, "Unexpected ZIP member")
            names.add(name)
            files = voice_headers(archive.read(item))
            keys = {(k[-3:], v) for k, v in files.items()}
            cross.update(signatures & keys)
            signatures.update(keys)
            report = summarize(files)
            totals.update(report["inventory"])
            if (report["tags"] != 1 or report["complete_tags"] != 1
                    or report["suffix_comparisons"]):
                cases.append(report)
    require(len(names) == 51, "Expected the complete release")
    return dict(containers=len(names), totals=dict(totals), shared_signatures=len(cross),
                anomalies=sorted(cases, key=lambda c: json.dumps(c, sort_keys=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    try:
        report = audit(parser.parse_args().zip)
    except (OSError, RuntimeError, ValueError, BadZipFile):
        sys.exit("Check local BIOMEX-DB v1 ZIP, header integrity and naming conventions")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
