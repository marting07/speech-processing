"""Exact MSWC metadata joins without inferring speaker identities from filenames."""
import csv
import unicodedata
from pathlib import Path


def nfc(value):
    return unicodedata.normalize("NFC", value)


def metadata_index(root, languages=("es",)):
    index = {}
    for language in languages:
        path = Path(root) / language / (language + "_splits.csv")
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = nfc(language + ":" + row["WORD"] + ":" + Path(row["LINK"]).name)
                if key in index:
                    raise ValueError("Ambiguous MSWC metadata join")
                index[key] = dict(row, language=language)
    return index


def join_metadata(entries, root, language="es"):
    index = metadata_index(root, (language,))
    joined = []
    for entry in entries:
        if entry.get("feature_type", "mfcc") != "mfcc" or entry.get("dataset_language") != language:
            continue
        row = index.get(nfc(entry.get("source_utterance", "")))
        if row is None:
            raise ValueError("Unknown MSWC source")
        if nfc(entry["label"]) != nfc(language + ":" + row["WORD"]):
            raise ValueError("MSWC word mismatch")
        speaker = row["SPEAKER"]
        if row["VALID"] != "True" or len(speaker) != 128 or any(c not in "0123456789abcdefABCDEF" for c in speaker):
            raise ValueError("Invalid MSWC row or unknown speaker")
        joined.append((entry, row))
    if not joined:
        raise ValueError("No matching MFCC records")
    return joined
