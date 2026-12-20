"""Dictionary storage and schema helpers for speech recognition entries."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from typing import Any, Callable, Dict, List, Optional


class DictionaryCorruptionError(ValueError):
    """Raised when an existing dictionary cannot be safely read or replaced."""


def _validate_entries(entries: Any) -> None:
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("Dictionary must be a JSON array of objects")


def load_dictionary(path: str) -> List[Dict[str, Any]]:
    """Read entries, recovering trailing text only after a complete JSON array.

    Missing files return []; incomplete or invalid files raise
    DictionaryCorruptionError and are never treated as empty dictionaries.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
    except FileNotFoundError:
        return []
    except UnicodeDecodeError as error:
        raise DictionaryCorruptionError(f"Dictionary '{path}' is not valid UTF-8; file left unchanged.") from error

    try:
        start = re.match(r"[ \t\r\n]*", text).end()
        # Decode the entire first array, not a prefix ending at a nested feature bracket.
        data, _ = json.JSONDecoder().raw_decode(text, idx=start)
        _validate_entries(data)
        return data
    except ValueError as error:
        raise DictionaryCorruptionError(
            f"Dictionary '{path}' is incomplete or invalid; file left unchanged."
        ) from error


def _write_dictionary_atomically(path: str, entries: List[Dict[str, Any]]) -> None:
    target = os.path.abspath(path)
    try:
        existing_mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        existing_mode = None

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=os.path.dirname(target),
            prefix=f".{os.path.basename(target)}.", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = file.name
            json.dump(entries, file, indent=2)
            if existing_mode is not None:
                os.fchmod(file.fileno(), existing_mode)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def save_dictionary(path: str, entries: List[Dict[str, Any]]) -> None:
    """Atomically save entries, refusing to overwrite an invalid dictionary."""
    _validate_entries(entries)
    load_dictionary(path)
    _write_dictionary_atomically(path, entries)


def append_entry(
    path: str,
    entry: Dict[str, Any],
    *,
    validate: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
) -> None:
    """Atomically append one entry after optional validation of the updated dictionary."""
    if not isinstance(entry, dict):
        raise ValueError("Dictionary entry must be an object")
    entries = load_dictionary(path)
    entries.append(entry)
    if validate is not None:
        validate(entries)
    _write_dictionary_atomically(path, entries)
