"""A private byte-offset cache for explicit subsets of a trusted JSONL dataset."""

import fcntl
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

from evaluator.contracts import Example

INDEX_VERSION = 1


def _signature(source: BinaryIO) -> tuple[int, int, int, int, int]:
    info = os.fstat(source.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unchanged(source: BinaryIO, path: Path, signature: tuple[int, int, int, int, int]) -> bool:
    info = path.stat()
    current = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return _signature(source) == signature == current


def _build_index(source: BinaryIO) -> dict[str, list[int]]:
    source.seek(0)
    entries: dict[str, list[int]] = {}
    while True:
        offset = source.tell()
        raw = source.readline()
        if not raw:
            return entries
        if not raw.strip():
            continue
        try:
            example = Example.model_validate_json(raw)
        except ValueError:
            raise ValueError(f"invalid train dataset row at byte {offset}") from None
        if not example.id.strip() or example.id in entries:
            raise ValueError("train dataset must have unique nonblank IDs")
        entries[example.id] = [offset, len(raw)]


def _cached_index(
    path: Path, source: Path, signature: tuple[int, int, int, int, int],
) -> dict[str, list[int]] | None:
    try:
        cache = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(cache, dict) or cache.get("version") != INDEX_VERSION
        or cache.get("source") != str(source) or cache.get("signature") != list(signature)
    ):
        return None
    entries = cache.get("entries")
    if not isinstance(entries, dict) or cache.get("record_count") != len(entries):
        return None
    ranges = []
    for identifier, entry in entries.items():
        if (
            not isinstance(identifier, str) or not identifier.strip()
            or not isinstance(entry, list) or len(entry) != 2
            or any(type(value) is not int for value in entry)
            or entry[0] < 0 or entry[1] <= 0 or entry[0] + entry[1] > signature[2]
        ):
            return None
        ranges.append((entry[0], entry[0] + entry[1]))
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:], strict=False)):
        return None
    return entries


def _save_index(
    path: Path, source: Path, signature: tuple[int, int, int, int, int],
    entries: dict[str, list[int]],
) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({
                "version": INDEX_VERSION, "source": str(source), "signature": signature,
                "record_count": len(entries), "entries": entries,
            }, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _selected_rows(
    source: BinaryIO, entries: dict[str, list[int]], identifiers: Sequence[str],
) -> list[Example]:
    if any(identifier not in entries for identifier in identifiers):
        raise ValueError("unknown train example ID in selected subset")
    examples = []
    for identifier in identifiers:
        offset, length = entries[identifier]
        source.seek(offset)
        raw = source.read(length)
        try:
            example = Example.model_validate_json(raw)
        except ValueError:
            raise ValueError("indexed train row does not match its cached position") from None
        if len(raw) != length or example.id != identifier:
            raise ValueError("indexed train row does not match its cached position")
        examples.append(example)
    return examples


def load_indexed_examples(
    dataset_path: Path, index_path: Path, identifiers: Sequence[str],
) -> list[Example]:
    """Scan once to validate/index all rows, then seek only the requested examples."""
    if (
        isinstance(identifiers, str | bytes)
        or any(not isinstance(identifier, str) or not identifier.strip()
               for identifier in identifiers)
        or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError("selected train IDs must be unique and nonblank")
    source_path = dataset_path.resolve(strict=True)
    index_path = index_path.absolute()
    lock_path = index_path.with_name(index_path.name + ".lock")
    if source_path in (index_path.resolve(), lock_path.resolve()):
        raise ValueError("dataset and index must use separate files")
    if index_path.is_symlink() or lock_path.is_symlink():
        raise ValueError("dataset index and lock cannot be symlinks")
    index_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lock_path.open("a+b") as lock, source_path.open("rb") as source:
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        signature = _signature(source)
        entries = _cached_index(index_path, source_path, signature)
        if entries is None:
            entries = _build_index(source)
            if not _unchanged(source, source_path, signature):
                raise ValueError("train dataset changed while building its index")
            _save_index(index_path, source_path, signature, entries)
        if any(identifier not in entries for identifier in identifiers):
            raise ValueError("unknown train example ID in selected subset")
        try:
            examples = _selected_rows(source, entries, identifiers)
        except ValueError:
            # A damaged cache must not silently select a different example.
            entries = _build_index(source)
            if not _unchanged(source, source_path, signature):
                raise ValueError("train dataset changed while rebuilding its index") from None
            _save_index(index_path, source_path, signature, entries)
            examples = _selected_rows(source, entries, identifiers)
        if not _unchanged(source, source_path, signature):
            raise ValueError("train dataset changed while reading selected examples")
        return examples
