"""Prompt suites and eval files for the GUI: list them in a folder, and say what is wrong with one before a run starts."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

FileKind = Literal["suite", "results"]

SUFFIXES: dict[str, tuple[str, ...]] = {"suite": (".jsonl", ".json", ".yaml", ".yml"), "results": (".jsonl", ".json")}
MAX_FILES = 2000  # in one folder
MAX_CHECK_BYTES = 256 * 1024 * 1024  # the run reads a larger file, but a check on each choice would take too long


def list_files(folder: Path, kind: FileKind) -> list[dict[str, Any]]:
    """The files in a folder that can be of this kind, by their suffix."""
    files: list[dict[str, Any]] = []
    with os.scandir(folder) as entries:
        for entry in islice(entries, MAX_FILES):
            try:
                if not entry.name.lower().endswith(SUFFIXES[kind]) or not entry.is_file():
                    continue
                stat = entry.stat()
            except OSError:
                continue
            files.append(
                {
                    "name": entry.name,
                    "path": entry.path,
                    "is_dir": False,
                    "is_file": True,
                    "is_checkpoint": False,
                    "size_bytes": stat.st_size,
                    "saved_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                }
            )
    return files


def _problem_text(exc: Exception, path: Path) -> str:
    """The error of a loader in one line, without the path, because the page shows it at the field of the file."""
    if isinstance(exc, UnicodeDecodeError):
        return "The file is not UTF-8 text."
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        return f"{where}: {first['msg']}" if where else str(first["msg"])
    names = "|".join(re.escape(str(p)) for p in (path, path.resolve()))
    text = re.sub(rf" in '(?:{names})'| of (?:{names})(?= )| \((?:{names})\)|: (?:{names})$", "", str(exc))
    return " ".join(text.split())


def describe_file(path: str, kind: FileKind, load: Callable[[Path], tuple[int, str | None]]) -> dict[str, Any]:
    """Read one file. `load` returns the number of rows and a note, or raises what the run would raise.

    `problem` is None for a file that a run can use.
    """
    out: dict[str, Any] = {"path": path, "kind": kind, "count": None, "note": None, "problem": None}
    try:
        file = Path(path).expanduser()
        if file.is_dir():
            return {**out, "problem": "This is a folder. Choose a file in it."}
        if not file.is_file():
            return {**out, "problem": "There is no file at this path."}
        if file.stat().st_size > MAX_CHECK_BYTES:
            return {**out, "note": "Too large to check here"}
        count, note = load(file)
    except PermissionError:
        return {**out, "problem": "You do not have access to this file."}
    except FileNotFoundError as exc:  # the suite that a difflens.yaml names
        return {**out, "problem": f"The file that it names does not exist: {exc.filename}"}
    except OSError as exc:
        return {**out, "problem": f"The file cannot be read: {exc.strerror or type(exc).__name__}."}
    except (RuntimeError, ValueError) as exc:  # RuntimeError: `~name` for a user that does not exist
        return {**out, "problem": _problem_text(exc, Path(path).expanduser())}
    if count == 0:
        return {**out, "count": 0, "problem": "The file has no rows."}
    return {**out, "count": count, "note": note}
