"""Bundled agent skill playbook for DiffLens."""

from __future__ import annotations

from pathlib import Path


def get_skill_path() -> Path:
    """Return the absolute path to the bundled SKILL.md file."""
    return Path(__file__).resolve().parent / "SKILL.md"


def read_skill_text() -> str:
    """Read and return the bundled SKILL.md contents."""
    return get_skill_path().read_text(encoding="utf-8")
