"""Shared pytest fixtures to isolate DiffLens tests from user config/cache paths."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_hosts_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from reading or writing the user's real ~/.config/difflens/hosts.toml."""
    monkeypatch.setenv("DIFFLENS_HOSTS_CONFIG", str(tmp_path / "hosts.toml"))
