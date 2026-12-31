"""Shared pytest fixtures to isolate DiffLens tests from user config/cache paths."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from difflens.api import create_app
from difflens.schemas import GpuInfo
from difflens.storage import RunStore


@pytest.fixture(autouse=True)
def _isolate_hosts_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from reading or writing the user's real ~/.config/difflens/hosts.toml."""
    monkeypatch.setenv("DIFFLENS_HOSTS_CONFIG", str(tmp_path / "hosts.toml"))


@pytest.fixture
def cli_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunStore:
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    return RunStore(home=home)


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "difflens.preflight.detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Mock GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")],
    )


@pytest.fixture
def api_store(tmp_path: Path) -> RunStore:
    return RunStore(home=tmp_path / "api_home")


@pytest.fixture
def api_client(api_store: RunStore) -> TestClient:
    client = TestClient(create_app(store=api_store, auth_token="tok"), raise_server_exceptions=False)
    client.headers["X-DiffLens-Token"] = "tok"
    return client
