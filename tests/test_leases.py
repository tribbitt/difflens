"""Unit tests for local GPU lease locking and backend detection (remote/leases.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from difflens.remote.leases import (
    LeaseConflictError,
    _pid_is_alive,
    _process_start_token,
    acquire_lease,
    list_active_leases,
    release_lease,
    resolve_gpu_lease_key,
)


def test_gpu_lease_lifecycle_and_conflict(tmp_path: Path) -> None:
    lease_dir = tmp_path / "leases"
    lease = acquire_lease("cuda:0", run_id="run_a", owner="cli", ttl_sec=600, lease_dir=lease_dir)
    assert lease.path.is_file()

    active = list_active_leases(lease_dir=lease_dir)
    assert len(active) == 1
    assert active[0]["run_id"] == "run_a"
    assert active[0]["gpu_key"] == "cuda:0"

    with pytest.raises(LeaseConflictError) as exc_info:
        acquire_lease("cuda:0", run_id="run_b", owner="gui", ttl_sec=600, lease_dir=lease_dir)
    assert exc_info.value.holder["run_id"] == "run_a"

    release_lease(lease)
    assert not lease.path.exists()
    assert list_active_leases(lease_dir=lease_dir) == []

    # Now run_b can acquire cleanly
    lease_b = acquire_lease("cuda:0", run_id="run_b", owner="gui", ttl_sec=600, lease_dir=lease_dir)
    assert lease_b.run_id == "run_b"
    release_lease(lease_b)


def test_gpu_lease_stale_pid_and_expired_cleanup(tmp_path: Path) -> None:
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir(parents=True, exist_ok=True)

    # Dead PID lease should be reclaimed automatically
    dead_lock = lease_dir / "cuda_1.lock"
    dead_lock.write_text(
        json.dumps(
            {
                "run_id": "run_dead",
                "gpu_key": "cuda:1",
                "owner": "cli",
                "pid": 99999999,
                "acquired_at": time.time() - 10,
                "expires_at": time.time() + 3600,
            }
        ),
        encoding="utf-8",
    )
    lease = acquire_lease("cuda:1", run_id="run_fresh", lease_dir=lease_dir)
    assert lease.run_id == "run_fresh"
    release_lease(lease)

    # Non-local expired lease should be reclaimed automatically
    exp_lock = lease_dir / "cuda_2.lock"
    exp_lock.write_text(
        json.dumps(
            {
                "run_id": "run_expired_remote",
                "gpu_key": "cuda:2",
                "owner": "cli",
                "pid": os.getpid(),
                "hostname": "some-other-host.internal",
                "acquired_at": time.time() - 120,
                "expires_at": time.time() - 10,
            }
        ),
        encoding="utf-8",
    )
    assert list_active_leases(lease_dir=lease_dir) == []
    assert not exp_lock.exists()

    lease2 = acquire_lease("cuda:2", run_id="run_new", lease_dir=lease_dir)
    assert lease2.run_id == "run_new"
    release_lease(lease2)


def test_gpu_lease_not_stolen_while_local_pid_alive_and_canonical_key(tmp_path: Path) -> None:
    lease_dir = tmp_path / "leases"
    lease = acquire_lease("gpu:cuda:0", run_id="run_holder", ttl_sec=0, lease_dir=lease_dir)
    try:
        # Even though ttl_sec=0 (expires_at <= now), local PID is alive so lease must NOT be stolen
        active = list_active_leases(lease_dir=lease_dir)
        assert len(active) == 1
        assert active[0]["run_id"] == "run_holder"

        with pytest.raises(LeaseConflictError) as exc_info:
            acquire_lease("gpu:cuda:0", run_id="run_thief", ttl_sec=60, lease_dir=lease_dir)
        assert exc_info.value.holder["run_id"] == "run_holder"
    finally:
        release_lease(lease)

    # resolve_gpu_lease_key must canonicalize None and 0 to the exact same key
    assert resolve_gpu_lease_key(None) == resolve_gpu_lease_key(0)
    assert resolve_gpu_lease_key(0) != resolve_gpu_lease_key(1)


def test_detect_default_backend_avoids_cold_torch_import_on_macos_and_uses_torch_first_on_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import difflens.remote.leases as leases_mod

    # On macOS, arm64/x86_64 resolve without cold-importing torch
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(leases_mod.sys, "platform", "darwin")
    monkeypatch.setattr(leases_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(leases_mod.importlib.util, "find_spec", lambda name: object() if name == "torch" else None)
    assert leases_mod._detect_default_backend() == "mps"
    assert "torch" not in sys.modules

    monkeypatch.setattr(leases_mod.platform, "machine", lambda: "x86_64")
    assert leases_mod._detect_default_backend() == "cpu"
    assert "torch" not in sys.modules

    # On Linux, torch takes precedence over nvidia-smi even when torch is not yet loaded, so a cold
    # worker and a loaded server always compute the same lease key (e.g. CPU-only torch build)
    import builtins

    fake_cpu_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=None),
    )
    orig_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            return fake_cpu_torch
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(leases_mod.sys, "platform", "linux")
    monkeypatch.setattr(leases_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert leases_mod._detect_default_backend() == "cpu"
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    assert leases_mod._detect_default_backend() == "cpu"


def test_pid_is_alive_returns_false_for_zombie() -> None:
    # Spawn a short-lived child and intentionally do NOT wait() yet so it enters zombie (Z) state
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        # Give the child process a brief moment to terminate and become a zombie
        deadline = time.monotonic() + 3.0
        is_alive = True
        while time.monotonic() < deadline:
            is_alive = _pid_is_alive(proc.pid)
            if not is_alive:
                break
            time.sleep(0.05)
        assert is_alive is False
    finally:
        proc.wait()


def _write_lease(lease_dir: Path, **fields: Any) -> Path:
    lease_dir.mkdir(parents=True, exist_ok=True)
    lock = lease_dir / "gpu_cuda_0.lock"
    holder = {"run_id": "run_old", "gpu_key": "gpu:cuda:0", "owner": "cli", "pid": os.getpid(), **fields}
    lock.write_text(json.dumps(holder), encoding="utf-8")
    return lock


def test_stale_lease_is_given_to_exactly_one_process(tmp_path: Path) -> None:
    """P1-4: two processes could both reclaim one stale lease, because each deleted the other's new lock."""
    worker = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from difflens.remote.leases import LeaseConflictError, acquire_lease\n"
        "root, name = Path(sys.argv[1]), sys.argv[2]\n"
        "print('ready', flush=True)\n"
        "for line in sys.stdin:\n"
        "    trial = line.strip()\n"
        "    try:\n"
        "        acquire_lease('gpu:cuda:0', run_id=name, lease_dir=root / trial)\n"
        "        print('won', flush=True)\n"
        "    except LeaseConflictError:\n"
        "        print('lost', flush=True)\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker, str(tmp_path), f"run_{i}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        )
        for i in range(4)
    ]
    try:
        for p in procs:
            assert p.stdout is not None and p.stdout.readline() == "ready\n"
        for trial in range(40):
            _write_lease(tmp_path / f"t{trial}", pid=99999999, expires_at=0)
            for p in procs:
                assert p.stdin is not None
                p.stdin.write(f"t{trial}\n")
                p.stdin.flush()
            outcomes = [p.stdout.readline().strip() for p in procs]  # type: ignore[union-attr]
            assert sorted(outcomes) == ["lost", "lost", "lost", "won"], f"trial {trial}: {outcomes}"
    finally:
        for p in procs:
            p.communicate(timeout=10)


def test_reused_pid_does_not_block_the_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-5: an unrelated live process with the PID of an old holder is not the holder."""
    lease_dir = tmp_path / "leases"
    monkeypatch.setattr("difflens.remote.leases._pid_is_alive", lambda pid: True)
    monkeypatch.setattr("difflens.remote.leases._process_start_token", lambda pid: "started today")

    _write_lease(lease_dir, process_start="started before the restart", expires_at=time.time() + 3600)
    lease = acquire_lease("gpu:cuda:0", run_id="run_new", lease_dir=lease_dir)
    assert json.loads(lease.path.read_text(encoding="utf-8"))["process_start"] == "started today"

    # The same process keeps its lease, no matter how long ago the lease expired
    _write_lease(lease_dir, process_start="started today", expires_at=0)
    with pytest.raises(LeaseConflictError):
        acquire_lease("gpu:cuda:0", run_id="run_thief", lease_dir=lease_dir)


def test_lease_without_a_known_start_time_has_a_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lease_dir = tmp_path / "leases"
    monkeypatch.setattr("difflens.remote.leases._pid_is_alive", lambda pid: True)
    monkeypatch.setattr("difflens.remote.leases._process_start_token", lambda pid: None)
    _write_lease(lease_dir, expires_at=time.time() - 60)
    with pytest.raises(LeaseConflictError):
        acquire_lease("gpu:cuda:0", run_id="run_new", lease_dir=lease_dir)
    _write_lease(lease_dir, expires_at=time.time() - 2 * 24 * 3600)
    assert acquire_lease("gpu:cuda:0", run_id="run_new", lease_dir=lease_dir).run_id == "run_new"


def test_process_start_token_is_stable_for_one_process(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _process_start_token(os.getpid())
    if first is None:
        pytest.skip("This environment does not allow reading process start times")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    assert _process_start_token(os.getpid()) == first
