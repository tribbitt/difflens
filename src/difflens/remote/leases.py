"""Lightweight file-based GPU worker leases using atomic O_CREAT|O_EXCL lockfiles."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from difflens.storage import get_difflens_home

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")

# A lease whose PID is alive but whose process start time cannot be compared stays valid for this
# long after it expires. After that, the PID was most likely reused by an unrelated process.
_UNVERIFIED_PID_GRACE_SEC = 24 * 3600


class LeaseConflictError(RuntimeError):
    """Raised when an active lease already holds the requested GPU."""

    def __init__(self, gpu_key: str, holder: dict[str, Any]) -> None:
        self.gpu_key = gpu_key
        self.holder = holder
        holder_run = holder.get("run_id", "unknown")
        holder_owner = holder.get("owner", "unknown")
        holder_pid = holder.get("pid", "unknown")
        super().__init__(
            f"GPU lease '{gpu_key}' is currently held by run '{holder_run}' (owner={holder_owner}, pid={holder_pid})."
        )


@dataclass
class Lease:
    gpu_key: str
    run_id: str
    owner: str
    pid: int
    acquired_at: float
    expires_at: float
    path: Path
    hostname: str = ""
    process_start: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "gpu_key": self.gpu_key,
            "owner": self.owner,
            "pid": self.pid,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "hostname": self.hostname,
            "process_start": self.process_start,
        }


def _resolve_lease_dir(lease_dir: Path | None = None) -> Path:
    if lease_dir is not None:
        return Path(lease_dir).expanduser().resolve()
    return get_difflens_home() / "leases"


def _sanitize_gpu_key(gpu_key: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", gpu_key.strip())
    return cleaned or "default"


def _detect_default_backend() -> str:
    """Detect the local compute backend ('cuda', 'mps', or 'cpu') for canonical lease keys."""
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"
        except Exception:
            pass

    # On macOS, avoid cold-importing PyTorch during preflight/lease acquisition
    # (matches preflight._detect_mps_via_torch).
    if sys.platform == "darwin":
        if platform.machine().lower() == "arm64" and importlib.util.find_spec("torch") is not None:
            return "mps"
        return "cpu"

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "cpu"


def resolve_gpu_lease_key(gpu_index: int | None) -> str:
    """Resolve a canonical GPU lease key so `None` and `0` map to the same device key.

    Examples:
    - CUDA available: `None` -> `gpu:cuda:0`, `0` -> `gpu:cuda:0`, `1` -> `gpu:cuda:1`
    - MPS available:  `None` -> `gpu:mps`,    `0` -> `gpu:mps`
    - CPU only:       `None` -> `gpu:cpu`,    `0` -> `gpu:cpu`
    """
    backend = _detect_default_backend()
    if backend == "cuda":
        idx = 0 if gpu_index is None else int(gpu_index)
        return f"gpu:cuda:{idx}"
    if gpu_index is None or int(gpu_index) == 0:
        return f"gpu:{backend}"
    return f"gpu:{backend}:{int(gpu_index)}"


def _is_zombie_pid(pid: int) -> bool:
    """Return True if `pid` is a zombie (Z) or dead (X) process on Linux or macOS/BSD."""
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            content = proc_stat.read_text(encoding="utf-8", errors="replace")
            rparen = content.rfind(")")
            if rparen != -1:
                after = content[rparen + 1 :].lstrip()
                if after and after[0] in {"Z", "X"}:
                    return True
            return False
        except OSError:
            pass

    if shutil.which("ps"):
        try:
            res = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            stat_out = res.stdout.strip()
            if res.returncode == 0:
                if not stat_out or stat_out.startswith(("Z", "X")):
                    return True
                return False
            if not stat_out and not res.stderr.strip():
                # Process no longer exists in process table
                return True
        except (OSError, subprocess.SubprocessError):
            pass

    return False


def _pid_is_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists, owned by another user
        return not _is_zombie_pid(pid)
    except OSError:
        return False
    return not _is_zombie_pid(pid)


def _process_start_token(pid: int) -> str | None:
    """Identify when `pid` started, so a reused PID can be told apart from the original process.

    Returns None when the platform or a sandbox does not allow the lookup.
    """
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            content = proc_stat.read_text(encoding="utf-8", errors="replace")
            # The command name can contain spaces, so count fields after its closing parenthesis.
            # `starttime` is field 22, in clock ticks since boot.
            start_ticks = content[content.rindex(")") + 1 :].split()[19]
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
            return f"{boot_id}:{start_ticks}"
        except (OSError, ValueError, IndexError):
            return None

    try:
        res = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            # Fixed locale and time zone: two processes must get the same text for one PID
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
    except Exception:
        return None  # The lookup is only an extra check, so it must never stop a job from taking the lease
    return " ".join(res.stdout.split()) or None if res.returncode == 0 else None


def _parse_timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return None
    return None


def _is_lease_stale(holder: dict[str, Any], now: float | None = None) -> bool:
    now_ts = time.time() if now is None else now
    holder_host = holder.get("hostname")
    local_host = socket.gethostname()
    is_local = (not holder_host) or (holder_host == local_host)

    expires_ts = _parse_timestamp(holder.get("expires_at"))

    # While a local lease holder's process is still alive, NEVER expire or steal the lease
    # just because ttl_sec elapsed. Only clean up when the process is gone (or non-local & expired).
    if is_local:
        pid = holder.get("pid")
        if isinstance(pid, int):
            if not _pid_is_alive(pid):
                return True
            recorded_start = holder.get("process_start")
            current_start = _process_start_token(pid) if recorded_start else None
            if recorded_start and current_start:
                return recorded_start != current_start
            return expires_ts is not None and now_ts >= expires_ts + _UNVERIFIED_PID_GRACE_SEC

    if expires_ts is not None and now_ts >= expires_ts:
        return True

    return False


@contextmanager
def _lease_guard(lock_path: Path) -> Iterator[None]:
    """Serialize every change to `lock_path` across processes.

    `O_CREAT | O_EXCL` makes the creation atomic, but not the "read a stale lease, delete it, create
    a new one" sequence: without this guard, a slow process can delete the lease that a faster
    process just created. The guard file is never deleted, because its inode is the lock.
    """
    if fcntl is None:  # pragma: no cover - Windows fallback
        yield
        return
    with lock_path.with_suffix(".guard").open("a+", encoding="utf-8") as guard_f:
        fcntl.flock(guard_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(guard_f.fileno(), fcntl.LOCK_UN)


def _read_lock_file(lock_path: Path) -> dict[str, Any] | None:
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def acquire_lease(
    gpu_key: str,
    run_id: str,
    owner: str = "cli",
    ttl_sec: int = 3600,
    lease_dir: Path | None = None,
) -> Lease:
    """Acquire an exclusive file-based lease for `gpu_key`.

    Uses `os.open(..., O_CREAT | O_EXCL)` for atomic acquisition under `_lease_guard`, automatically
    reclaiming expired, dead-PID, or reused-PID leases. Raises `LeaseConflictError` if an
    active lease is held by another run.
    """
    target_dir = _resolve_lease_dir(lease_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / f"{_sanitize_gpu_key(gpu_key)}.lock"
    process_start = _process_start_token(os.getpid())
    with _lease_guard(lock_path):
        return _acquire_lease_guarded(gpu_key, run_id, owner, ttl_sec, lock_path, process_start)


def _acquire_lease_guarded(
    gpu_key: str,
    run_id: str,
    owner: str,
    ttl_sec: int,
    lock_path: Path,
    process_start: str | None,
) -> Lease:
    pid = os.getpid()
    hostname = socket.gethostname()

    for _attempt in range(5):
        now = time.time()
        expires_at = now + max(0, int(ttl_sec))
        lease = Lease(
            gpu_key=gpu_key,
            run_id=run_id,
            owner=owner,
            pid=pid,
            acquired_at=now,
            expires_at=expires_at,
            path=lock_path,
            hostname=hostname,
            process_start=process_start,
        )
        payload = json.dumps(lease.to_dict(), indent=2)

        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = _read_lock_file(lock_path)
            if holder is None:
                # Under the guard no other process can be mid-write, so the lockfile is corrupt or empty
                if fcntl is None:  # pragma: no cover - Windows fallback
                    try:
                        age = time.time() - lock_path.stat().st_mtime
                    except FileNotFoundError:
                        continue
                    if age < 0.25:
                        time.sleep(0.1)
                        continue
                # Corrupt/abandoned lockfile
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue

            if _is_lease_stale(holder, now=now):
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue

            raise LeaseConflictError(gpu_key, holder) from None

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return lease

    # Final read to raise informative conflict error if contention persisted
    holder = _read_lock_file(lock_path) or {"gpu_key": gpu_key}
    raise LeaseConflictError(gpu_key, holder)


def release_lease(lease: Lease) -> None:
    """Release a held lease if the lockfile still belongs to this run."""
    if not lease.path.exists():
        return
    with _lease_guard(lease.path):
        holder = _read_lock_file(lease.path)
        if holder is not None and (holder.get("run_id"), holder.get("pid")) != (lease.run_id, lease.pid):
            # Lockfile was already reclaimed by another run; do not delete it
            return
        try:
            lease.path.unlink(missing_ok=True)
        except OSError:
            pass


def list_active_leases(lease_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return all currently active leases, cleaning up expired or dead-PID lockfiles."""
    target_dir = _resolve_lease_dir(lease_dir)
    if not target_dir.is_dir():
        return []

    now = time.time()
    active: list[dict[str, Any]] = []
    for lock_path in sorted(target_dir.glob("*.lock")):
        with _lease_guard(lock_path):
            holder = _read_lock_file(lock_path)
            if holder is None:
                continue
            if _is_lease_stale(holder, now=now):
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
        entry = dict(holder)
        entry["lock_path"] = str(lock_path)
        active.append(entry)
    return active
