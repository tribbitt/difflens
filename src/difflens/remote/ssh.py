"""SSH remote transport: zero-VRAM probes, browse, doctor, and streaming worker runner."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from difflens.remote.hosts_config import (  # noqa: F401
    _dump_hosts_toml,
    _is_wildcard_host,
    _load_all_hosts_toml,
    _parse_ssh_config_file,
    _split_ssh_directive,
    _toml_escape_str,
    _toml_format_key,
    _toml_format_value,
    get_host_config,
    get_hosts_config_path,
    list_ssh_hosts,
    save_host_config,
)
from difflens.remote.scripts import (
    _REMOTE_BROWSE_SCRIPT,
    _REMOTE_CHECKPOINT_PROBE_SCRIPT,
    _REMOTE_DOCTOR_SCRIPT,
)
from difflens.schemas import (
    CheckpointInspectInfo,
    GpuInfo,
    ModelRef,
    RunBundle,
    StructuredError,
    compute_usable_vram_gb,
    utcnow_iso,
)
from difflens.specs import validate_ssh_host

SSH_BASE_ARGS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]

# ---------------------------------------------------------------------------
# SSH execution & GPU probing
# ---------------------------------------------------------------------------


def run_ssh_command(
    host: str,
    remote_cmd: str,
    *,
    stdin_data: str | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run a non-interactive SSH command on `host` (BatchMode=yes, ConnectTimeout=10)."""
    safe_host = validate_ssh_host(host)
    cmd = ["ssh", *SSH_BASE_ARGS, "--", safe_host, remote_cmd]
    return subprocess.run(
        cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        # A login banner can hold any bytes: never fail on text that is not valid UTF-8
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def parse_nvidia_smi_output(stdout: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used --format=csv,noheader,nounits`."""
    gpus: list[GpuInfo] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            total_gb = round(float(parts[2]) / 1024.0, 2)
            free_gb = round(float(parts[3]) / 1024.0, 2)
            used_gb = round(float(parts[4]) / 1024.0, 2)
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="cuda",
            )
        )
    return gpus


def probe_remote_gpus(host: str, *, timeout: int = 15) -> list[GpuInfo]:
    """Query GPUs on an SSH host via nvidia-smi."""
    cmd = "nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used --format=csv,noheader,nounits"
    proc = run_ssh_command(host, cmd, timeout=timeout)
    if proc.returncode != 0:
        return []
    return parse_nvidia_smi_output(proc.stdout)


# ---------------------------------------------------------------------------
# Zero-VRAM, zero-dependency remote checkpoint probe
# ---------------------------------------------------------------------------


def probe_remote_checkpoint(
    host: str,
    remote_path: str | ModelRef,
    *,
    dtype: str = "bf16",
    timeout: int = 30,
) -> CheckpointInspectInfo:
    """Inspect a checkpoint on an SSH host with zero VRAM and zero remote difflens dependency."""
    ref_in = remote_path if isinstance(remote_path, ModelRef) else None
    path_str = ref_in.path if ref_in is not None else str(remote_path)
    base_arg = (ref_in.base_model or "") if ref_in is not None else ""
    remote_cmd = (
        f"python3 - {shlex.quote(path_str)} {shlex.quote(base_arg)}" if base_arg else f"python3 - {shlex.quote(path_str)}"
    )
    proc = run_ssh_command(
        host,
        remote_cmd,
        stdin_data=_REMOTE_CHECKPOINT_PROBE_SCRIPT,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Remote checkpoint probe failed on '{host}:{path_str}': {err}")

    stdout = proc.stdout.strip()
    # Grab last valid JSON line in case SSH printed a banner before stdout
    data: dict[str, Any] | None = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                data = parsed
                break
        except json.JSONDecodeError:
            continue

    if data is None:
        raise RuntimeError(f"Remote checkpoint probe returned non-JSON output on '{host}': {stdout[:300]}")

    is_lora = data.get("format") == "lora_adapter"
    base_model = data.get("base_model_name_or_path") or (ref_in.base_model if ref_in else None)
    ref = ModelRef(
        raw=ref_in.raw if ref_in is not None else f"{host}:{path_str}",
        kind="ssh",
        host=host,
        path=path_str,
        base_model=base_model,
        is_lora=is_lora,
        revision=ref_in.revision if ref_in else None,
    )

    # Adjust estimated VRAM for requested dtype when params are known
    est_params_b = data.get("estimated_params_b")
    est_vram_gb = data.get("estimated_vram_gb")
    if isinstance(est_params_b, (int, float)) and est_params_b > 0:
        bpp_map = {
            "bf16": 2.2,
            "bfloat16": 2.2,
            "fp16": 2.2,
            "float16": 2.2,
            "fp32": 4.4,
            "float32": 4.4,
            "int8": 1.2,
            "8bit": 1.2,
            "int4": 0.7,
            "4bit": 0.7,
            "nf4": 0.7,
        }
        bpp = bpp_map.get(dtype.lower())
        if bpp is not None:
            est_vram_gb = round((est_params_b * 1e9 * bpp) / (1024**3) + (0.25 if est_params_b >= 0.05 else 0.05), 2)

    return CheckpointInspectInfo(
        ref=ref,
        exists=bool(data.get("exists", False)),
        format=data.get("format", "unknown"),
        architecture=data.get("architecture"),
        model_type=data.get("model_type"),
        num_hidden_layers=data.get("num_hidden_layers"),
        hidden_size=data.get("hidden_size"),
        vocab_size=data.get("vocab_size"),
        estimated_params_b=est_params_b,
        estimated_vram_gb=est_vram_gb,
        has_chat_template=data.get("has_chat_template"),
        chat_template_hash=data.get("chat_template_hash"),
        bos_token_id=data.get("bos_token_id"),
        eos_token_id=data.get("eos_token_id"),
        pad_token_id=data.get("pad_token_id"),
        added_tokens=list(data.get("added_tokens") or []),
        tokenizer_inspected=data.get("tokenizer_inspected"),
        base_model_name_or_path=base_model,
        lora_r=data.get("lora_r"),
        lora_alpha=data.get("lora_alpha"),
        lora_target_modules=list(data.get("lora_target_modules") or []),
        lora_modules_to_save=list(data.get("lora_modules_to_save") or []),
        lora_bias=data.get("lora_bias"),
        adapter_base_revision=data.get("adapter_base_revision"),
        lora_b_max_abs=data.get("lora_b_max_abs"),
        lora_b_l2_norm=data.get("lora_b_l2_norm"),
        fingerprint=data.get("fingerprint"),
    )


# ---------------------------------------------------------------------------
# Local & remote directory browser (with checkpoint detection)
# ---------------------------------------------------------------------------

MAX_BROWSE_CONFIG_BYTES = 16 * 1024 * 1024  # matches model_catalog.MAX_JSON_BYTES


def _is_ml_config(cfg_data: Any) -> bool:
    return isinstance(cfg_data, dict) and (
        "model_type" in cfg_data or "architectures" in cfg_data or "num_hidden_layers" in cfg_data or "hidden_size" in cfg_data
    )


def browse_remote_dir(
    host: str | None,
    path: str = "~",
    *,
    inspect_config: bool = True,
    max_config_bytes: int = MAX_BROWSE_CONFIG_BYTES,
) -> list[dict[str, Any]]:
    """List directories on local (`host is None or host == 'local'`) or remote SSH host with checkpoint detection."""
    if host is None or host in {"", "local", "localhost"}:
        root = Path(os.path.expanduser(path)).resolve()
        if not root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return []
        for child in children:
            try:
                if not child.is_dir():
                    continue
                cfg_path = child / "config.json"
                has_cfg = cfg_path.is_file()
                has_adapter = (child / "adapter_config.json").is_file()
                if not inspect_config:
                    is_ml_cfg = has_cfg
                else:
                    is_ml_cfg = False
                    if has_cfg:
                        try:
                            if cfg_path.stat().st_size <= max_config_bytes:
                                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                                if _is_ml_config(cfg_data):
                                    is_ml_cfg = True
                        except Exception:
                            is_ml_cfg = False
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "is_dir": True,
                        "is_checkpoint": is_ml_cfg or has_adapter,
                        "is_lora": has_adapter,
                        "has_config": is_ml_cfg,
                        "has_adapter_config": has_adapter,
                    }
                )
            except OSError:
                continue
        return entries

    remote_cmd = f"python3 - {shlex.quote(path)}"
    proc = run_ssh_command(host, remote_cmd, stdin_data=_REMOTE_BROWSE_SCRIPT, timeout=20)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Failed to browse '{host}:{path}': {err}")
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            continue
    return []


# ---------------------------------------------------------------------------
# Local & remote host doctor
# ---------------------------------------------------------------------------


def _check_local_packages() -> dict[str, str | None]:
    pkgs: dict[str, str | None] = {}
    for name in ("torch", "transformers", "peft", "difflens"):
        if importlib.util.find_spec(name) is None:
            pkgs[name] = None
        else:
            try:
                pkgs[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pkgs[name] = "installed"
    return pkgs


def _probe_local_gpus() -> list[GpuInfo]:
    """Detect local GPUs with the same probe as preflight, so `doctor` and `check` report the same VRAM."""
    try:
        from difflens.preflight import detect_local_gpus

        return detect_local_gpus()
    except Exception:
        return []


def doctor_host(
    host: str | None = None,
    *,
    hosts_config_path: Path | str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Diagnose local or remote SSH host readiness (Python, packages, disk, GPUs)."""
    if host is None or host in {"", "local"}:
        pkgs = _check_local_packages()
        free_disk_gb: float | None = None
        try:
            du = shutil.disk_usage(str(Path.home()))
            free_disk_gb = round(du.free / (1024**3), 2)
        except OSError:
            pass
        gpus = _probe_local_gpus()
        torch_avail = bool(pkgs.get("torch"))
        transformers_avail = bool(pkgs.get("transformers"))
        difflens_avail = bool(pkgs.get("difflens"))
        missing = [name for name in ("torch", "transformers", "difflens") if not pkgs.get(name)]
        ok = bool(sys.executable and torch_avail and transformers_avail and difflens_avail)
        return {
            "ok": ok,
            "host": "local",
            "reachable": True,
            "error": None if ok else f"Missing required packages: {', '.join(missing)}",
            "missing": missing,
            "python_path": sys.executable,
            "python_version": sys.version.split()[0],
            "packages": pkgs,
            "difflens_available": difflens_avail,
            "free_disk_gb": free_disk_gb,
            "gpus": [g.model_dump() for g in gpus],
        }

    safe_host = validate_ssh_host(host)
    saved = get_host_config(safe_host, config_path=hosts_config_path)
    hint = str(saved.get("python_path") or "")
    remote_cmd = f"python3 - {shlex.quote(hint)}"
    try:
        proc = run_ssh_command(safe_host, remote_cmd, stdin_data=_REMOTE_DOCTOR_SCRIPT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": f"SSH connection to '{safe_host}' timed out after {timeout}s",
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"ssh exited with code {proc.returncode}").strip()
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": err,
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    data: dict[str, Any] | None = None
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict) and "python_path" in parsed:
                data = parsed
                break
        except json.JSONDecodeError:
            continue

    if data is None:
        return {
            "ok": False,
            "host": safe_host,
            "reachable": False,
            "error": f"Unexpected doctor output from '{safe_host}': {proc.stdout[:200]}",
            "missing": ["torch", "transformers", "difflens"],
            "python_path": None,
            "python_version": None,
            "packages": {},
            "difflens_available": False,
            "free_disk_gb": None,
            "gpus": [],
        }

    pkgs = dict(data.get("packages") or {})
    py_path = data.get("python_path")
    torch_avail = bool(pkgs.get("torch"))
    transformers_avail = bool(pkgs.get("transformers"))
    difflens_avail = bool(pkgs.get("difflens"))
    missing = [name for name in ("torch", "transformers", "difflens") if not pkgs.get(name)]
    ok = bool(py_path and torch_avail and transformers_avail and difflens_avail)
    gpus = parse_nvidia_smi_output(str(data.get("nvidia_smi_csv") or ""))

    if py_path:
        save_host_config(
            safe_host,
            {
                "python_path": str(py_path),
                "difflens_available": difflens_avail,
                "last_checked": utcnow_iso(),
            },
            config_path=hosts_config_path,
        )

    err_msg: str | None = None
    if not py_path:
        err_msg = "No Python interpreter found on remote host"
    elif missing:
        err_msg = f"Missing required packages on '{safe_host}': {', '.join(missing)}"

    return {
        "ok": ok,
        "host": safe_host,
        "reachable": True,
        "error": err_msg,
        "missing": missing,
        "python_path": py_path,
        "python_version": data.get("python_version"),
        "packages": pkgs,
        "difflens_available": difflens_avail,
        "free_disk_gb": data.get("free_disk_gb"),
        "gpus": [g.model_dump() for g in gpus],
    }


# ---------------------------------------------------------------------------
# Streaming remote diff worker execution over SSH
# ---------------------------------------------------------------------------


class RemoteWorkerError(RuntimeError):
    """Raised when the remote DiffLens worker fails or returns an error event."""

    def __init__(self, message: str, structured: StructuredError | None = None) -> None:
        super().__init__(message)
        self.structured = structured


def _stop_process(proc: subprocess.Popen[str], *, grace_sec: float = 5.0) -> int:
    """Terminate `proc`, kill it if it does not stop in time, and reap it."""
    proc.terminate()
    try:
        return proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def run_remote_diff_job(
    host: str,
    payload: dict[str, Any],
    on_event: Callable[[dict[str, Any]], None] | None = None,
    *,
    python_path: str | None = None,
    hosts_config_path: Path | str | None = None,
) -> RunBundle:
    """Run `python -m difflens.remote.worker` over SSH, streaming JSONL events in real time."""
    safe_host = validate_ssh_host(host)
    py = python_path
    if not py:
        saved = get_host_config(safe_host, config_path=hosts_config_path)
        py = saved.get("python_path")
    if not py:
        doc = doctor_host(safe_host, hosts_config_path=hosts_config_path)
        if not doc.get("reachable"):
            raise RemoteWorkerError(
                f"Cannot reach SSH host '{safe_host}': {doc.get('error') or 'unreachable'}",
                structured=StructuredError(
                    error_code="SSH_UNREACHABLE",
                    message=f"Cannot reach SSH host '{safe_host}'",
                    details={"host": safe_host, "error": doc.get("error")},
                ),
            )
        py = doc.get("python_path") or "python3"

    remote_cmd = f"{shlex.quote(str(py))} -m difflens.remote.worker"
    cmd = ["ssh", *SSH_BASE_ARGS, "--", safe_host, remote_cmd]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    assert proc.stdin is not None
    assert proc.stdout is not None
    assert proc.stderr is not None

    # Drain stderr concurrently in a daemon thread with a bounded 64KB ring buffer
    # so large progress-bar output on stderr never deadlocks the stdout/stderr pipes.
    max_stderr_chars = 65536
    stderr_chunks: list[str] = []
    stderr_len = 0

    def _drain_stderr() -> None:
        nonlocal stderr_len
        try:
            while True:
                chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                if not chunk:
                    break
                stderr_chunks.append(chunk)
                stderr_len += len(chunk)
                while stderr_len > max_stderr_chars * 2 and len(stderr_chunks) > 1:
                    dropped = stderr_chunks.pop(0)
                    stderr_len -= len(dropped)
        except (OSError, ValueError):
            pass  # The pipe was closed during a read

    stderr_thread = threading.Thread(target=_drain_stderr, name="difflens-ssh-stderr", daemon=True)
    stderr_thread.start()

    final_bundle: RunBundle | None = None
    worker_error: RemoteWorkerError | None = None
    stream_finished = False

    try:
        # Keep stdin open while worker executes so remote worker's stdin-EOF watchdog
        # detects unexpected SSH disconnects and exits cleanly instead of leaking VRAM.
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except BrokenPipeError:
            pass  # `ssh` already exited: its stderr and exit code below give the reason

        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(evt, dict):
                continue

            if on_event is not None:
                on_event(evt)

            etype = evt.get("event")
            if etype == "complete" and "bundle" in evt:
                final_bundle = RunBundle.model_validate(evt["bundle"])
            elif etype == "error":
                err_obj = evt.get("error")
                structured: StructuredError | None = None
                if isinstance(err_obj, dict):
                    try:
                        structured = StructuredError.model_validate(err_obj)
                    except Exception:
                        structured = None
                msg = str(evt.get("message") or (structured.message if structured else None) or "Remote worker returned an error")
                worker_error = RemoteWorkerError(msg, structured=structured)
        stream_finished = True
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if stream_finished:
            returncode = proc.wait()
        else:
            returncode = _stop_process(proc)
        stderr_thread.join(timeout=5.0)
        proc.stdout.close()
        # Closing a pipe that another thread still reads from would block
        if not stderr_thread.is_alive():
            proc.stderr.close()

    stderr_text = "".join(stderr_chunks)[-max_stderr_chars:].strip()

    if worker_error is not None:
        raise worker_error
    if final_bundle is not None:
        return final_bundle

    raise RemoteWorkerError(
        f"Remote worker on '{safe_host}' exited with code {returncode} without completing: {stderr_text}",
        structured=StructuredError(
            error_code="REMOTE_WORKER_FAILED",
            message=f"Remote worker on '{safe_host}' exited with code {returncode}",
            details={"host": safe_host, "returncode": returncode, "stderr": stderr_text[:1000]},
        ),
    )
