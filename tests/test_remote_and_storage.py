"""Tests for SSH remote transport, GPU leases, offline-first RunStore, and async job runner."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import threading
import time
from datetime import UTC
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from difflens import jobs as jobs_mod
from difflens import storage as store_mod
from difflens.jobs import (
    _coerce_prompts_source_and_config,
    _compute_job_fingerprint,
    cancel_job,
    execute_job,
    get_job_status,
    start_async_diff_job,
)
from difflens.remote.leases import (
    LeaseConflictError,
    _pid_is_alive,
    _process_start_token,
    acquire_lease,
    list_active_leases,
    release_lease,
    resolve_gpu_lease_key,
)
from difflens.remote.ssh import (
    RemoteWorkerError,
    browse_remote_dir,
    doctor_host,
    get_host_config,
    list_ssh_hosts,
    probe_remote_checkpoint,
    probe_remote_gpus,
    run_remote_diff_job,
    run_ssh_command,
    save_host_config,
)
from difflens.remote.worker import _coerce_local_model_ref, run_worker_payload
from difflens.schemas import (
    Annotation,
    CheckpointInspectInfo,
    CheckSpec,
    ExecutionPlan,
    GpuInfo,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RunBundle,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
)
from difflens.specs import fingerprint_local_checkpoint
from difflens.storage import RunStore, get_difflens_home, get_store


def _make_sample_bundle(
    run_id: str = "run_test0001",
    fingerprint: str = "fp_abc12345",
    status: str = "completed",
    created_at: str = "2026-01-01T00:00:00+00:00",
    verdict: str = "0 check regressions across 1 evaluated prompts.",
) -> RunBundle:
    return RunBundle(
        run_id=run_id,
        fingerprint=fingerprint,
        status=status,  # type: ignore[arg-type]
        created_at=created_at,
        updated_at=created_at,
        model_a=ModelRef(raw="/tmp/model_a", kind="local", path="/tmp/model_a"),
        model_b=ModelRef(raw="/tmp/model_b", kind="local", path="/tmp/model_b"),
        verdict=verdict,
        prompts=[
            PromptDiffResult(
                prompt_id="p1",
                tag="guard",
                prompt_text="Say hello in JSON.",
                text_a='{"msg": "hi"}',
                text_b='{"msg": "hello"}',
                check_delta="pass->pass",
            )
        ],
    )


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a valid safetensors file with raw tensor bytes."""
    header: dict[str, Any] = {}
    body = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        start = len(body)
        body.extend(raw_bytes)
        end = len(body)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(len(hdr_bytes).to_bytes(8, "little"))
        f.write(hdr_bytes)
        f.write(bytes(body))


# ---------------------------------------------------------------------------
# 1. ~/.ssh/config parsing
# ---------------------------------------------------------------------------


def test_list_ssh_hosts_parsing_and_wildcards(tmp_path: Path) -> None:
    ssh_cfg = tmp_path / "config"
    ssh_cfg.write_text(
        """
# Global defaults should be skipped as a host entry
Host *
    ServerAliveInterval 60
    User defaultuser

Host h100-box
    HostName 10.0.0.42
    User mlops
    Port 2222
    ProxyJump bastion.internal # inline comment

Host a100-1 a100-2 *.skip.me
    HostName=gpu-cluster.local
    User=researcher
    Port=22

Host ?single !negated
    HostName ignored.example.com
""".strip(),
        encoding="utf-8",
    )

    hosts = list_ssh_hosts(config_path=ssh_cfg)
    names = [h["host"] for h in hosts]
    assert names == ["h100-box", "a100-1", "a100-2"]

    h100 = hosts[0]
    assert h100["hostname"] == "10.0.0.42"
    assert h100["user"] == "mlops"
    assert h100["port"] == 2222
    assert h100["proxy_jump"] == "bastion.internal"

    a100_1, a100_2 = hosts[1], hosts[2]
    assert a100_1["hostname"] == "gpu-cluster.local"
    assert a100_1["user"] == "researcher"
    assert a100_1["port"] == 22
    assert a100_1["proxy_jump"] is None
    assert a100_2["hostname"] == "gpu-cluster.local"


def test_list_ssh_hosts_missing_file(tmp_path: Path) -> None:
    assert list_ssh_hosts(config_path=tmp_path / "nonexistent") == []


# ---------------------------------------------------------------------------
# 2. hosts.toml read/write roundtrip
# ---------------------------------------------------------------------------


def test_hosts_toml_roundtrip(tmp_path: Path) -> None:
    hosts_toml = tmp_path / "difflens" / "hosts.toml"
    assert get_host_config("h100.cluster", config_path=hosts_toml) == {}

    save_host_config(
        "h100.cluster",
        {
            "python_path": "/home/ml/.venv/bin/python",
            "difflens_available": True,
            "last_checked": "2026-01-01T12:00:00+00:00",
        },
        config_path=hosts_toml,
    )
    save_host_config(
        "a100-box",
        {
            "python_path": "/usr/bin/python3",
            "difflens_available": False,
        },
        config_path=hosts_toml,
    )

    loaded_h100 = get_host_config("h100.cluster", config_path=hosts_toml)
    assert loaded_h100["python_path"] == "/home/ml/.venv/bin/python"
    assert loaded_h100["difflens_available"] is True
    assert loaded_h100["last_checked"] == "2026-01-01T12:00:00+00:00"

    loaded_a100 = get_host_config("a100-box", config_path=hosts_toml)
    assert loaded_a100["python_path"] == "/usr/bin/python3"
    assert loaded_a100["difflens_available"] is False

    # Partial update preserves untouched keys
    save_host_config("h100.cluster", {"difflens_available": False}, config_path=hosts_toml)
    updated = get_host_config("h100.cluster", config_path=hosts_toml)
    assert updated["python_path"] == "/home/ml/.venv/bin/python"
    assert updated["difflens_available"] is False


# ---------------------------------------------------------------------------
# 3. Local browse_remote_dir checkpoint detection
# ---------------------------------------------------------------------------


def test_browse_local_dir_checkpoint_detection(tmp_path: Path) -> None:
    (tmp_path / "plain_dir").mkdir()
    hf_ckpt = tmp_path / "llama-ckpt"
    hf_ckpt.mkdir()
    (hf_ckpt / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

    lora_ckpt = tmp_path / "my-lora"
    lora_ckpt.mkdir()
    (lora_ckpt / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")

    (tmp_path / "some_file.txt").write_text("ignored", encoding="utf-8")

    entries = browse_remote_dir(None, str(tmp_path))
    by_name = {e["name"]: e for e in entries}

    assert set(by_name.keys()) == {"plain_dir", "llama-ckpt", "my-lora"}
    assert by_name["plain_dir"]["is_checkpoint"] is False
    assert by_name["plain_dir"]["is_lora"] is False

    assert by_name["llama-ckpt"]["is_checkpoint"] is True
    assert by_name["llama-ckpt"]["has_config"] is True
    assert by_name["llama-ckpt"]["is_lora"] is False

    assert by_name["my-lora"]["is_checkpoint"] is True
    assert by_name["my-lora"]["is_lora"] is True
    assert by_name["my-lora"]["has_adapter_config"] is True


# ---------------------------------------------------------------------------
# 4. Local doctor_host checks
# ---------------------------------------------------------------------------


def test_doctor_host_local() -> None:
    info = doctor_host(None)
    assert info["host"] == "local"
    assert info["reachable"] is True
    assert info["ok"] is True
    assert info["python_path"] == sys.executable
    assert info["python_version"] == sys.version.split()[0]
    assert isinstance(info["packages"], dict)
    assert "difflens" in info["packages"]
    assert isinstance(info["free_disk_gb"], float)
    assert info["free_disk_gb"] > 0
    assert isinstance(info["gpus"], list)
    # Must be JSON-serializable for `difflens doctor --json`
    json.dumps(info)


# ---------------------------------------------------------------------------
# 5. GPU leases: acquire, conflict, release, expired & stale-PID cleanup
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 6. RunStore: save/load/list/fingerprint/progress/annotations/export/import
# ---------------------------------------------------------------------------


def test_run_store_full_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "difflens_home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home_dir))
    assert get_difflens_home() == home_dir.resolve()

    store = get_store()
    rid = store.generate_run_id()
    assert rid.startswith("run_") and len(rid) == 12

    b1 = _make_sample_bundle(
        run_id="run_00000001",
        fingerprint="fp_1111",
        created_at="2026-01-01T10:00:00+00:00",
    )
    b2 = _make_sample_bundle(
        run_id="run_00000002",
        fingerprint="fp_2222",
        created_at="2026-01-02T10:00:00+00:00",
    )
    store.save_run(b1)
    store.save_run(b2)

    # list_runs returns newest first
    runs = store.list_runs()
    assert [r.run_id for r in runs] == ["run_00000002", "run_00000001"]

    # find_by_fingerprint returns exact match
    found = store.find_by_fingerprint("fp_1111")
    assert found is not None and found.run_id == "run_00000001"
    assert store.find_by_fingerprint("fp_missing") is None

    # Incremental progress updates & prompt streaming
    new_prompt = PromptDiffResult(
        prompt_id="p2",
        tag="target",
        prompt_text="Add 2+2",
        text_a="5",
        text_b="4",
        check_delta="fail->pass",
    )
    store.update_progress(
        "run_00000001",
        RunProgress(stage="running", message="2/2", completed_prompts=2, total_prompts=2),
        prompt_result=new_prompt,
    )
    reloaded = store.load_run("run_00000001")
    assert reloaded.progress.completed_prompts == 2
    assert [p.prompt_id for p in reloaded.prompts] == ["p1", "p2"]

    # Annotations persistence & sync
    ann = Annotation(prompt_id="p1", label="regression", note="Lost JSON key", author="alice")
    annotated = store.add_annotation("run_00000001", ann)
    assert len(annotated.annotations) == 1
    assert (store.run_dir("run_00000001") / "annotations.json").is_file()
    reloaded2 = store.load_run("run_00000001")
    assert len(reloaded2.annotations) == 1
    assert reloaded2.annotations[0].note == "Lost JSON key"

    # Export & import .difflens bundle into a separate store
    export_file = tmp_path / "exported" / "bundle.difflens"
    out_path = store.export_bundle("run_00000001", export_file)
    assert out_path.is_file()

    other_store = RunStore(home=tmp_path / "other_home")
    imported = other_store.import_bundle(out_path)
    assert imported.run_id == "run_00000001"
    assert len(imported.annotations) == 1
    assert other_store.find_by_fingerprint("fp_1111") is not None

    # Delete run
    assert store.delete_run("run_00000001") is True
    assert store.delete_run("run_00000001") is False
    assert store.find_by_fingerprint("fp_1111") is None
    with pytest.raises(FileNotFoundError):
        store.load_run("run_00000001")


# ---------------------------------------------------------------------------
# 7. Mocked SSH probes (GPUs + inline zero-VRAM checkpoint probe)
# ---------------------------------------------------------------------------


def test_probe_remote_gpus_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_stdout = "0, NVIDIA H100 80GB HBM3, 81559, 75000, 6559\n1, NVIDIA H100 80GB HBM3, 81559, 80000, 1559\n"

    def fake_run_ssh(host: str, remote_cmd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert host == "h100"
        assert "nvidia-smi" in remote_cmd
        return subprocess.CompletedProcess(["ssh", host, remote_cmd], 0, stdout=fake_stdout, stderr="")

    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", fake_run_ssh)
    gpus = probe_remote_gpus("h100")
    assert len(gpus) == 2
    assert gpus[0].index == 0
    assert gpus[0].name == "NVIDIA H100 80GB HBM3"
    assert gpus[0].total_vram_gb == pytest.approx(79.65, abs=0.05)
    assert gpus[1].free_vram_gb > gpus[0].free_vram_gb


def test_probe_remote_checkpoint_executes_inline_probe_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "lora_ckpt"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "meta-llama/Llama-3.1-8B-Instruct",
                "r": 16,
                "lora_alpha": 32,
                "target_modules": ["q_proj", "v_proj"],
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    (ckpt / "added_tokens.json").write_text(json.dumps({"<think>": 128002}), encoding="utf-8")

    # Write F32 lora_B tensor [0.5, -1.5, 0.0, 2.0] -> max_abs=2.0, l2=sqrt(0.25+2.25+4)=sqrt(6.5)
    raw_lora_b = struct.pack("<4f", 0.5, -1.5, 0.0, 2.0)
    _write_minimal_safetensors(
        ckpt / "adapter_model.safetensors",
        {"base_model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [2, 2], raw_lora_b)},
    )

    # Intercept SSH and run the exact inline python probe locally!
    def fake_run_ssh(
        host: str,
        remote_cmd: str,
        *,
        stdin_data: str | None = None,
        timeout: int = 30,
    ) -> subprocess.CompletedProcess[str]:
        assert host == "h100"
        assert stdin_data is not None
        return subprocess.run(
            [sys.executable, "-", str(ckpt)],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", fake_run_ssh)

    info = probe_remote_checkpoint("h100", str(ckpt))
    assert info.exists is True
    assert info.format == "lora_adapter"
    assert info.base_model_name_or_path == "meta-llama/Llama-3.1-8B-Instruct"
    assert info.lora_r == 16
    assert info.lora_alpha == 32
    assert info.lora_target_modules == ["q_proj", "v_proj"]
    assert info.has_chat_template is True
    assert info.chat_template_hash is not None
    assert info.added_tokens == ["<think>"]
    assert info.lora_b_max_abs == pytest.approx(2.0, abs=1e-5)
    assert info.lora_b_l2_norm == pytest.approx(6.5**0.5, abs=1e-5)
    # Fingerprint must match local fingerprint_local_checkpoint identically!
    assert info.fingerprint == fingerprint_local_checkpoint(ckpt)


# ---------------------------------------------------------------------------
# 8. Mocked remote worker JSONL streaming & run_worker_payload
# ---------------------------------------------------------------------------


def test_run_remote_diff_job_streams_jsonl_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _make_sample_bundle(run_id="run_remote99")
    events_jsonl = (
        "\n".join(
            [
                "Welcome to Ubuntu SSH banner (non-JSON ignored)",
                json.dumps(
                    {
                        "event": "progress",
                        "progress": RunProgress(
                            stage="running", message="1/1", completed_prompts=0, total_prompts=1
                        ).model_dump(),
                    }
                ),
                json.dumps(
                    {
                        "event": "prompt_done",
                        "prompt_result": bundle.prompts[0].model_dump(),
                    }
                ),
                json.dumps({"event": "complete", "bundle": bundle.model_dump()}),
            ]
        )
        + "\n"
    )

    written_stdin: list[str] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.cmd = cmd
            self.stdin = io.StringIO()
            orig_close = self.stdin.close

            def _capture_close() -> None:
                written_stdin.append(self.stdin.getvalue())
                orig_close()

            self.stdin.close = _capture_close  # type: ignore[method-assign]
            self.stdout = io.StringIO(events_jsonl)
            self.stderr = io.StringIO("")

        def wait(self) -> int:
            return 0

    hosts_cfg = tmp_path / "hosts.toml"
    save_host_config("h100", {"python_path": "/opt/venv/bin/python"}, config_path=hosts_cfg)
    monkeypatch.setattr("difflens.remote.ssh.subprocess.Popen", FakePopen)

    received_events: list[dict[str, Any]] = []
    result = run_remote_diff_job(
        "h100",
        {"run_id": "run_remote99", "model_a": "h100:/a", "model_b": "h100:/b"},
        on_event=received_events.append,
        hosts_config_path=hosts_cfg,
    )

    assert result.run_id == "run_remote99"
    assert [e["event"] for e in received_events] == ["progress", "prompt_done", "complete"]
    assert json.loads(written_stdin[0])["run_id"] == "run_remote99"


def test_run_remote_diff_job_propagates_error_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    err_jsonl = (
        json.dumps(
            {
                "event": "error",
                "message": "GPU lease conflict",
                "error": {"error_code": "GPU_LEASE_CONFLICT", "message": "GPU lease conflict"},
            }
        )
        + "\n"
    )

    class FakeErrPopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(err_jsonl)
            self.stderr = io.StringIO("")

        def wait(self) -> int:
            return 1

    hosts_cfg = tmp_path / "hosts.toml"
    save_host_config("h100", {"python_path": "/usr/bin/python3"}, config_path=hosts_cfg)
    monkeypatch.setattr("difflens.remote.ssh.subprocess.Popen", FakeErrPopen)

    with pytest.raises(RemoteWorkerError) as exc_info:
        run_remote_diff_job("h100", {"run_id": "run_err"}, hosts_config_path=hosts_cfg)
    assert exc_info.value.structured is not None
    assert exc_info.value.structured.error_code == "GPU_LEASE_CONFLICT"


def test_worker_payload_acquires_and_releases_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lease_dir = tmp_path / "leases"
    expected_bundle = _make_sample_bundle(run_id="run_w1")

    class FakeDiffEngine:
        def __init__(self, ref_a: ModelRef, ref_b: ModelRef, **kwargs: Any) -> None:
            assert ref_a.kind == "local"
            assert ref_b.kind == "local"
            # Lease must be actively held during DiffEngine execution
            active = list_active_leases(lease_dir=lease_dir)
            assert len(active) == 1 and active[0]["run_id"] == "run_w1"

        def run_diff(self, prompts: list[Any], *, on_progress: Any = None, **kwargs: Any) -> RunBundle:
            if on_progress:
                on_progress(
                    RunProgress(stage="running", message="done p1", completed_prompts=1, total_prompts=1),
                    expected_bundle.prompts[0],
                )
            return expected_bundle

        def unload(self) -> None:
            pass

    fake_mod = MagicMock(DiffEngine=FakeDiffEngine)
    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", fake_mod)

    emitted: list[dict[str, Any]] = []
    rc = run_worker_payload(
        {
            "run_id": "run_w1",
            "model_a": {"raw": "h100:/data/a", "kind": "ssh", "host": "h100", "path": "/data/a"},
            "model_b": {"raw": "h100:/data/b", "kind": "ssh", "host": "h100", "path": "/data/b"},
            "prompts": [{"id": "p1", "prompt": "hi"}],
            "gpu_index": 0,
            "lease_dir": str(lease_dir),
        },
        emit=emitted.append,
    )

    assert rc == 0
    assert [e["event"] for e in emitted] == ["progress", "prompt_done", "complete"]
    # Lease must be released in finally
    assert list_active_leases(lease_dir=lease_dir) == []


# ---------------------------------------------------------------------------
# 9. Async job runner: idempotency, crashed-worker detection, cancel
# ---------------------------------------------------------------------------


def test_async_job_idempotency_status_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "store")

    # Pre-seed a completed run with known fingerprint -> start_async_diff_job returns it without spawning
    completed = _make_sample_bundle(run_id="run_cached1", fingerprint="fp_fixed_001", status="completed")
    store.save_run(completed)

    reused = start_async_diff_job(
        {
            "model_a": "/tmp/a",
            "model_b": "/tmp/b",
            "prompts": [{"id": "p1", "prompt": "hi"}],
            "fingerprint": "fp_fixed_001",
        },
        store=store,
    )
    assert reused.run_id == "run_cached1"

    # Crashed worker detection in get_job_status
    crashed = _make_sample_bundle(run_id="run_deadpid", fingerprint="fp_dead", status="running")
    crashed.worker_pid = 99999999
    store.save_run(crashed)

    st = get_job_status("run_deadpid", store=store)
    assert st["status"] == "failed"
    assert st["error"]["error_code"] == "WORKER_EXITED_UNEXPECTEDLY"

    # Cancel active job
    live_bundle = _make_sample_bundle(run_id="run_live", fingerprint="fp_live", status="running")
    live_bundle.worker_pid = None
    store.save_run(live_bundle)
    assert cancel_job("run_live", store=store) is True
    assert store.load_run("run_live").status == "cancelled"
    assert cancel_job("run_live", store=store) is False


# ---------------------------------------------------------------------------
# 10. Audit fix regressions: SSH security, stderr deadlock, probe, jobs, storage, doctor
# ---------------------------------------------------------------------------


def test_ssh_option_injection_rejected_and_double_dash_in_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Invalid SSH host"):
        run_ssh_command("-oProxyCommand=evil", "true")

    with pytest.raises(ValueError, match="Invalid SSH host"):
        run_remote_diff_job("-oProxyCommand=evil", {"run_id": "r1"})

    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("difflens.remote.ssh.subprocess.run", fake_run)
    run_ssh_command("h100-box", "echo hi")
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--" in cmd
    dash_idx = cmd.index("--")
    assert cmd[dash_idx + 1] == "h100-box"
    assert "ServerAliveInterval=15" in cmd
    assert "ServerAliveCountMax=3" in cmd

    # Also verify run_remote_diff_job passes -- before host
    bundle = _make_sample_bundle(run_id="run_dash")
    remote_cmds: list[list[str]] = []

    class CapturePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            remote_cmds.append(argv)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(json.dumps({"event": "complete", "bundle": bundle.model_dump()}) + "\n")
            self.stderr = io.StringIO("")

        def wait(self) -> int:
            return 0

    hosts_cfg = tmp_path / "hosts.toml"
    save_host_config("h100-box", {"python_path": "/usr/bin/python3"}, config_path=hosts_cfg)
    monkeypatch.setattr("difflens.remote.ssh.subprocess.Popen", CapturePopen)
    run_remote_diff_job("h100-box", {"run_id": "run_dash"}, hosts_config_path=hosts_cfg)
    assert "--" in remote_cmds[0]
    r_dash_idx = remote_cmds[0].index("--")
    assert remote_cmds[0][r_dash_idx + 1] == "h100-box"


def test_run_remote_diff_job_large_stderr_does_not_deadlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _make_sample_bundle(run_id="run_big_stderr")
    complete_line = json.dumps({"event": "complete", "bundle": bundle.model_dump(mode="json")})

    # Real subprocess writing >350KB to stderr BEFORE writing stdout complete event.
    # Without concurrent stderr draining this deadlocks on OS pipe buffers (~64KB).
    child_code = (
        "import sys; "
        "_ = sys.stdin.readline(); "
        "sys.stderr.write('X' * 360000); "
        "sys.stderr.flush(); "
        f"sys.stdout.write({complete_line!r} + '\\n'); "
        "sys.stdout.flush()"
    )

    real_popen = subprocess.Popen

    def fake_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        return real_popen([sys.executable, "-c", child_code], **kwargs)

    hosts_cfg = tmp_path / "hosts.toml"
    save_host_config("h100", {"python_path": sys.executable}, config_path=hosts_cfg)
    monkeypatch.setattr("difflens.remote.ssh.subprocess.Popen", fake_popen)

    t0 = time.monotonic()
    result = run_remote_diff_job("h100", {"run_id": "run_big_stderr"}, hosts_config_path=hosts_cfg)
    elapsed = time.monotonic() - t0
    assert result.run_id == "run_big_stderr"
    assert elapsed < 10.0


def test_remote_probe_truncated_safetensors_and_merged_zero_to_fp32(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def make_fake_ssh(target_dir: Path):
        def fake_run_ssh(
            host: str,
            remote_cmd: str,
            *,
            stdin_data: str | None = None,
            timeout: int = 30,
        ) -> subprocess.CompletedProcess[str]:
            assert stdin_data is not None
            return subprocess.run(
                [sys.executable, "-", str(target_dir)],
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )

        return fake_run_ssh

    # Case 1: Truncated safetensors payload -> format="unknown" and architecture starts with "CORRUPT:"
    bad_ckpt = tmp_path / "truncated_ckpt"
    bad_ckpt.mkdir()
    (bad_ckpt / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
    bad_hdr = json.dumps({"w": {"dtype": "F32", "shape": [100], "data_offsets": [0, 400]}}).encode("utf-8")
    with (bad_ckpt / "model.safetensors").open("wb") as f:
        f.write(len(bad_hdr).to_bytes(8, "little"))
        f.write(bad_hdr)
        f.write(b"\x00" * 16)  # truncated: claims 400 bytes, only 16 written

    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", make_fake_ssh(bad_ckpt))
    bad_info = probe_remote_checkpoint("h100", str(bad_ckpt))
    assert bad_info.exists is True
    assert bad_info.format == "unknown"
    assert bad_info.architecture is not None and bad_info.architecture.startswith("CORRUPT:")
    assert "truncated" in bad_info.architecture.lower()

    # Case 2: Merged checkpoint containing zero_to_fp32.py alongside valid model.safetensors
    # MUST be detected as hf_safetensors, NOT deepspeed_unmerged!
    merged_ckpt = tmp_path / "merged_ckpt"
    merged_ckpt.mkdir()
    (merged_ckpt / "config.json").write_text('{"architectures": ["Qwen2ForCausalLM"]}', encoding="utf-8")
    (merged_ckpt / "zero_to_fp32.py").write_text("# leftover helper script\n", encoding="utf-8")
    _write_minimal_safetensors(
        merged_ckpt / "model.safetensors",
        {"embed.weight": ("F32", [2, 2], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))},
    )

    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", make_fake_ssh(merged_ckpt))
    merged_info = probe_remote_checkpoint("h100", str(merged_ckpt))
    assert merged_info.exists is True
    assert merged_info.format == "hf_safetensors"
    assert merged_info.architecture == "Qwen2ForCausalLM"
    assert merged_info.fingerprint == fingerprint_local_checkpoint(merged_ckpt)

    # Case 3: Missing shard in model.safetensors.index.json
    missing_shard_ckpt = tmp_path / "missing_shard_ckpt"
    missing_shard_ckpt.mkdir()
    (missing_shard_ckpt / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
    _write_minimal_safetensors(
        missing_shard_ckpt / "model-00001-of-00002.safetensors",
        {"w1": ("F32", [2], struct.pack("<2f", 1.0, 2.0))},
    )
    (missing_shard_ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", make_fake_ssh(missing_shard_ckpt))
    ms_info = probe_remote_checkpoint("h100", str(missing_shard_ckpt))
    assert ms_info.format == "unknown"
    assert ms_info.architecture is not None and "CORRUPT:" in ms_info.architecture
    assert "model-00002-of-00002.safetensors" in ms_info.architecture


def test_jobs_empty_prompts_from_run_force_and_thresholds_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "store")

    # 1. Explicit empty prompts=[] must NOT fall back to the 15-prompt smoke pack
    prompts_empty, src_empty, _ = _coerce_prompts_source_and_config({"prompts": []}, store=store)
    assert prompts_empty == []
    assert src_empty == "inline"

    # Execute a job with empty prompts -> completes cleanly with 0 prompts
    empty_bundle = _make_sample_bundle(run_id="run_empty_job", fingerprint="fp_empty", status="queued")
    empty_bundle.prompts = []
    store.save_run(empty_bundle)
    (store.run_dir("run_empty_job") / "job_params.json").write_text(
        json.dumps(
            {
                "run_id": "run_empty_job",
                "model_a": "/tmp/a",
                "model_b": "/tmp/b",
                "prompts": [],
                "suite_source": "from_run:run_prev (regressions)",
            }
        ),
        encoding="utf-8",
    )
    done_empty = execute_job("run_empty_job", home=store.home)
    assert done_empty.status == "completed"
    assert done_empty.prompts == []
    assert "0 prompts matched selection" in done_empty.verdict

    # 2. from_run preserves original_prompt (checks, messages, metadata)
    orig_item = PromptItem(
        id="p_chat_1",
        messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Return JSON."}],
        tag="guard",
        category="json",
        checks=[CheckSpec(type="json", name="valid_json")],
        metadata={"origin": "eval_v2"},
    )
    prev = RunBundle(
        run_id="run_prev",
        fingerprint="fp_prev",
        status="completed",
        model_a=ModelRef(raw="/tmp/a", kind="local", path="/tmp/a"),
        model_b=ModelRef(raw="/tmp/b", kind="local", path="/tmp/b"),
        prompts=[
            PromptDiffResult(
                prompt_id="p_chat_1",
                tag="guard",
                category="json",
                prompt_text=orig_item.display_prompt(),
                original_prompt=orig_item,
                check_delta="pass->fail",
            ),
            PromptDiffResult(
                prompt_id="p_pass",
                tag="guard",
                prompt_text="Hi",
                check_delta="pass->pass",
            ),
        ],
    )
    store.save_run(prev)

    rebuilt, rebuilt_src, _ = _coerce_prompts_source_and_config(
        {"from_run": "run_prev", "only_regressions": True},
        store=store,
    )
    assert len(rebuilt) == 1
    assert rebuilt[0].id == "p_chat_1"
    assert rebuilt[0].messages == orig_item.messages
    assert len(rebuilt[0].checks) == 1 and rebuilt[0].checks[0].type == "json"
    assert rebuilt[0].metadata == {"origin": "eval_v2"}
    assert "regressions" in rebuilt_src

    # 3. thresholds, trust_remote_code, and base_model change job fingerprint
    ref_a = ModelRef(raw="/tmp/a", kind="local", path="/tmp/a")
    ref_b = ModelRef(raw="/tmp/b", kind="local", path="/tmp/b")
    items = [PromptItem(id="p1", prompt="hi")]
    samp = SamplingConfig()
    fp1 = _compute_job_fingerprint(
        {"fp_a": "aaa", "fp_b": "bbb"},
        ref_a,
        ref_b,
        items,
        samp,
        thresholds=ThresholdConfig(confident_flip_margin=0.15),
    )
    fp2 = _compute_job_fingerprint(
        {"fp_a": "aaa", "fp_b": "bbb"},
        ref_a,
        ref_b,
        items,
        samp,
        thresholds=ThresholdConfig(confident_flip_margin=0.30),
    )
    fp3 = _compute_job_fingerprint(
        {"fp_a": "aaa", "fp_b": "bbb", "trust_remote_code": True},
        ref_a,
        ref_b,
        items,
        samp,
        thresholds=ThresholdConfig(confident_flip_margin=0.15),
    )
    assert fp1 != fp2
    assert fp1 != fp3

    # 4. force=True bypasses completed cached run
    cached = _make_sample_bundle(run_id="run_cached_force", fingerprint="fp_force_test", status="completed")
    store.save_run(cached)

    class DummyProc:
        pid = 123456

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr("difflens.jobs.subprocess.Popen", lambda *a, **kw: DummyProc())
    reused = start_async_diff_job(
        {
            "model_a": "/tmp/a",
            "model_b": "/tmp/b",
            "prompts": [{"id": "p1", "prompt": "hi"}],
            "fingerprint": "fp_force_test",
        },
        store=store,
    )
    assert reused.run_id == "run_cached_force"

    forced = start_async_diff_job(
        {
            "model_a": "/tmp/a",
            "model_b": "/tmp/b",
            "prompts": [{"id": "p1", "prompt": "hi"}],
            "fingerprint": "fp_force_test",
            "force": True,
        },
        store=store,
    )
    assert forced.run_id != "run_cached_force"


def test_jobs_yaml_suite_merges_config_and_execute_adopts_preflight_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "store")
    suite_jsonl = tmp_path / "suite.jsonl"
    suite_jsonl.write_text('{"id": "y1", "prompt": "hello"}\n', encoding="utf-8")
    cfg_yaml = tmp_path / "difflens.yaml"
    cfg_yaml.write_text(
        """
suite: suite.jsonl
sampling:
  mode: sampled
  k: 3
  temperature: 0.77
thresholds:
  confident_flip_margin: 0.28
""".strip(),
        encoding="utf-8",
    )

    class DummyProc:
        pid = 234567

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr("difflens.jobs.subprocess.Popen", lambda *a, **kw: DummyProc())
    queued = start_async_diff_job(
        {
            "model_a": "/tmp/a",
            "model_b": "/tmp/b",
            "suite": str(cfg_yaml),
            "sampling": {"max_new_tokens": 64},  # partial override; k/temperature should come from YAML
        },
        store=store,
    )
    assert queued.sampling.mode == "sampled"
    assert queued.sampling.k == 3
    assert queued.sampling.temperature == pytest.approx(0.77)
    assert queued.sampling.max_new_tokens == 64
    assert queued.thresholds.confident_flip_margin == pytest.approx(0.28)

    # Verify execute_job adopts preflight execution_plan gpu_index, sequential, and updates fingerprint
    ref_a = ModelRef(raw="/tmp/a", kind="local", path="/tmp/a")
    ref_b = ModelRef(raw="/tmp/b", kind="local", path="/tmp/b")
    pf_report = PreflightReport(
        ok=True,
        model_a=CheckpointInspectInfo(ref=ref_a, exists=True, format="hf_safetensors", fingerprint="pf_fp_a_111"),
        model_b=CheckpointInspectInfo(ref=ref_b, exists=True, format="hf_safetensors", fingerprint="pf_fp_b_222"),
        execution_plan=ExecutionPlan(strategy="sequential", device="cuda:2", gpu_index=2, safe=True),
    )

    captured_engine_kwargs: dict[str, Any] = {}

    class SpyDiffEngine:
        def __init__(
            self, ref_a: ModelRef, ref_b: ModelRef, gpu_index: int | None = None, sequential: bool = False, **kwargs: Any
        ) -> None:
            captured_engine_kwargs["gpu_index"] = gpu_index
            captured_engine_kwargs["sequential"] = sequential

        def run_diff(self, prompts: list[Any], **kwargs: Any) -> RunBundle:
            return _make_sample_bundle(run_id=queued.run_id)

        def unload(self) -> None:
            pass

    monkeypatch.setattr("difflens.jobs._run_preflight_if_available", lambda *a, **kw: pf_report)
    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=SpyDiffEngine))

    old_fp = queued.fingerprint
    done = execute_job(queued.run_id, home=store.home)
    assert done.status == "completed"
    assert captured_engine_kwargs["gpu_index"] == 2
    assert captured_engine_kwargs["sequential"] is True
    assert done.fingerprint != old_fp


def test_worker_coerce_local_model_ref_strips_ssh_from_base_model() -> None:
    ref1 = _coerce_local_model_ref(
        {
            "raw": "h100:/data/lora_b",
            "kind": "ssh",
            "host": "h100",
            "path": "/data/lora_b",
            "base_model": "h100:/data/base_model",
            "is_lora": True,
        }
    )
    assert ref1.kind == "local"
    assert ref1.host is None
    assert ref1.path == "/data/lora_b"
    assert ref1.base_model == "/data/base_model"

    ref2 = _coerce_local_model_ref(
        {
            "raw": "ssh://h100/models/lora",
            "kind": "ssh",
            "host": "h100",
            "path": "models/lora",
            "base_model": "ssh://h100/models/base",
            "is_lora": True,
        }
    )
    assert ref2.kind == "local"
    assert ref2.base_model == "models/base"


def test_run_store_save_run_preserves_existing_annotations(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    b = _make_sample_bundle(run_id="run_ann_keep", fingerprint="fp_ann")
    store.save_run(b)
    store.add_annotation("run_ann_keep", Annotation(prompt_id="p1", label="regression", note="Keep me"))

    # Overwrite with a fresh bundle that has empty annotations -> existing annotations must survive!
    updated = _make_sample_bundle(run_id="run_ann_keep", fingerprint="fp_ann", verdict="Updated verdict")
    assert updated.annotations == []
    store.save_run(updated)

    loaded = store.load_run("run_ann_keep")
    assert loaded.verdict == "Updated verdict"
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].note == "Keep me"


def test_doctor_host_returns_ok_false_when_required_packages_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Local host missing torch and difflens
    monkeypatch.setattr(
        "difflens.remote.ssh._check_local_packages",
        lambda: {"torch": None, "transformers": "4.45.0", "peft": None, "difflens": None},
    )
    local_doc = doctor_host(None)
    assert local_doc["reachable"] is True
    assert local_doc["ok"] is False
    assert set(local_doc["missing"]) == {"torch", "difflens"}

    # Remote host reachable but missing torch & difflens
    remote_payload = {
        "python_path": "/usr/bin/python3",
        "python_version": "3.12.0",
        "packages": {"torch": None, "transformers": "4.45.0", "peft": None, "difflens": None},
        "free_disk_gb": 100.0,
        "nvidia_smi_csv": "",
    }
    monkeypatch.setattr(
        "difflens.remote.ssh.run_ssh_command",
        lambda host, cmd, **kw: subprocess.CompletedProcess(
            ["ssh", host, cmd], 0, stdout=json.dumps(remote_payload) + "\n", stderr=""
        ),
    )
    remote_doc = doctor_host("h100", hosts_config_path=tmp_path / "hosts.toml")
    assert remote_doc["reachable"] is True
    assert remote_doc["ok"] is False
    assert set(remote_doc["missing"]) == {"torch", "difflens"}


# ---------------------------------------------------------------------------
# 11. Backbone audit regressions: SSH worker
# ---------------------------------------------------------------------------


def _use_child_as_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_code: str) -> tuple[Path, list[Any]]:
    """Run `child_code` in place of `ssh`. Returns the hosts config and the list of started processes."""
    real_popen = subprocess.Popen
    started: list[Any] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        proc = real_popen([sys.executable, "-c", child_code], **kwargs)
        started.append(proc)
        return proc

    hosts_cfg = tmp_path / "hosts.toml"
    save_host_config("h100", {"python_path": sys.executable}, config_path=hosts_cfg)
    monkeypatch.setattr("difflens.remote.ssh.subprocess.Popen", fake_popen)
    return hosts_cfg, started


def test_remote_job_survives_output_that_is_not_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1: one latin-1 byte on stderr stopped the reader, so the full pipe blocked the worker forever."""
    bundle = _make_sample_bundle(run_id="run_latin1")
    complete_line = json.dumps({"event": "complete", "bundle": bundle.model_dump(mode="json")})
    hosts_cfg, started = _use_child_as_ssh(
        tmp_path,
        monkeypatch,
        "import sys; sys.stdin.readline(); "
        "sys.stdout.buffer.write(b'Bienvenue \\xe9\\n'); sys.stdout.flush(); "
        "sys.stderr.buffer.write(b'\\xe9' + b'X' * 400000); sys.stderr.flush(); "
        f"sys.stdout.write({complete_line!r} + '\\n')",
    )
    result = run_remote_diff_job("h100", {"run_id": "run_latin1"}, hosts_config_path=hosts_cfg)
    assert result.run_id == "run_latin1"
    proc = started[0]
    assert proc.returncode == 0
    assert proc.stdin.closed and proc.stdout.closed and proc.stderr.closed


def test_remote_job_stops_ssh_when_the_callback_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1: a failed callback (for example a full disk) must not leave `ssh` running."""
    hosts_cfg, started = _use_child_as_ssh(
        tmp_path,
        monkeypatch,
        'import sys, time; print(\'{"event": "progress"}\', flush=True); time.sleep(60)',
    )

    def _full_disk(_evt: dict[str, Any]) -> None:
        raise OSError("No space left on device")

    t0 = time.monotonic()
    with pytest.raises(OSError, match="No space left"):
        run_remote_diff_job("h100", {"run_id": "run_cb"}, on_event=_full_disk, hosts_config_path=hosts_cfg)
    assert time.monotonic() - t0 < 10.0
    proc = started[0]
    assert proc.returncode is not None and proc.returncode != 0
    assert proc.stdin.closed and proc.stdout.closed and proc.stderr.closed


def test_remote_job_reports_stderr_when_ssh_exits_before_the_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hosts_cfg, _ = _use_child_as_ssh(
        tmp_path,
        monkeypatch,
        "import os, sys; os.close(0); sys.stderr.write('Permission denied (publickey)'); sys.exit(255)",
    )
    # Larger than a pipe buffer, so the write itself fails
    payload = {"run_id": "run_denied", "padding": "x" * 1_000_000}
    with pytest.raises(RemoteWorkerError, match="code 255.*Permission denied"):
        run_remote_diff_job("h100", payload, hosts_config_path=hosts_cfg)


def test_run_ssh_command_accepts_a_banner_that_is_not_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ssh = tmp_path / "ssh"
    fake_ssh.write_text("#!/bin/sh\nprintf 'caf\\351\\n[]\\n'\n", encoding="utf-8")
    fake_ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    proc = run_ssh_command("h100", "true")
    assert proc.stdout.splitlines()[-1] == "[]"


def test_doctor_uses_the_preflight_gpu_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """`doctor` reported 0.0 GB on Apple Silicon while `check` reported the real memory."""
    mps = GpuInfo(index=0, name="Apple Silicon (MPS)", total_vram_gb=11.84, free_vram_gb=4.19, backend="mps")
    monkeypatch.setattr("difflens.preflight.detect_local_gpus", lambda: [mps])
    assert doctor_host("local")["gpus"] == [mps.model_dump()]

    def _broken_probe() -> list[GpuInfo]:
        raise RuntimeError("driver error")

    monkeypatch.setattr("difflens.preflight.detect_local_gpus", _broken_probe)
    assert doctor_host("local")["gpus"] == []


def test_remote_probe_lora_uses_the_tokenizer_of_its_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (base / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (base / "added_tokens.json").write_text('{"<think>": 7}', encoding="utf-8")
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}), encoding="utf-8")

    def fake_run_ssh(host: str, remote_cmd: str, *, stdin_data: str, timeout: int = 30) -> Any:
        target = str(lora) if str(lora) in remote_cmd else str(base)
        return subprocess.run([sys.executable, "-", target], input=stdin_data, capture_output=True, text=True, timeout=timeout)

    monkeypatch.setattr("difflens.remote.ssh.run_ssh_command", fake_run_ssh)
    base_info, lora_info = probe_remote_checkpoint("h100", str(base)), probe_remote_checkpoint("h100", str(lora))
    assert base_info.has_chat_template is True
    assert lora_info.chat_template_hash == base_info.chat_template_hash
    assert lora_info.added_tokens == base_info.added_tokens == ["<think>"]


# ---------------------------------------------------------------------------
# 12. Backbone audit regressions: GPU leases
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 13. Backbone audit regressions: jobs
# ---------------------------------------------------------------------------


class _IdleProc:
    pid = 345678

    def poll(self) -> int | None:
        return None


def test_from_run_keeps_models_dtype_and_sampling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3: a repeat run with other settings gives a wrong result with no message."""
    store = RunStore(home=tmp_path / "store")
    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
    prev = _make_sample_bundle(run_id="run_prev", fingerprint="fp_prev")
    prev.model_a = ModelRef(raw="runs/a", kind="local", path=str(tmp_path / "runs" / "a"))
    prev.model_b = ModelRef(
        raw="runs/lora", kind="local", path=str(tmp_path / "runs" / "lora"), base_model=prev.model_a.path, is_lora=True
    )
    prev.sampling = SamplingConfig(mode="sampled", k=4, max_new_tokens=1024)
    prev.thresholds = ThresholdConfig(max_guard_regressions=7)
    prev.metadata = {"dtype": "torch.float32"}
    store.save_run(prev)

    repeat = start_async_diff_job({"from_run": "run_prev"}, store=store)
    assert (repeat.model_a.kind, repeat.model_a.path) == ("local", prev.model_a.path)
    assert repeat.model_a.raw == prev.model_a.path  # Never a relative path that can turn into a Hub ID
    assert (repeat.model_b.path, repeat.model_b.base_model) == (prev.model_b.path, prev.model_a.path)
    assert repeat.sampling == prev.sampling
    assert repeat.thresholds == prev.thresholds
    assert repeat.metadata["dtype"] == "fp32"
    saved = json.loads((store.run_dir(repeat.run_id) / "job_params.json").read_text(encoding="utf-8"))
    assert saved["dtype"] == "fp32"
    assert saved["model_b"]["base_model"] == prev.model_a.path

    # The same relative text means the same checkpoint, and explicit settings win over the earlier run
    changed = start_async_diff_job(
        {
            "from_run": "run_prev",
            "model_a": "runs/a",
            "model_b": "org/other-model",
            "dtype": "fp16",
            "sampling": {"k": 2},
        },
        store=store,
    )
    assert changed.model_a.path == prev.model_a.path
    assert (changed.model_b.kind, changed.model_b.path) == ("hf_hub", "org/other-model")
    assert changed.metadata["dtype"] == "fp16"
    assert (changed.sampling.k, changed.sampling.max_new_tokens) == (2, 1024)

    # Non-local refs do not match bare .path: local path "runs/a" must not turn into SSH, and unpinned Hub ID drops revision
    prev_remote = _make_sample_bundle(run_id="run_remote_prev", fingerprint="fp_remote_prev")
    prev_remote.model_a = ModelRef(raw="h100:runs/a", kind="ssh", host="h100", path="runs/a")
    prev_remote.model_b = ModelRef(raw="org/model@v1", kind="hf_hub", path="org/model", revision="v1")
    store.save_run(prev_remote)
    overridden = jobs_mod.apply_from_run_settings(
        {"model_a": "runs/a", "model_b": "org/model"},
        prev_remote,
    )
    assert overridden["model_a"] == "runs/a"
    assert overridden["model_b"] == "org/model"


def test_worker_that_cannot_start_marks_the_run_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-12: the run stayed "running" with no PID and blocked every identical request."""
    store = RunStore(home=tmp_path / "store")
    params = {"model_a": "/tmp/a", "model_b": "/tmp/b", "prompts": [{"id": "p1", "prompt": "hi"}]}

    def _no_process(*_a: Any, **_kw: Any) -> Any:
        raise OSError("Too many open files")

    with monkeypatch.context() as m:
        m.setattr(jobs_mod.subprocess, "Popen", _no_process)
        with pytest.raises(OSError, match="Too many open files"):
            start_async_diff_job(params, store=store)

    [failed] = store.list_runs()
    assert failed.status == "failed"
    assert failed.error is not None
    assert failed.error.error_code == "WORKER_START_FAILED"
    assert "Too many open files" in failed.error.message

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
    retry = start_async_diff_job(params, store=store)
    assert retry.run_id != failed.run_id
    assert retry.status == "running"


@pytest.mark.parametrize("cached_before", [True, False])
def test_finished_hub_run_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached_before: bool) -> None:
    """P1-9: the second identical request for a Hub pair must return the finished run."""
    from huggingface_hub import constants

    from difflens.specs import fingerprint_model_ref, parse_model_ref

    hub = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))

    def _download() -> None:
        for name in ("a", "b"):
            refs = hub / f"models--org--{name}" / "refs"
            refs.mkdir(parents=True, exist_ok=True)
            (refs / "main").write_text(name * 40, encoding="utf-8")

    if cached_before:
        _download()

    class _DownloadingEngine:
        def __init__(self, ref_a: ModelRef, ref_b: ModelRef) -> None:
            pass

        def run_diff(self, prompts: list[Any]) -> RunBundle:
            _download()
            return _make_sample_bundle()

    def _hub_preflight(ref_a: ModelRef, ref_b: ModelRef, _params: dict[str, Any]) -> PreflightReport:
        infos = [
            CheckpointInspectInfo(ref=r, exists=True, format="hf_hub", fingerprint=fingerprint_model_ref(r))
            for r in (ref_a, ref_b)
        ]
        return PreflightReport(ok=True, model_a=infos[0], model_b=infos[1])

    monkeypatch.setattr(jobs_mod, "_run_preflight_if_available", _hub_preflight)
    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=_DownloadingEngine))
    monkeypatch.setattr(jobs_mod, "resolve_gpu_lease_key", lambda gpu: "gpu:cpu")

    store = RunStore(home=tmp_path / "store")
    params = {"model_a": "org/a", "model_b": "org/b", "prompts": [{"id": "p1", "prompt": "hi"}]}
    with monkeypatch.context() as m:
        m.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
        first = start_async_diff_job(params, store=store)
    done = execute_job(first.run_id, home=store.home)
    assert done.status == "completed", done.error
    assert start_async_diff_job(params, store=store).run_id == first.run_id
    assert parse_model_ref("org/a").kind == "hf_hub"


def test_finished_job_keeps_the_settings_that_live_inspection_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Engine:
        def __init__(self, ref_a: ModelRef, ref_b: ModelRef) -> None:
            pass

        def run_diff(self, prompts: list[Any]) -> RunBundle:
            return _make_sample_bundle()

    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=_Engine))
    monkeypatch.setattr(jobs_mod, "resolve_gpu_lease_key", lambda gpu: "gpu:cpu")
    store = RunStore(home=tmp_path / "store")
    with monkeypatch.context() as m:
        m.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
        queued = start_async_diff_job(
            {
                "model_a": "/tmp/a",
                "model_b": "/tmp/b",
                "prompts": [{"id": "p1", "prompt": "hi"}],
                "sequential": True,
                "gpu_index": 3,
                "skip_preflight": True,
            },
            store=store,
        )
    done = execute_job(queued.run_id, home=store.home)
    assert done.status == "completed", done.error
    assert (done.metadata["sequential"], done.metadata["gpu_index"], done.metadata["dtype"]) == (True, 3, "bf16")


# ---------------------------------------------------------------------------
# 14. Backbone audit regressions: progress of an active run
# ---------------------------------------------------------------------------


def _prompt_result(i: int, **fields: Any) -> PromptDiffResult:
    return PromptDiffResult(prompt_id=f"p{i}", prompt_text=f"prompt {i}", text_a="x", text_b="x", **fields)


def _start_active_run(store: RunStore, status: str = "running") -> RunBundle:
    bundle = _make_sample_bundle(run_id="run_active", fingerprint="fp_active", status=status)
    bundle.prompts = []
    store.save_run(bundle)
    return bundle


def test_progress_updates_do_not_rewrite_earlier_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-10: each finished prompt rewrote all earlier ones, so 100 prompts took 117 seconds."""
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store, status="queued")
    run_json_before = store.run_file("run_active").read_bytes()
    index_before = store.index_path.read_bytes()

    written: list[tuple[str, int]] = []
    real_write = store_mod._atomic_write_text

    def _spy_write(path: Path, text: str) -> None:
        written.append((path.name, len(text)))
        real_write(path, text)

    monkeypatch.setattr(store_mod, "_atomic_write_text", _spy_write)
    payload = "y" * 20_000
    for i in range(30):
        store.update_progress(
            "run_active",
            RunProgress(stage="running", completed_prompts=i + 1, total_prompts=30),
            prompt_result=_prompt_result(i, rendered_prompt_a=payload),
        )

    assert store.run_file("run_active").read_bytes() == run_json_before
    assert store.index_path.read_bytes() == index_before
    # One prompt file and one short progress file per prompt, whatever came before
    assert len(written) == 60
    assert max(size for _, size in written) < 30_000

    loaded = store.load_run("run_active")
    assert loaded.status == "running"
    assert loaded.progress.completed_prompts == 30
    assert [p.prompt_id for p in loaded.prompts] == [f"p{i}" for i in range(30)]

    # A repeated prompt replaces its result and keeps its place
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(3, check_delta="pass->fail"))
    loaded = store.load_run("run_active")
    assert len(loaded.prompts) == 30
    assert loaded.prompts[3].check_delta == "pass->fail"

    # The run list shows the live state
    [row] = store.list_run_summaries()
    assert row["status"] == "running"
    assert row["total_prompts"] == 30
    assert row["outcomes"]["broke"] == 1 and row["outcomes"]["same"] == 29

    # The next save puts everything into run.json
    loaded.status = "completed"
    store.save_run(loaded)
    assert not store.live_file("run_active").exists()
    assert not store.live_prompts_dir("run_active").exists()
    final = store.load_run("run_active")
    assert final.status == "completed" and len(final.prompts) == 30
    assert store.list_run_summaries()[0]["status"] == "completed"


def test_live_files_left_by_a_crash_do_not_change_a_newer_run(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    bundle = _start_active_run(store)
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
    live_text = store.live_file("run_active").read_text(encoding="utf-8")

    bundle.status = "completed"
    bundle.prompts = [_prompt_result(1), _prompt_result(2)]
    store.save_run(bundle)
    # As if the process stopped after it wrote run.json and before it deleted the live files
    store.live_file("run_active").write_text(live_text, encoding="utf-8")
    loaded = store.load_run("run_active")
    assert loaded.status == "completed"
    assert [p.prompt_id for p in loaded.prompts] == ["p1", "p2"]


def test_annotation_during_an_active_run_keeps_live_results(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
    store.add_annotation("run_active", Annotation(prompt_id="p0", label="noise", note="n"))
    loaded = store.load_run("run_active")
    assert [p.prompt_id for p in loaded.prompts] == ["p0"]
    assert [a.note for a in loaded.annotations] == ["n"]


def test_readers_never_see_fewer_prompts_while_a_run_is_saved(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    stop = threading.Event()
    counts: list[int] = []
    errors: list[BaseException] = []

    def _read() -> None:
        try:
            while not stop.is_set():
                counts.append(len(store.load_run("run_active").prompts))
        except BaseException as exc:
            errors.append(exc)

    reader = threading.Thread(target=_read)
    reader.start()
    try:
        for i in range(40):
            bundle = store.load_run("run_active")
            if not bundle.prompts:
                store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(0))
                bundle = store.load_run("run_active")
            store.save_run(bundle)
            store.update_progress("run_active", RunProgress(stage="running"), prompt_result=_prompt_result(i + 1))
    finally:
        stop.set()
        reader.join(timeout=10)
    assert not errors
    assert counts == sorted(counts)


def test_update_progress_for_a_missing_run_creates_nothing(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    with pytest.raises(FileNotFoundError):
        store.update_progress("run_missing", RunProgress(stage="running"))
    assert not store.run_dir("run_missing").exists()


def test_failed_prompt_is_not_shown_as_unchanged(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_failed_prompt")
    bundle.prompts = [PromptDiffResult(prompt_id="p1", prompt_text="x", error="ValueError: bad template")]
    store.save_run(bundle)
    [row] = store.list_run_summaries()
    assert row["outcomes"]["unreliable"] == 1 and row["outcomes"]["same"] == 0
    assert row["non_finite_prompts"] == 0


def test_read_status_and_get_job_status_avoid_full_run_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Status polling reads status.json + live.json without loading full run.json or prompt files."""
    store = RunStore(home=tmp_path / "store")
    _start_active_run(store)
    store.update_progress(
        "run_active",
        RunProgress(stage="running", message="p0 done", completed_prompts=1, total_prompts=2),
        prompt_result=_prompt_result(0),
    )

    # Spy on load_run to prove normal status polls never touch it
    def _forbid_load_run(run_id: str) -> RunBundle:
        raise AssertionError(f"load_run should not be called during normal status poll ({run_id})")

    monkeypatch.setattr(store, "load_run", _forbid_load_run)

    st = get_job_status("run_active", store=store)
    assert st["status"] == "running"
    assert st["progress"]["completed_prompts"] == 1
    assert st["progress"]["message"] == "p0 done"

    raw_st = store.read_status("run_active")
    assert len(raw_st["prompt_summaries"]) == 1
    assert raw_st["prompt_summaries"][0]["prompt_id"] == "p0"

    # Terminal run also avoids load_run
    done = _make_sample_bundle(run_id="run_done_status", status="completed", verdict="All good")
    store.save_run(done)
    st_done = get_job_status("run_done_status", store=store)
    assert st_done["status"] == "completed"
    assert st_done["verdict"] == "All good"

    # Legacy run without status.json falls back cleanly to run.json
    store.status_file("run_done_status").unlink()
    st_legacy = get_job_status("run_done_status", store=store)
    assert st_legacy["status"] == "completed"
    assert st_legacy["verdict"] == "All good"

    # read_annotations works without load_run
    store.add_annotation("run_done_status", Annotation(prompt_id="p1", label="regression", note="checked"))
    anns = store.read_annotations("run_done_status")
    assert [a.note for a in anns] == ["checked"]


def test_model_load_errors_map_to_stable_codes_with_short_messages_and_raw_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, gated, and offline Hub load failures emit stable codes, short messages, and raw text in details."""
    from difflens.specs import classify_model_load_error

    class RepositoryNotFoundError(Exception):
        pass

    class GatedRepoError(Exception):
        pass

    class LocalEntryNotFoundError(Exception):
        pass

    # Wrapped cause (as transformers does when raising OSError from huggingface_hub errors)
    try:
        try:
            raise RepositoryNotFoundError("404 Client Error: Repository Not Found for url: https://huggingface.co/bad/repo")
        except RepositoryNotFoundError as cause:
            raise OSError("bad/repo is not a local folder and is not a valid model identifier") from cause
    except OSError as exc:
        err = classify_model_load_error(exc)
        assert err is not None
        assert err.error_code == "MODEL_NOT_FOUND"
        assert "not found" in err.message.lower()
        assert "bad/repo" in err.details["raw_error"]

    err_gated = classify_model_load_error(GatedRepoError("403 Client Error: Cannot access gated repo"))
    assert err_gated is not None
    assert err_gated.error_code == "MODEL_ACCESS_DENIED"
    assert "HF_TOKEN" in err_gated.message
    assert "gated repo" in err_gated.details["raw_error"]

    err_net = classify_model_load_error(
        LocalEntryNotFoundError("Cannot find the requested files in the disk cache and outgoing traffic has been disabled.")
    )
    assert err_net is not None
    assert err_net.error_code == "MODEL_NETWORK_UNAVAILABLE"
    assert "network" in err_net.message.lower()
    assert "outgoing traffic" in err_net.details["raw_error"]

    assert classify_model_load_error(RuntimeError("unrelated internal bug")) is None

    # End-to-end through execute_job
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_missing_repo", status="running")
    bundle.prompts = []
    store.save_run(bundle)
    (store.run_dir("run_missing_repo") / "job_params.json").write_text(
        json.dumps(
            {
                "run_id": "run_missing_repo",
                "model_a": "org/does-not-exist",
                "model_b": "org/other",
                "prompts": [{"id": "p1", "prompt": "hi"}],
                "skip_preflight": True,
            }
        ),
        encoding="utf-8",
    )

    class _MissingRepoEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_diff(self, *args: Any, **kwargs: Any) -> Any:
            raise OSError("org/does-not-exist is not a local folder and is not a valid model identifier")

        def unload(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=_MissingRepoEngine))
    failed = execute_job("run_missing_repo", home=store.home)
    assert failed.status == "failed"
    assert failed.error is not None
    assert failed.error.error_code == "MODEL_NOT_FOUND"
    assert "raw_error" in failed.error.details


def test_delete_run_uses_index_lock_and_removes_status_sidecar(tmp_path: Path) -> None:
    """Concurrent delete_run and save_run never drop a surviving run from index.json, and status.json is removed."""
    store = RunStore(home=tmp_path / "store")
    for i in range(15):
        store.save_run(_make_sample_bundle(run_id=f"run_del_{i}", fingerprint=f"fp_del_{i}"))
    assert store.status_file("run_del_0").is_file()

    errors: list[BaseException] = []

    def _deleter() -> None:
        try:
            for i in range(15):
                assert store.delete_run(f"run_del_{i}") is True
        except BaseException as exc:
            errors.append(exc)

    def _saver() -> None:
        try:
            for i in range(15):
                store.save_run(_make_sample_bundle(run_id=f"run_keep_{i}", fingerprint=f"fp_keep_{i}"))
        except BaseException as exc:
            errors.append(exc)

    t_del = threading.Thread(target=_deleter)
    t_save = threading.Thread(target=_saver)
    t_del.start()
    t_save.start()
    t_del.join(timeout=15)
    t_save.join(timeout=15)
    assert not errors

    # Every saved run must still be present in index.json; every deleted run (and its status.json) must be gone
    index = store._read_index()
    for i in range(15):
        assert f"run_keep_{i}" in index["runs"]
        assert f"run_del_{i}" not in index["runs"]
        assert not store.status_file(f"run_del_{i}").exists()
        with pytest.raises(FileNotFoundError):
            store.read_status(f"run_del_{i}")
    summary_ids = {row["run_id"] for row in store.list_run_summaries(limit=100)}
    assert summary_ids == {f"run_keep_{i}" for i in range(15)}


def test_load_run_normalizes_legacy_inflection_and_preflight_layer_mismatch(tmp_path: Path) -> None:
    """Re-opening old runs through RunStore.load_run upgrades legacy split rules so GUI and CLI agree."""
    from difflens.checks import INFLECTION_RULE_VERSION
    from difflens.schemas import CheckpointInspectInfo, LayerLensPoint, PreflightReport, TokenInternals

    store = RunStore(home=tmp_path / "store")

    # 1. Old Gen-1/Gen-2 run with aligned layers where old rule named L19 instead of sign-split L2
    b_aligned = _make_sample_bundle(run_id="run_old_aligned", fingerprint="fp_old_a")
    b_aligned.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="Write",
        token_b_id=2,
        token_b_text="Here",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0, logit_a_token_a=0.0, logit_a_token_b=3.0, logit_b_token_a=0.0, logit_b_token_b=9.0, delta_logit_diff=6.0
            ),
            LayerLensPoint(
                layer=1, logit_a_token_a=0.0, logit_a_token_b=0.2, logit_b_token_a=0.0, logit_b_token_b=9.6, delta_logit_diff=9.4
            ),
            LayerLensPoint(
                layer=2,
                logit_a_token_a=0.0,
                logit_a_token_b=-2.8,
                logit_b_token_a=0.0,
                logit_b_token_b=9.3,
                delta_logit_diff=12.1,
            ),
            LayerLensPoint(
                layer=3,
                logit_a_token_a=0.0,
                logit_a_token_b=-8.1,
                logit_b_token_a=0.0,
                logit_b_token_b=12.7,
                delta_logit_diff=20.8,
            ),
        ],
        inflection_layer=1,
        largest_step_layer=3,
        inflection_summary="Not flat L0 (gap up to 6.00) -> Splits at L1 (gap +9.40 logit, +20.80 at L3, largest step +8.70 at L3)",
    )
    store.save_run(b_aligned)
    loaded = store.load_run("run_old_aligned")
    ti = loaded.prompts[0].internals["p1.b.t0"]
    assert ti.inflection_layer == 2
    assert ti.largest_step_layer == 3
    assert ti.inflection_rule_version == INFLECTION_RULE_VERSION
    assert ti.inflection_summary.startswith("Splits at L2")

    # 2. Old run with mismatched layer counts only recorded in preflight (like run_80d6df16)
    b_mismatch = _make_sample_bundle(run_id="run_old_mismatch", fingerprint="fp_old_m")
    b_mismatch.preflight = PreflightReport(
        ok=True,
        model_a=CheckpointInspectInfo(ref=b_mismatch.model_a, num_hidden_layers=24),
        model_b=CheckpointInspectInfo(ref=b_mismatch.model_b, num_hidden_layers=32),
    )
    b_mismatch.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0,
                logit_a_token_a=0.0,
                logit_a_token_b=-6.0,
                logit_b_token_a=0.0,
                logit_b_token_b=11.0,
                delta_logit_diff=17.0,
            ),
        ],
        inflection_layer=0,
        inflection_summary="Diverges at L0 (+17.00 logit)",
    )
    store.save_run(b_mismatch)
    loaded_m = store.load_run("run_old_mismatch")
    ti_m = loaded_m.prompts[0].internals["p1.b.t0"]
    assert ti_m.layer_count_mismatch is True
    assert (ti_m.num_layers_a, ti_m.num_layers_b) == (24, 32)
    assert ti_m.inflection_layer is None
    assert ti_m.largest_step_layer is None
    assert "No aligned split" in ti_m.inflection_summary


def test_annotation_stable_ids_legacy_load_update_delete_and_api_routes(tmp_path: Path) -> None:
    """Annotations have stable IDs, load from legacy ID-less files, and support PUT/DELETE with Unicode and newlines."""
    from fastapi.testclient import TestClient

    from difflens.api import create_app

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_ann_crud", fingerprint="fp_ann_crud")
    store.save_run(bundle)

    # 1. Legacy annotations.json without `id` fields must still load with deterministic stable IDs
    legacy_note = "Line 1: café 東京 🚀\nLine 2: α + β → γ"
    store.annotations_file("run_ann_crud").write_text(
        json.dumps(
            [
                {
                    "prompt_id": "p1",
                    "label": "investigate",
                    "note": legacy_note,
                    "author": "alice",
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded1 = store.load_run("run_ann_crud")
    loaded2 = store.load_run("run_ann_crud")
    assert len(loaded1.annotations) == 1
    legacy_id = loaded1.annotations[0].id
    assert legacy_id.startswith("ann_")
    assert legacy_id == loaded2.annotations[0].id
    assert loaded1.annotations[0].note == legacy_note

    # 2. Edit and delete via API routes (PUT & DELETE /api/runs/{run_id}/annotations/{id})
    app = create_app(store=store, auth_token="tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "tok"}

    # Add a second annotation via POST
    multiline_unicode = "First line — 日本語\nSecond line: naïve résumé\nThird: 🔬"
    r_post = client.post(
        "/api/runs/run_ann_crud/annotations",
        json={"prompt_id": "p1", "label": "regression", "note": multiline_unicode, "author": "bob"},
        headers=hdrs,
    )
    assert r_post.status_code == 200, r_post.text
    created = r_post.json()
    assert created["id"].startswith("ann_")
    assert created["id"] != legacy_id
    assert created["note"] == multiline_unicode

    # Update the legacy annotation via PUT (fixing a typo, preserving line breaks + Unicode)
    fixed_note = "Fixed typo: café 東京 ✨\nStill line 2\nLine 3"
    r_put = client.put(
        f"/api/runs/run_ann_crud/annotations/{legacy_id}",
        json={"label": "expected_change", "note": fixed_note},
        headers=hdrs,
    )
    assert r_put.status_code == 200, r_put.text
    updated = r_put.json()
    assert updated["id"] == legacy_id
    assert updated["prompt_id"] == "p1"
    assert updated["label"] == "expected_change"
    assert updated["note"] == fixed_note
    assert updated["author"] == "alice"
    assert updated["created_at"] == "2026-01-01T00:00:00+00:00"

    # Reload confirms both annotations survived with exact Unicode & line breaks
    after_put = store.load_run("run_ann_crud")
    assert [a.id for a in after_put.annotations] == [legacy_id, created["id"]]
    assert after_put.annotations[0].note == fixed_note
    assert after_put.annotations[1].note == multiline_unicode

    # Delete the created annotation via DELETE
    r_del = client.delete(f"/api/runs/run_ann_crud/annotations/{created['id']}", headers=hdrs)
    assert r_del.status_code == 200, r_del.text
    assert r_del.json() == {"deleted": True, "id": created["id"]}
    assert [a.id for a in store.load_run("run_ann_crud").annotations] == [legacy_id]

    # Deleting again or updating a missing ID returns 404
    assert client.delete(f"/api/runs/run_ann_crud/annotations/{created['id']}", headers=hdrs).status_code == 404
    assert (
        client.put(
            "/api/runs/run_ann_crud/annotations/ann_missing",
            json={"note": "x"},
            headers=hdrs,
        ).status_code
        == 404
    )
    assert client.delete("/api/runs/run_missing/annotations/ann_missing", headers=hdrs).status_code == 404


def test_legacy_run_json_is_never_mutated_by_read_export_annotate_pin_or_xray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old run.json stays byte-identical after show, export, X-ray view, annotate, and pin; uncached X-ray adds only the new token."""
    import hashlib

    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    import difflens.cli as cli_mod
    from difflens.api import create_app
    from difflens.checks import INFLECTION_RULE_VERSION
    from difflens.schemas import LayerLensPoint, TokenInternals

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)

    # Write a legacy run.json directly on disk (old split rule, no inflection_rule_version)
    bundle = _make_sample_bundle(run_id="run_legacy_ro", fingerprint="fp_legacy_ro")
    bundle.prompts[0].internals["p1.b.t0"] = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="Write",
        token_b_id=2,
        token_b_text="Here",
        delta_logit_lens=[
            LayerLensPoint(
                layer=0, logit_a_token_a=0.0, logit_a_token_b=3.0, logit_b_token_a=0.0, logit_b_token_b=9.0, delta_logit_diff=6.0
            ),
            LayerLensPoint(
                layer=1,
                logit_a_token_a=0.0,
                logit_a_token_b=-2.8,
                logit_b_token_a=0.0,
                logit_b_token_b=9.3,
                delta_logit_diff=12.1,
            ),
        ],
        inflection_layer=0,
        largest_step_layer=None,
        inflection_summary="Diverges at L0 (+6.00 logit)",
    )
    rdir = store.run_dir("run_legacy_ro")
    rdir.mkdir(parents=True, exist_ok=True)
    rfile = store.run_file("run_legacy_ro")
    raw_legacy = bundle.model_dump(mode="json")
    raw_legacy["prompts"][0]["internals"]["p1.b.t0"].pop("inflection_rule_version", None)
    rfile.write_text(json.dumps(raw_legacy, separators=(",", ":")), encoding="utf-8")
    initial_sha = hashlib.sha256(rfile.read_bytes()).hexdigest()

    # In-memory load upgrades to rule v2 (split=1)
    loaded = store.load_run("run_legacy_ro")
    assert loaded.prompts[0].internals["p1.b.t0"].inflection_layer == 1
    assert loaded.prompts[0].internals["p1.b.t0"].inflection_rule_version == INFLECTION_RULE_VERSION

    # Run show, status, export --html, export --bundle, annotate, pin, and API cached X-ray view
    runner = CliRunner()
    app = create_app(store=store, auth_token="tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "tok"}

    for cmd in (
        ["show", "run_legacy_ro", "--json"],
        ["show", "run_legacy_ro", "p1.b.t0", "--lens", "--json"],
        ["status", "run_legacy_ro", "--json"],
        ["export", "run_legacy_ro", "--html", str(tmp_path / "out.html"), "--json"],
        ["export", "run_legacy_ro", "--bundle", str(tmp_path / "out.difflens"), "--json"],
        ["annotate", "run_legacy_ro", "p1", "--note", "checked", "--json"],
        ["pin", "run_legacy_ro", "p1", "--suite", str(tmp_path / "suite.jsonl"), "--json"],
    ):
        res = runner.invoke(cli_mod.app, cmd)
        assert res.exit_code == 0, f"{cmd}: {res.output}"
        assert hashlib.sha256(rfile.read_bytes()).hexdigest() == initial_sha, f"run.json changed after {cmd}"

    r_xray = client.get("/api/runs/run_legacy_ro/tokens/p1.b.t0/internals", headers=hdrs)
    assert r_xray.status_code == 200
    assert r_xray.json()["inflection_layer"] == 1
    assert hashlib.sha256(rfile.read_bytes()).hexdigest() == initial_sha

    # Saving a newly computed uncached X-ray token adds ONLY the new token, leaving legacy p1.b.t0 untouched on disk
    new_ti = TokenInternals(
        token_ref="p1.b.t1",
        prompt_id="p1",
        side="b",
        token_pos=1,
        token_a_id=3,
        token_a_text="a",
        token_b_id=4,
        token_b_text="b",
        inflection_layer=1,
        largest_step_layer=1,
        inflection_summary="Splits at L1 (gap +5.00 logit)",
        inflection_rule_version=INFLECTION_RULE_VERSION,
    )
    store.save_token_internals("run_legacy_ro", "p1", "p1.b.t1", new_ti)
    on_disk = json.loads(rfile.read_text(encoding="utf-8"))
    old_on_disk = on_disk["prompts"][0]["internals"]["p1.b.t0"]
    new_on_disk = on_disk["prompts"][0]["internals"]["p1.b.t1"]
    assert old_on_disk["inflection_layer"] == 0
    assert old_on_disk["inflection_summary"] == "Diverges at L0 (+6.00 logit)"
    assert old_on_disk.get("inflection_rule_version") is None
    assert new_on_disk["inflection_rule_version"] == INFLECTION_RULE_VERSION
    assert new_on_disk["inflection_layer"] == 1


def test_stale_save_run_never_resurrects_deleted_or_duplicates_edited_annotations(tmp_path: Path) -> None:
    """annotations.json is authoritative by ID; a stale save_run cannot undo edits or deletes."""
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_ann_stale", fingerprint="fp_ann_stale")
    store.save_run(bundle)

    a1 = Annotation(prompt_id="p1", label="investigate", note="original 1")
    a2 = Annotation(prompt_id="p1", label="regression", note="to delete")
    store.add_annotation("run_ann_stale", a1)
    store.add_annotation("run_ann_stale", a2)

    # Simulate a worker holding a stale in-memory copy loaded before edits/deletes
    stale_bundle = store.load_run("run_ann_stale")
    assert [a.id for a in stale_bundle.annotations] == [a1.id, a2.id]

    # User edits a1 and deletes a2 while the stale bundle is still in memory
    store.update_annotation("run_ann_stale", a1.id, label="expected_change", note="edited 1")
    assert store.delete_annotation("run_ann_stale", a2.id) is True

    # Stale save_run must keep the edited a1 (no duplicate ID) and keep a2 deleted
    store.save_run(stale_bundle)
    reloaded = store.load_run("run_ann_stale")
    assert len(reloaded.annotations) == 1
    assert reloaded.annotations[0].id == a1.id
    assert reloaded.annotations[0].note == "edited 1"
    assert reloaded.annotations[0].label == "expected_change"
    assert store.delete_annotation("run_ann_stale", a1.id) is True
    assert store.load_run("run_ann_stale").annotations == []


def test_save_token_internals_does_not_bless_stale_status_sidecar(tmp_path: Path) -> None:
    """save_token_internals updates status.json's run_version only if the old stamp already matched run.json."""
    from difflens.schemas import TokenInternals

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_stale_status", fingerprint="fp_stale_status")
    bundle.status = "failed"
    store.save_run(bundle)

    # Simulate a crash that left a stale status.json saying "completed" with an old run_version stamp
    sfile = store.status_file("run_stale_status")
    stale_status = json.loads(sfile.read_text(encoding="utf-8"))
    stale_status["status"] = "completed"
    stale_status["run_version"] = [0, 0]
    sfile.write_text(json.dumps(stale_status), encoding="utf-8")

    ti = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
    )
    store.save_token_internals("run_stale_status", "p1", "p1.b.t0", ti)

    # Stale status.json must NOT have been re-stamped; read_status must still report "failed" from run.json
    after_sidecar = json.loads(sfile.read_text(encoding="utf-8"))
    assert after_sidecar["run_version"] == [0, 0]
    assert store.read_status("run_stale_status")["status"] == "failed"

    # When status.json IS valid (matches run.json), save_token_internals DOES advance run_version
    bundle_ok = _make_sample_bundle(run_id="run_fresh_status", fingerprint="fp_fresh_status")
    store.save_run(bundle_ok)
    store.save_token_internals("run_fresh_status", "p1", "p1.b.t0", ti)
    st = store.run_file("run_fresh_status").stat()
    fresh_sidecar = json.loads(store.status_file("run_fresh_status").read_text(encoding="utf-8"))
    assert fresh_sidecar["run_version"] == [st.st_ino, st.st_mtime_ns]


def test_run_records_started_at_and_duration_sec_while_old_runs_stay_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New runs persist started_at and duration_sec (in run.json, index, and status); legacy runs default to None."""
    from difflens.jobs import execute_job
    from difflens.results_diff import run_results_diff

    store = RunStore(home=tmp_path / "store")

    # 1. Old run.json without started_at / duration_sec loads cleanly with None
    old_bundle = _make_sample_bundle(run_id="run_old_no_time", fingerprint="fp_old_time")
    store.save_run(old_bundle)
    raw_old = json.loads(store.run_file("run_old_no_time").read_text(encoding="utf-8"))
    raw_old.pop("started_at", None)
    raw_old.pop("duration_sec", None)
    store.run_file("run_old_no_time").write_text(json.dumps(raw_old), encoding="utf-8")
    loaded_old = store.load_run("run_old_no_time")
    assert loaded_old.started_at is None
    assert loaded_old.duration_sec is None

    # 2. results_diff populates started_at and duration_sec
    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text('{"id": "p1", "output": "ok"}\n', encoding="utf-8")
    fb.write_text('{"id": "p1", "output": "ok!"}\n', encoding="utf-8")
    rb = run_results_diff(fa, fb)
    assert isinstance(rb.started_at, str) and rb.started_at
    assert isinstance(rb.duration_sec, float) and rb.duration_sec >= 0.0
    store.save_run(rb)
    summary = next(e for e in store.list_run_summaries() if e["run_id"] == rb.run_id)
    assert summary["started_at"] == rb.started_at
    assert summary["duration_sec"] == rb.duration_sec
    status = store.read_status(rb.run_id)
    assert status["started_at"] == rb.started_at
    assert status["duration_sec"] == rb.duration_sec

    # 3. execute_job (0-prompt fast path) records started_at and duration_sec
    queued = _make_sample_bundle(run_id="run_job_time", fingerprint="fp_job_time")
    queued.status = "queued"
    store.save_run(queued)
    (store.run_dir("run_job_time") / "job_params.json").write_text(
        json.dumps({"model_a": str(tmp_path / "a"), "model_b": str(tmp_path / "b"), "prompts": []}),
        encoding="utf-8",
    )
    done = execute_job("run_job_time", home=store.home)
    assert done.status == "completed"
    assert isinstance(done.started_at, str) and done.started_at
    assert isinstance(done.duration_sec, float) and done.duration_sec >= 0.0


def test_remote_scripts_parse_on_python_36() -> None:
    """All inline SSH scripts must parse on Python 3.6 (system python3 on older Linux hosts)."""
    import ast

    from difflens.remote import ssh as ssh_mod

    scripts = [(name, val) for name, val in vars(ssh_mod).items() if name.endswith("_SCRIPT") and isinstance(val, str)]
    assert len(scripts) >= 3
    for name, src in scripts:
        ast.parse(src, filename=name, feature_version=(3, 6))


def test_duration_sec_for_cancelled_and_dead_worker_runs(tmp_path: Path) -> None:
    """Cancelled runs set duration_sec when started_at is known; queued cancels and dead workers leave it None."""
    from datetime import datetime, timedelta

    from difflens.jobs import cancel_job, get_job_status

    store = RunStore(home=tmp_path / "store")

    # 1. Cancelled while running with known started_at -> sets duration_sec
    running = _make_sample_bundle(run_id="run_cancel_run", fingerprint="fp_cr")
    running.status = "running"
    running.started_at = (datetime.now(UTC) - timedelta(seconds=12)).isoformat()
    store.save_run(running)
    assert cancel_job("run_cancel_run", store=store) is True
    cancelled = store.load_run("run_cancel_run")
    assert cancelled.status == "cancelled"
    assert cancelled.duration_sec is not None and 10.0 <= cancelled.duration_sec <= 30.0

    # 2. Cancelled while queued with no started_at -> leaves duration_sec as None
    queued = _make_sample_bundle(run_id="run_cancel_q", fingerprint="fp_cq")
    queued.status = "queued"
    queued.started_at = None
    store.save_run(queued)
    assert cancel_job("run_cancel_q", store=store) is True
    assert store.load_run("run_cancel_q").duration_sec is None

    # 3. Dead worker detected later -> end time unknown, so duration_sec stays None
    dead = _make_sample_bundle(run_id="run_dead_worker", fingerprint="fp_dw")
    dead.status = "running"
    dead.started_at = (datetime.now(UTC) - timedelta(seconds=60)).isoformat()
    dead.worker_pid = 999999999
    store.save_run(dead)
    st = get_job_status("run_dead_worker", store=store)
    assert st["status"] == "failed"
    assert store.load_run("run_dead_worker").duration_sec is None


def test_import_bundle_merges_annotations_by_id_with_local_winning(tmp_path: Path) -> None:
    """Importing a .difflens bundle into an existing run ID keeps local edits and adds new imported notes."""
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_imp_merge", fingerprint="fp_imp_merge")
    store.save_run(bundle)

    shared = Annotation(id="ann_shared000001", prompt_id="p1", label="investigate", note="local edited version")
    local_only = Annotation(id="ann_local0000002", prompt_id="p1", label="noise", note="local only")
    store.add_annotation("run_imp_merge", shared)
    store.add_annotation("run_imp_merge", local_only)

    # Create a .difflens export containing an older version of `ann_shared000001` plus a brand-new imported note
    imported_bundle = _make_sample_bundle(run_id="run_imp_merge", fingerprint="fp_imp_merge")
    imported_bundle.annotations = [
        Annotation(id="ann_shared000001", prompt_id="p1", label="regression", note="imported older version"),
        Annotation(id="ann_import000003", prompt_id="p1", label="expected_change", note="imported teammate note"),
    ]
    bundle_file = tmp_path / "teammate.difflens"
    bundle_file.write_text(imported_bundle.model_dump_json(), encoding="utf-8")

    result = store.import_bundle(bundle_file)
    by_id = {a.id: a for a in result.annotations}
    assert set(by_id) == {"ann_shared000001", "ann_local0000002", "ann_import000003"}
    assert by_id["ann_shared000001"].note == "local edited version"
    assert by_id["ann_shared000001"].label == "investigate"
    assert by_id["ann_local0000002"].note == "local only"
    assert by_id["ann_import000003"].note == "imported teammate note"
    assert len(store.load_run("run_imp_merge").annotations) == 3


def test_delete_run_holds_run_lock_and_late_xray_save_is_noop(tmp_path: Path) -> None:
    """delete_run serializes with save_token_internals via _run_lock, and a late save writes nothing back."""
    from difflens.schemas import TokenInternals

    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_del_xray", fingerprint="fp_del_xray")
    store.save_run(bundle)

    ti = TokenInternals(
        token_ref="p1.b.t0",
        prompt_id="p1",
        side="b",
        token_pos=0,
        token_a_id=1,
        token_a_text="a",
        token_b_id=2,
        token_b_text="b",
    )

    # 1. Hold _run_lock to prove delete_run waits for it before removing the run
    entered = threading.Event()
    release = threading.Event()
    deleted_done = threading.Event()

    def _holder() -> None:
        with store._run_lock("run_del_xray"):
            entered.set()
            release.wait(timeout=5)

    def _deleter() -> None:
        entered.wait(timeout=5)
        assert store.delete_run("run_del_xray") is True
        deleted_done.set()

    t1 = threading.Thread(target=_holder)
    t2 = threading.Thread(target=_deleter)
    t1.start()
    t2.start()
    assert entered.wait(timeout=5)
    assert not deleted_done.wait(timeout=0.1)  # delete_run is blocked by _run_lock
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert deleted_done.is_set()
    assert not store.run_dir("run_del_xray").exists()

    # 2. A late save_token_internals after delete_run is a clean no-op and recreates zero files
    assert store.save_token_internals("run_del_xray", "p1", "p1.b.t0", ti) is False
    assert not store.run_dir("run_del_xray").exists()
    assert "run_del_xray" not in store._read_index()["runs"]


def test_browse_local_config_size_limit_and_single_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """browse_remote_dir caps config.json size, supports inspect_config=False, and browse_folder reads once."""
    import difflens.model_catalog as catalog_mod
    from difflens.remote.ssh import MAX_BROWSE_CONFIG_BYTES

    assert MAX_BROWSE_CONFIG_BYTES == catalog_mod.MAX_JSON_BYTES

    # 1) Valid ML checkpoint
    ml_dir = tmp_path / "llama-ckpt"
    ml_dir.mkdir()
    (ml_dir / "config.json").write_text('{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
    (ml_dir / "model.safetensors").write_bytes(b"weights")

    # 2) Non-ML config.json
    app_dir = tmp_path / "node-app"
    app_dir.mkdir()
    (app_dir / "config.json").write_text('{"port": 3000}', encoding="utf-8")

    # 3) Oversized config.json (exceeds a small test cap)
    huge_dir = tmp_path / "huge-cfg"
    huge_dir.mkdir()
    (huge_dir / "config.json").write_text('{"model_type": "llama", "pad": "' + "x" * 2048 + '"}', encoding="utf-8")

    read_paths: list[Path] = []
    orig_read_text = Path.read_text

    def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "config.json":
            read_paths.append(self)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)

    # browse_remote_dir enforces max_config_bytes without reading oversized files
    entries = browse_remote_dir(None, str(tmp_path), max_config_bytes=1024)
    by_name = {e["name"]: e for e in entries}
    assert by_name["llama-ckpt"]["is_checkpoint"] is True
    assert by_name["llama-ckpt"]["has_config"] is True
    assert by_name["node-app"]["is_checkpoint"] is False
    assert by_name["node-app"]["has_config"] is False
    assert by_name["huge-cfg"]["is_checkpoint"] is False
    assert by_name["huge-cfg"]["has_config"] is False
    assert (huge_dir / "config.json").resolve() not in [p.resolve() for p in read_paths]

    # inspect_config=False reads zero config.json files
    read_paths.clear()
    raw_entries = browse_remote_dir(None, str(tmp_path), inspect_config=False)
    assert read_paths == []
    assert {e["name"] for e in raw_entries if e["has_config"]} == {"llama-ckpt", "node-app", "huge-cfg"}

    # model_catalog.browse_folder reads each child's config.json at most once and respects MAX_JSON_BYTES
    read_paths.clear()
    monkeypatch.setattr(catalog_mod, "MAX_JSON_BYTES", 1024)
    listing = catalog_mod.browse_folder("local", str(tmp_path))
    by_name = {e["name"]: e for e in listing["entries"]}
    assert by_name["llama-ckpt"]["is_checkpoint"] is True
    assert by_name["llama-ckpt"]["has_config"] is True
    assert by_name["llama-ckpt"]["model_type"] == "llama"
    assert by_name["llama-ckpt"]["state"] == "ready"
    assert by_name["node-app"]["is_checkpoint"] is False
    assert by_name["node-app"]["has_config"] is False
    assert by_name["huge-cfg"]["is_checkpoint"] is True
    assert by_name["huge-cfg"]["has_config"] is False
    assert by_name["huge-cfg"]["state"] == "bad_config"
    resolved_reads = [p.resolve() for p in read_paths]
    assert resolved_reads.count((ml_dir / "config.json").resolve()) == 1
    assert resolved_reads.count((app_dir / "config.json").resolve()) == 1
    assert resolved_reads.count((huge_dir / "config.json").resolve()) == 0


def test_bundle_summary_includes_error_code_and_preserves_legacy_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_bundle_summary stores error_code for failed runs; old index rows without it are not refilled."""
    from difflens.schemas import StructuredError

    store = RunStore(home=tmp_path / "store")
    ok_bundle = _make_sample_bundle(run_id="run_ok_ec", fingerprint="fp_ok_ec")
    store.save_run(ok_bundle)

    failed_bundle = _make_sample_bundle(run_id="run_fail_ec", fingerprint="fp_fail_ec")
    failed_bundle.status = "failed"
    failed_bundle.error = StructuredError(error_code="MODEL_NOT_FOUND", message="Model not found")
    store.save_run(failed_bundle)

    summaries = {s["run_id"]: s for s in store.list_run_summaries()}
    assert summaries["run_ok_ec"]["error_code"] is None
    assert summaries["run_fail_ec"]["error_code"] == "MODEL_NOT_FOUND"

    # Simulate an older index.json row without "error_code" and ensure list_run_summaries does not refill it
    index = store._read_index()
    index["runs"]["run_fail_ec"].pop("error_code")
    store._write_index(index)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("list_run_summaries should not load run.json to refill missing error_code")

    monkeypatch.setattr(store, "load_run", _boom)
    legacy_summaries = {s["run_id"]: s for s in store.list_run_summaries()}
    assert "error_code" not in legacy_summaries["run_fail_ec"]
    assert "error_code" not in store._read_index()["runs"]["run_fail_ec"]


def test_model_load_failure_records_side_in_error_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model/tokenizer load failures tag side 'a' or 'b' and surface it in error.details['side']."""
    import difflens.engine.loader as loader_mod
    from difflens.errors import classify_exception
    from difflens.engine.loader import ModelHandle, load_model_pair
    from difflens.jobs import execute_job
    from difflens.specs import classify_model_load_error, exception_load_side

    ref_a = ModelRef(raw="org/model-a", kind="hf_hub", path="org/model-a")
    ref_b = ModelRef(raw="org/model-b", kind="hf_hub", path="org/model-b")

    # 1) Tokenizer failure on side B -> tagged "b" and classified with details["side"] == "b"
    def _tok_fail_b(ref: ModelRef, **kwargs: Any) -> Any:
        if ref.path == "org/model-b":
            raise OSError("404 Client Error: Repository Not Found for url: org/model-b")
        return object()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(loader_mod, "load_tokenizer", _tok_fail_b)
    with pytest.raises(OSError) as exc_info:
        load_model_pair(ref_a, ref_b, device="cpu", dtype="fp32", eager=False)
    assert exception_load_side(exc_info.value) == "b"
    err = classify_model_load_error(exc_info.value)
    assert err is not None
    assert err.error_code == "MODEL_NOT_FOUND"
    assert err.details["side"] == "b"
    cli_err, _ = classify_exception(exc_info.value)
    assert cli_err.details["side"] == "b"

    # 2) Dual weight load OOM on side A -> tagged "a", surfaces in CLI and execute_job
    monkeypatch.setattr(loader_mod, "load_tokenizer", lambda ref, **kwargs: object())

    def _model_fail_a(ref: ModelRef, **kwargs: Any) -> Any:
        if ref.path == "org/model-a":
            raise MemoryError("CUDA out of memory while loading weights")
        return object()

    monkeypatch.setattr(loader_mod, "_load_single_model", _model_fail_a)
    with pytest.raises(MemoryError) as oom_info:
        load_model_pair(ref_a, ref_b, device="cpu", dtype="fp32", eager=True)
    assert exception_load_side(oom_info.value) == "a"
    oom_cli, _ = classify_exception(oom_info.value)
    assert oom_cli.error_code == "OUT_OF_MEMORY"
    assert oom_cli.details["side"] == "a"

    # 3) Sequential load failure on side B -> tagged "b"
    def _model_fail_b_runtime(ref: ModelRef, **kwargs: Any) -> Any:
        if ref.path == "org/model-b":
            raise RuntimeError("corrupt weight tensor")
        return object()

    monkeypatch.setattr(loader_mod, "_load_single_model", _model_fail_b_runtime)
    seq_handle = load_model_pair(ref_a, ref_b, device="cpu", dtype="fp32", sequential=True, eager=False)
    with pytest.raises(RuntimeError) as seq_info:
        seq_handle._ensure_sequential_side("b")
    assert exception_load_side(seq_info.value) == "b"

    # 4) Shared LoRA base (lora_vs_lora) leaves side unset because the base is shared by both A and B
    monkeypatch.setattr(
        loader_mod,
        "_from_pretrained_causal_lm",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("401 Client Error: Gated repo for shared-base")),
    )
    shared_handle = ModelHandle(
        ref_a=ref_a,
        ref_b=ref_b,
        strategy="lora_hot_swap",
        device=loader_mod.resolve_device(device="cpu"),
        dtype=loader_mod.resolve_dtype(dtype="fp32", device=loader_mod.resolve_device(device="cpu")),
        lora_mode="lora_vs_lora",
        shared_base_source="org/shared-base",
    )
    with pytest.raises(OSError) as shared_info:
        shared_handle.load_initial()
    assert exception_load_side(shared_info.value) is None
    shared_err = classify_model_load_error(shared_info.value)
    assert shared_err is not None
    assert shared_err.error_code == "MODEL_ACCESS_DENIED"
    assert "side" not in shared_err.details

    # 5) End-to-end execute_job persists error.details["side"] in run.json when model B fails to load
    store = RunStore(home=tmp_path / "job_store")
    bundle = _make_sample_bundle(run_id="run_side_b_err", fingerprint="fp_side_b_err")
    bundle.status = "queued"
    bundle.model_a = ref_a
    bundle.model_b = ref_b
    store.save_run(bundle)
    params_path = store.run_dir("run_side_b_err") / "job_params.json"
    params_path.write_text(
        json.dumps(
            {
                "model_a": ref_a.model_dump(mode="json"),
                "model_b": ref_b.model_dump(mode="json"),
                "prompts": [{"id": "p1", "prompt": "hi"}],
                "sampling": {"mode": "greedy", "k": 1, "max_new_tokens": 4},
                "dtype": "fp32",
                "skip_preflight": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(loader_mod, "load_tokenizer", _tok_fail_b)
    monkeypatch.setattr("difflens.jobs.acquire_lease", lambda **kwargs: None)
    monkeypatch.setattr("difflens.jobs.release_lease", lambda lease: None)
    failed_bundle = execute_job("run_side_b_err", home=store.home)
    assert failed_bundle.status == "failed"
    assert failed_bundle.error is not None
    assert failed_bundle.error.error_code == "MODEL_NOT_FOUND"
    assert failed_bundle.error.details["side"] == "b"
    assert store.list_run_summaries()[0]["error_code"] == "MODEL_NOT_FOUND"


def test_spawned_worker_processes_are_reaped_without_zombies(tmp_path: Path) -> None:
    """Finished and cancelled worker subprocesses are reaped automatically without leaving zombies."""
    import difflens.jobs as jobs_mod
    from difflens.jobs import _register_spawned_proc, cancel_job

    def _is_zombie_or_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    # 1) Normal exit (even when nobody polls get_job_status after exit)
    proc_done = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.05)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    _register_spawned_proc("run_reap_done", proc_done)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and ("run_reap_done" in jobs_mod._SPAWNED_PROCS or _is_zombie_or_alive(proc_done.pid)):
        time.sleep(0.02)
    assert "run_reap_done" not in jobs_mod._SPAWNED_PROCS
    assert proc_done.returncode == 0
    assert not _is_zombie_or_alive(proc_done.pid)

    # 2) Cancelled long-running worker (SIGTERM -> exits shortly after cancel_job returns)
    store = RunStore(home=tmp_path / "store")
    bundle = _make_sample_bundle(run_id="run_reap_cancel", fingerprint="fp_reap_cancel")
    bundle.status = "running"
    proc_cancel = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    _register_spawned_proc("run_reap_cancel", proc_cancel)
    bundle.worker_pid = proc_cancel.pid
    store.save_run(bundle)

    assert cancel_job("run_reap_cancel", store=store) is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and ("run_reap_cancel" in jobs_mod._SPAWNED_PROCS or _is_zombie_or_alive(proc_cancel.pid)):
        time.sleep(0.02)
    assert "run_reap_cancel" not in jobs_mod._SPAWNED_PROCS
    assert proc_cancel.returncode is not None
    assert not _is_zombie_or_alive(proc_cancel.pid)


def test_remote_doctor_finds_uv_tool_python_with_precedence(tmp_path: Path) -> None:
    """_REMOTE_DOCTOR_SCRIPT finds uv tool installs (UV_TOOL_DIR > XDG_DATA_HOME > ~/.local/share) after ~/.venv and ~/venv."""
    from difflens.remote.ssh import _REMOTE_DOCTOR_SCRIPT

    def _make_fake_python(path: Path, tag: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "python_path": tag,
                "python_version": "3.12.0",
                "packages": {"torch": "2.5.0", "transformers": "4.48.0", "peft": "0.14.0", "difflens": "0.1.0"},
            }
        )
        path.write_text(f"#!/bin/sh\nprintf '%s\\n' '{payload}'\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def _run_doctor(fake_home: Path, extra_env: dict[str, str]) -> dict[str, Any]:
        env = {
            "HOME": str(fake_home),
            "PATH": "/usr/bin:/bin",
        }
        env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", _REMOTE_DOCTOR_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # 1) Default ~/.local/share/uv/tools/difflens/bin/python
    home_default = tmp_path / "home_default"
    _make_fake_python(
        home_default / ".local" / "share" / "uv" / "tools" / "difflens" / "bin" / "python",
        "uv_default",
    )
    assert _run_doctor(home_default, {})["python_path"] == "uv_default"

    # 2) $XDG_DATA_HOME/uv/tools/difflens/bin/python takes precedence over ~/.local/share
    xdg_dir = tmp_path / "xdg_data"
    _make_fake_python(xdg_dir / "uv" / "tools" / "difflens" / "bin" / "python", "uv_xdg")
    assert _run_doctor(home_default, {"XDG_DATA_HOME": str(xdg_dir)})["python_path"] == "uv_xdg"

    # 3) $UV_TOOL_DIR/difflens/bin/python takes precedence over XDG_DATA_HOME and ~/.local/share
    uv_dir = tmp_path / "custom_uv_tools"
    _make_fake_python(uv_dir / "difflens" / "bin" / "python", "uv_tool_dir")
    assert _run_doctor(home_default, {"UV_TOOL_DIR": str(uv_dir), "XDG_DATA_HOME": str(xdg_dir)})["python_path"] == "uv_tool_dir"

    # 4) ~/venv and ~/.venv take precedence over uv tool python
    _make_fake_python(home_default / "venv" / "bin" / "python", "home_venv")
    assert _run_doctor(home_default, {"UV_TOOL_DIR": str(uv_dir)})["python_path"] == "home_venv"
    _make_fake_python(home_default / ".venv" / "bin" / "python", "home_dot_venv")
    assert _run_doctor(home_default, {"UV_TOOL_DIR": str(uv_dir)})["python_path"] == "home_dot_venv"


def test_model_catalog_finds_the_same_cache_as_huggingface_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from difflens.model_catalog import _hub_dir

    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _hub_dir() == tmp_path / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _hub_dir() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", "$HOME/hf")
    assert _hub_dir() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", "~/hub")
    assert _hub_dir() == tmp_path / "hub"
