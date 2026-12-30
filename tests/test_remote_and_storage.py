"""Tests for SSH remote transport, GPU leases, offline-first RunStore, and async job runner."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from difflens.jobs import (
    _coerce_prompts_and_source,
    _compute_job_fingerprint,
    cancel_job,
    execute_job,
    get_job_status,
    start_async_diff_job,
)
from difflens.remote.leases import (
    LeaseConflictError,
    _pid_is_alive,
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
    CheckSpec,
    CheckpointInspectInfo,
    ExecutionPlan,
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
    fake_stdout = (
        "0, NVIDIA H100 80GB HBM3, 81559, 75000, 6559\n"
        "1, NVIDIA H100 80GB HBM3, 81559, 80000, 1559\n"
    )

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


def test_probe_remote_checkpoint_executes_inline_probe_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    events_jsonl = "\n".join(
        [
            "Welcome to Ubuntu SSH banner (non-JSON ignored)",
            json.dumps(
                {
                    "event": "progress",
                    "progress": RunProgress(stage="running", message="1/1", completed_prompts=0, total_prompts=1).model_dump(),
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
    ) + "\n"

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
    err_jsonl = json.dumps(
        {
            "event": "error",
            "message": "GPU lease conflict",
            "error": {"error_code": "GPU_LEASE_CONFLICT", "message": "GPU lease conflict"},
        }
    ) + "\n"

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


def test_ssh_option_injection_rejected_and_double_dash_in_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_run_remote_diff_job_large_stderr_does_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_remote_probe_truncated_safetensors_and_merged_zero_to_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_jobs_empty_prompts_from_run_force_and_thresholds_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(home=tmp_path / "store")

    # 1. Explicit empty prompts=[] must NOT fall back to the 15-prompt smoke pack
    prompts_empty, src_empty = _coerce_prompts_and_source({"prompts": []}, store=store)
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

    rebuilt, rebuilt_src = _coerce_prompts_and_source(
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


def test_jobs_yaml_suite_merges_config_and_execute_adopts_preflight_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        def __init__(self, ref_a: ModelRef, ref_b: ModelRef, gpu_index: int | None = None, sequential: bool = False, **kwargs: Any) -> None:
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


def test_doctor_host_returns_ok_false_when_required_packages_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
