"""Unit tests for SSH config, hosts.toml, remote probes, browse, doctor, and remote diff transport."""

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

import pytest

from difflens.remote.hosts_config import (
    get_host_config,
    list_ssh_hosts,
    save_host_config,
)
from difflens.remote.ssh import (
    RemoteWorkerError,
    browse_remote_dir,
    doctor_host,
    probe_remote_checkpoint,
    probe_remote_gpus,
    run_remote_diff_job,
    run_ssh_command,
)
from difflens.schemas import (
    GpuInfo,
    ModelRef,
    PromptDiffResult,
    RunBundle,
    RunProgress,
)
from difflens.specs import fingerprint_local_checkpoint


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
    """One latin-1 byte on stderr stopped the reader, so the full pipe blocked the worker forever."""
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
    """A failed callback (for example a full disk) must not leave `ssh` running."""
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


def test_remote_scripts_parse_on_python_36() -> None:
    """All inline SSH scripts must parse on Python 3.6 (system python3 on older Linux hosts)."""
    import ast

    from difflens.remote import scripts as scripts_mod

    scripts = [(name, val) for name, val in vars(scripts_mod).items() if name.endswith("_SCRIPT") and isinstance(val, str)]
    assert len(scripts) >= 3
    for name, src in scripts:
        ast.parse(src, filename=name, feature_version=(3, 6))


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


def test_remote_doctor_finds_uv_tool_python_with_precedence(tmp_path: Path) -> None:
    """_REMOTE_DOCTOR_SCRIPT finds uv tool installs (UV_TOOL_DIR > XDG_DATA_HOME > ~/.local/share) after ~/.venv and ~/venv."""
    from difflens.remote.scripts import _REMOTE_DOCTOR_SCRIPT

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
