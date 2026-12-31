"""Unit tests for async/sync job execution, remote worker payload, and model load error classification."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from difflens import jobs as jobs_mod
from difflens.jobs import (
    _coerce_prompts_source_and_config,
    _compute_job_fingerprint,
    cancel_job,
    execute_job,
    get_job_status,
    start_async_diff_job,
)
from difflens.remote.leases import (
    list_active_leases,
)
from difflens.remote.worker import _coerce_local_model_ref, run_worker_payload
from difflens.schemas import (
    CheckpointInspectInfo,
    CheckSpec,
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
from difflens.storage import RunStore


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


class _IdleProc:
    pid = 345678

    def poll(self) -> int | None:
        return None


def test_from_run_keeps_models_dtype_and_sampling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeat run with other settings gives a wrong result with no message."""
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
    """The run stayed "running" with no PID and blocked every identical request."""
    store = RunStore(home=tmp_path / "store")
    params = {"model_a": "/tmp/a", "model_b": "/tmp/b", "prompts": [{"id": "p1", "prompt": "hi"}]}

    def _no_process(*_a: Any, **_kw: Any) -> Any:
        raise OSError("Too many open files")

    with monkeypatch.context() as m:
        m.setattr(jobs_mod.subprocess, "Popen", _no_process)
        with pytest.raises(OSError, match="Too many open files"):
            start_async_diff_job(params, store=store)

    [failed_summary] = store.list_run_summaries()
    failed = store.load_run(failed_summary["run_id"])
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
    """The second identical request for a Hub pair must return the finished run."""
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


def test_model_load_failure_records_side_in_error_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model/tokenizer load failures tag side 'a' or 'b' and surface it in error.details['side']."""
    import difflens.engine.loader as loader_mod
    from difflens.engine.loader import ModelHandle, load_model_pair
    from difflens.errors import classify_exception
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
