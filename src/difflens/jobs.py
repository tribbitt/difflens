"""Detached async diff job runner so agents (--async --json) and the GUI never block or time out."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from difflens.checks import load_config, load_suite
from difflens.errors import is_out_of_memory
from difflens.measures import resolve_run_measures
from difflens.remote.leases import (
    Lease,
    LeaseConflictError,
    _pid_is_alive,
    acquire_lease,
    release_lease,
    resolve_gpu_lease_key,
)
from difflens.remote.ssh import RemoteWorkerError, probe_remote_checkpoint, run_remote_diff_job
from difflens.remote.worker import _invoke_diff_engine
from difflens.schemas import (
    CoverageSummary,
    DiffLensConfig,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RemedyOption,
    RunBundle,
    RunProgress,
    SamplingConfig,
    StructuredError,
    ThresholdConfig,
    utcnow_iso,
)
from difflens.specs import (
    absolute_if_local_dir,
    classify_model_load_error,
    compute_run_fingerprint,
    exception_load_side,
    fingerprint_model_ref,
    parse_model_ref,
    validate_same_host,
)
from difflens.storage import RunStore, _atomic_write_json, get_store

# Track detached worker Popen handles spawned by this process so get_job_status
# and daemon reaper threads reap exited children immediately without leaving zombies.
_SPAWNED_PROCS: dict[str, subprocess.Popen[Any]] = {}
_SPAWNED_PROCS_LOCK = threading.Lock()


def _register_spawned_proc(run_id: str, proc: subprocess.Popen[Any]) -> None:
    """Track a spawned worker and reap it on a daemon waiter thread as soon as it exits."""
    with _SPAWNED_PROCS_LOCK:
        _SPAWNED_PROCS[run_id] = proc

    def _reaper() -> None:
        try:
            proc.wait()
        except Exception:
            pass
        finally:
            with _SPAWNED_PROCS_LOCK:
                if _SPAWNED_PROCS.get(run_id) is proc:
                    _SPAWNED_PROCS.pop(run_id, None)

    threading.Thread(target=_reaper, name=f"difflens-reap-{run_id}", daemon=True).start()


def _reap_finished_procs() -> None:
    """Poll and drop any already-exited entries in `_SPAWNED_PROCS` (e.g. if injected directly)."""
    with _SPAWNED_PROCS_LOCK:
        items = list(_SPAWNED_PROCS.items())
    for rid, proc in items:
        try:
            if proc.poll() is not None:
                with _SPAWNED_PROCS_LOCK:
                    if _SPAWNED_PROCS.get(rid) is proc:
                        _SPAWNED_PROCS.pop(rid, None)
        except Exception:
            continue


def _coerce_model_ref(raw: Any, base_model: str | None = None) -> ModelRef:
    if isinstance(raw, ModelRef):
        return raw
    if isinstance(raw, dict):
        return ModelRef.model_validate(raw)
    return parse_model_ref(str(raw), base_model=base_model)


# Run metadata holds the torch name of the dtype once the engine has finished
_DTYPE_SHORT_NAMES = {
    "torch.bfloat16": "bf16",
    "torch.float16": "fp16",
    "torch.float32": "fp32",
}


def _portable_ref(ref: ModelRef, base_model: str | None = None) -> ModelRef:
    """Copy a stored ModelRef so it means the same model from any working directory."""
    updates: dict[str, Any] = {}
    if ref.kind == "local":
        updates["raw"] = ref.path
    if base_model:
        updates["base_model"] = base_model if ref.kind == "ssh" else absolute_if_local_dir(base_model)
    return ref.model_copy(update=updates)


def apply_from_run_settings(params: dict[str, Any], prev: RunBundle) -> dict[str, Any]:
    """Fill each job setting that `params` leaves out (or sets to None) from an earlier run.

    A model given as the same text as in the earlier run gets the earlier run's reference, so a relative
    path still means the same checkpoint and a LoRA keeps the base model it was compared on.
    """
    merged = dict(params)
    if prev.mode != "gpu_diff":
        return merged
    for side, ref in (("a", prev.model_a), ("b", prev.model_b)):
        key = f"model_{side}"
        matches = (None, ref.raw, ref.path) if ref.kind == "local" else (None, ref.raw)
        if merged.get(key) in matches:
            base = params.get(f"base_model_{side}") or params.get("base_model")
            merged[key] = _portable_ref(ref, base_model=base)
    if merged.get("dtype") is None:
        prev_dtype = prev.metadata.get("dtype")
        if prev_dtype:
            merged["dtype"] = _DTYPE_SHORT_NAMES.get(str(prev_dtype), str(prev_dtype))
    for key, value in (("sampling", prev.sampling), ("thresholds", prev.thresholds)):
        given = merged.get(key)
        if given is None or isinstance(given, dict):
            merged[key] = {**value.model_dump(), **{k: v for k, v in (given or {}).items() if v is not None}}
    return merged


def _coerce_prompts_source_and_config(
    params: dict[str, Any],
    store: RunStore | None = None,
) -> tuple[list[PromptItem], str, DiffLensConfig | None]:
    if "prompts" in params and params["prompts"] is not None:
        raw_prompts = params["prompts"]
        prompts: list[PromptItem] = []
        for idx, item in enumerate(raw_prompts, start=1):
            if isinstance(item, PromptItem):
                prompts.append(item)
            elif isinstance(item, dict):
                prompts.append(PromptItem.model_validate(item))
            else:
                prompts.append(PromptItem(id=f"p{idx}", prompt=str(item)))
        source = str(params.get("suite_source") or params.get("suite") or "inline")
        return prompts, source, None

    from_run = params.get("from_run")
    if from_run and store is not None:
        prev = store.load_run(str(from_run))
        only_reg = bool(params.get("only_regressions", False))
        selected = [p for p in prev.prompts if (not only_reg or p.check_delta == "pass->fail")]
        prompts = [
            p.original_prompt.model_copy(deep=True)
            if p.original_prompt is not None
            else PromptItem(
                id=p.prompt_id,
                prompt=p.prompt_text,
                tag=p.tag,
                category=p.category,
            )
            for p in selected
        ]
        label = f"from_run:{from_run}" + (" (regressions)" if only_reg else "")
        return prompts, str(params.get("suite_source") or label), None

    suite_path = params.get("suite")
    prompts, cfg, source = load_suite(suite_path)
    return prompts, str(params.get("suite_source") or source), cfg


def _merge_sampling_config(raw: Any, suite_cfg: DiffLensConfig | None) -> SamplingConfig:
    if isinstance(raw, SamplingConfig):
        return raw
    base = suite_cfg.sampling.model_dump() if suite_cfg is not None else {}
    if isinstance(raw, dict):
        merged = {**base, **{k: v for k, v in raw.items() if v is not None}}
    else:
        merged = base
    return SamplingConfig.model_validate(merged)


def _merge_threshold_config(raw: Any, suite_cfg: DiffLensConfig | None) -> ThresholdConfig:
    if isinstance(raw, ThresholdConfig):
        return raw
    base = suite_cfg.thresholds.model_dump() if suite_cfg is not None else {}
    if isinstance(raw, dict):
        merged = {**base, **{k: v for k, v in raw.items() if v is not None}}
    else:
        merged = base
    return ThresholdConfig.model_validate(merged)


def _quick_ref_fingerprint(ref: ModelRef, *, dtype: str = "bf16") -> tuple[str, bool]:
    """Return `(fingerprint, cacheable)` for a model reference.

    For SSH checkpoints without precomputed fingerprints, probes the remote host
    for the real content fingerprint; if probing fails, returns a unique non-cacheable
    fallback so stale runs are never erroneously reused by `host:path` alone.
    """
    if ref.kind == "ssh":
        if ref.host:
            try:
                info = probe_remote_checkpoint(ref.host, ref, dtype=dtype, timeout=15)
                if info.fingerprint:
                    return info.fingerprint, True
            except Exception:
                pass
        return f"ssh_unprobed:{ref.host or ''}:{ref.path}:{uuid.uuid4().hex[:8]}", False
    return fingerprint_model_ref(ref), True


def _compute_job_fingerprint(
    params: dict[str, Any],
    ref_a: ModelRef,
    ref_b: ModelRef,
    prompts: list[PromptItem],
    sampling: SamplingConfig,
    thresholds: ThresholdConfig | None = None,
    *,
    fp_a_override: str | None = None,
    fp_b_override: str | None = None,
    ignore_explicit: bool = False,
) -> str:
    if not ignore_explicit:
        explicit = params.get("fingerprint")
        if explicit:
            return str(explicit)

    dtype = str(params.get("dtype") or "bf16")
    if fp_a_override:
        fp_a = str(fp_a_override)
    elif params.get("fp_a"):
        fp_a = str(params["fp_a"])
    else:
        fp_a, _ = _quick_ref_fingerprint(ref_a, dtype=dtype)

    if fp_b_override:
        fp_b = str(fp_b_override)
    elif params.get("fp_b"):
        fp_b = str(params["fp_b"])
    else:
        fp_b, _ = _quick_ref_fingerprint(ref_b, dtype=dtype)

    eff_thresholds = thresholds if thresholds is not None else ThresholdConfig.model_validate(params.get("thresholds") or {})
    prompts_payload = [p.model_dump(mode="json") for p in prompts]
    extra: dict[str, Any] = {
        "sequential": bool(params.get("sequential", False)),
        "top_n_internals": int(params.get("top_n_internals", 5)),
        "trust_remote_code": bool(params.get("trust_remote_code", False)),
        "base_model": params.get("base_model"),
        "base_model_a": ref_a.base_model,
        "base_model_b": ref_b.base_model,
        "thresholds": eff_thresholds.model_dump(mode="json"),
    }
    # Only include non-default v2 flags so default v1 fingerprints stay bit-identical.
    if not bool(params.get("bidirectional", True)):
        extra["bidirectional"] = False
    if bool(params.get("parity_mode", False)):
        extra["parity_mode"] = True
    return compute_run_fingerprint(
        fp_a=fp_a,
        fp_b=fp_b,
        prompts_payload=prompts_payload,
        sampling=sampling.model_dump(mode="json"),
        dtype=dtype,
        extra=extra,
    )


def _load_suite_config_if_yaml(suite_arg: Any) -> DiffLensConfig | None:
    if not suite_arg:
        return None
    p = Path(str(suite_arg)).expanduser()
    if p.suffix in {".yaml", ".yml"} and p.is_file():
        return load_config(p)
    return None


def start_async_diff_job(params: dict[str, Any], store: RunStore | None = None) -> RunBundle:
    """Enqueue and start a detached diff job, returning the initial (or cached idempotent) RunBundle immediately."""
    active_store = store or get_store(params.get("home"))
    prev_bundle: RunBundle | None = None
    if params.get("from_run"):
        prev_bundle = active_store.load_run(str(params["from_run"]))
        params = apply_from_run_settings(params, prev_bundle)

    ref_a = _coerce_model_ref(params["model_a"], base_model=params.get("base_model_a") or params.get("base_model"))
    ref_b = _coerce_model_ref(params["model_b"], base_model=params.get("base_model_b") or params.get("base_model"))
    prompts, suite_source, suite_cfg = _coerce_prompts_source_and_config(params, store=active_store)
    effective_suite_cfg = suite_cfg if suite_cfg is not None else _load_suite_config_if_yaml(params.get("suite"))
    resolved_measures = resolve_run_measures(
        explicit=params.get("measures"),
        suite_cfg=effective_suite_cfg,
        prev_bundle=prev_bundle,
    )

    sampling = _merge_sampling_config(params.get("sampling"), suite_cfg)
    thresholds = _merge_threshold_config(params.get("thresholds"), suite_cfg)

    fingerprint = _compute_job_fingerprint(params, ref_a, ref_b, prompts, sampling, thresholds=thresholds)

    if not params.get("force", False):
        existing = active_store.find_by_fingerprint(fingerprint)
        if existing is not None:
            reuse_id: str | None = None
            if existing.status == "completed":
                reuse_id = existing.run_id
            elif existing.status in {"running", "queued"}:
                status_info = get_job_status(existing.run_id, store=active_store)
                if status_info["status"] in {"running", "queued", "completed"}:
                    reuse_id = existing.run_id
            if reuse_id is not None:
                if resolved_measures:
                    reused, conflicts = active_store.attach_measures_on_reuse(reuse_id, resolved_measures)
                    if conflicts:
                        reused.metadata = {**reused.metadata, "measure_conflicts": conflicts}
                    return reused
                return active_store.load_run(reuse_id)

    run_id = str(params.get("run_id") or active_store.generate_run_id())
    bundle = RunBundle(
        run_id=run_id,
        fingerprint=fingerprint,
        status="running",
        progress=RunProgress(
            stage="queued",
            message="Queued detached diff job",
            completed_prompts=0,
            total_prompts=len(prompts),
        ),
        model_a=ref_a,
        model_b=ref_b,
        sampling=sampling,
        thresholds=thresholds,
        measures=resolved_measures,
        metadata={
            "dtype": str(params.get("dtype") or "bf16"),
            "gpu_index": params.get("gpu_index"),
            "sequential": bool(params.get("sequential", False)),
            "trust_remote_code": bool(params.get("trust_remote_code", False)),
            "suite_source": suite_source,
        },
    )
    active_store.save_run(bundle)

    rdir = active_store.run_dir(run_id)
    serialized_params: dict[str, Any] = {
        "run_id": run_id,
        "fingerprint": fingerprint,
        "model_a": ref_a.model_dump(mode="json"),
        "model_b": ref_b.model_dump(mode="json"),
        "prompts": [p.model_dump(mode="json") for p in prompts],
        "suite_source": suite_source,
        "sampling": sampling.model_dump(mode="json"),
        "thresholds": thresholds.model_dump(mode="json"),
        "base_model": params.get("base_model"),
        "dtype": str(params.get("dtype") or "bf16"),
        "gpu_index": params.get("gpu_index"),
        "sequential": bool(params.get("sequential", False)),
        "trust_remote_code": bool(params.get("trust_remote_code", False)),
        "top_n_internals": int(params.get("top_n_internals", 5)),
        "bidirectional": bool(params.get("bidirectional", True)),
        "parity_mode": bool(params.get("parity_mode", False)),
        "with_weights": bool(params.get("with_weights", False)),
        "skip_preflight": bool(params.get("skip_preflight", False)),
        "python_path": params.get("python_path"),
    }
    log_path = rdir / "worker.log"
    cmd = [
        sys.executable,
        "-m",
        "difflens.jobs",
        "--run-id",
        run_id,
        "--home",
        str(active_store.home),
    ]
    try:
        _atomic_write_json(rdir / "job_params.json", serialized_params)
        with log_path.open("ab") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                start_new_session=True,
                close_fds=True,
            )
    except Exception as exc:
        # Without this, the run has no PID to check: it stays "running" and blocks every identical request
        _mark_failed(
            active_store,
            bundle,
            StructuredError(
                error_code="WORKER_START_FAILED",
                message=f"Could not start the background worker: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__, "run_id": run_id},
            ),
        )
        raise

    _register_spawned_proc(run_id, proc)
    bundle.worker_pid = proc.pid
    active_store.save_run(bundle)
    return bundle


def get_job_status(run_id: str, store: RunStore | None = None) -> dict[str, Any]:
    """Return compact status for a job, detecting unexpected local worker termination."""
    active_store = store or get_store()

    # Reap any already-exited locally spawned child processes so zombies don't linger
    _reap_finished_procs()

    status_data = active_store.read_status(run_id)
    worker_pid = status_data.get("worker_pid")

    if status_data["status"] in {"running", "queued"} and worker_pid:
        if not _pid_is_alive(int(worker_pid)):
            # Re-read once in case the worker transitioned to terminal state right before exit
            status_data = active_store.read_status(run_id)
            if status_data["status"] in {"running", "queued"}:
                bundle = active_store.load_run(run_id)
                if bundle.status in {"running", "queued"}:
                    bundle.status = "failed"
                    bundle.progress = RunProgress(
                        stage="failed",
                        message="Background worker process exited unexpectedly",
                        completed_prompts=len(bundle.prompts),
                        total_prompts=bundle.progress.total_prompts,
                    )
                    bundle.error = StructuredError(
                        error_code="WORKER_EXITED_UNEXPECTEDLY",
                        message=f"Worker process (pid={bundle.worker_pid}) terminated before completing run '{run_id}'.",
                        recoverable=True,
                        details={"worker_pid": bundle.worker_pid, "run_id": run_id},
                    )
                    active_store.save_run(bundle)
                    status_data = active_store.read_status(run_id)

    return {
        "run_id": status_data["run_id"],
        "status": status_data["status"],
        "progress": status_data["progress"],
        "verdict": status_data["verdict"],
        "error": status_data["error"],
    }


def wait_for_job(
    run_id: str,
    timeout_sec: float = 300.0,
    poll_interval: float = 0.25,
    store: RunStore | None = None,
) -> RunBundle:
    """Poll a job until it reaches a terminal status (`completed`, `failed`, `cancelled`) or raises TimeoutError."""
    active_store = store or get_store()
    deadline = time.monotonic() + timeout_sec

    while True:
        status_info = get_job_status(run_id, store=active_store)
        if status_info["status"] in {"completed", "failed", "cancelled"}:
            return active_store.load_run(run_id)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Job '{run_id}' did not reach terminal state within {timeout_sec}s (last status: {status_info['status']})."
            )
        time.sleep(min(poll_interval, remaining))


def cancel_job(run_id: str, store: RunStore | None = None) -> bool:
    """Send SIGTERM to the detached worker if alive and mark the run as `cancelled`."""
    active_store = store or get_store()
    bundle = active_store.load_run(run_id)
    if bundle.status in {"completed", "failed", "cancelled"}:
        return False

    pid = bundle.worker_pid
    if pid and _pid_is_alive(pid):
        try:
            # Worker was launched with start_new_session=True, so pid is the process group leader;
            # signaling the group also terminates child processes (e.g. ssh remote workers).
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass

    _reap_finished_procs()

    bundle.status = "cancelled"
    if bundle.started_at:
        try:
            started_dt = datetime.fromisoformat(bundle.started_at.replace("Z", "+00:00"))
            if started_dt.tzinfo is None:
                started_dt = started_dt.replace(tzinfo=UTC)
            bundle.duration_sec = round(max(0.0, (datetime.now(UTC) - started_dt).total_seconds()), 2)
        except ValueError:
            pass
    bundle.progress = RunProgress(
        stage="cancelled",
        message="Job cancelled by user",
        completed_prompts=len(bundle.prompts),
        total_prompts=bundle.progress.total_prompts,
    )
    active_store.save_run(bundle)
    return True


def _run_preflight_if_available(
    ref_a: ModelRef,
    ref_b: ModelRef,
    params: dict[str, Any],
) -> PreflightReport | None:
    try:
        from difflens.preflight import run_preflight
    except ImportError:
        return None

    sig = inspect.signature(run_preflight)
    candidates: dict[str, Any] = {
        "model_a": ref_a,
        "model_b": ref_b,
        "ref_a": ref_a,
        "ref_b": ref_b,
        "base_model": params.get("base_model"),
        "dtype": str(params.get("dtype") or "bf16"),
        "gpu_index": params.get("gpu_index"),
        "sequential": bool(params.get("sequential", False)),
        "trust_remote_code": bool(params.get("trust_remote_code", False)),
    }
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_varkw:
        kwargs = {
            k: v
            for k, v in candidates.items()
            if k in {"model_a", "model_b", "dtype", "gpu_index", "sequential", "trust_remote_code"}
        }
    else:
        kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
        # Avoid passing both model_a/ref_a if only positional or one pair matches
        if "model_a" in kwargs and "ref_a" in kwargs:
            kwargs.pop("ref_a", None)
            kwargs.pop("ref_b", None)

    report = run_preflight(**kwargs)
    if isinstance(report, PreflightReport):
        return report
    return None


def _mark_failed(
    store: RunStore,
    bundle: RunBundle,
    error: StructuredError,
    preflight: PreflightReport | None = None,
    *,
    started_at: str | None = None,
    t_exec_start: float | None = None,
) -> RunBundle:
    bundle.status = "failed"
    if started_at is not None and bundle.started_at is None:
        bundle.started_at = started_at
    if t_exec_start is not None:
        bundle.duration_sec = round(max(0.0, time.monotonic() - t_exec_start), 2)
    if preflight is not None:
        bundle.preflight = preflight
    bundle.progress = RunProgress(
        stage="failed",
        message=error.message,
        completed_prompts=len(bundle.prompts),
        total_prompts=bundle.progress.total_prompts,
    )
    bundle.error = error
    store.save_run(bundle)
    return bundle


@dataclass
class _JobSpec:
    params: dict[str, Any]
    ref_a: ModelRef
    ref_b: ModelRef
    prompts: list[PromptItem]
    suite_source: str
    sampling: SamplingConfig
    thresholds: ThresholdConfig
    dtype: str
    gpu_index: int | None
    sequential: bool
    trust_remote_code: bool
    top_n_internals: int
    bidirectional: bool = True
    parity_mode: bool = False
    with_weights: bool = False


def _complete_empty_prompt_job(
    store: RunStore,
    bundle: RunBundle,
    spec: _JobSpec,
    *,
    started_at: str,
    t_exec_start: float,
) -> RunBundle:
    """Complete a run with 0 selected prompts without falling back to the smoke pack."""
    verdict = (
        "0 prompts matched selection (no regressions to drill down)"
        if "regressions" in spec.suite_source
        else "0 prompts matched selection (no prompts to evaluate)"
    )
    bundle.status = "completed"
    bundle.started_at = started_at
    bundle.duration_sec = round(max(0.0, time.monotonic() - t_exec_start), 2)
    bundle.prompts = []
    bundle.verdict = verdict
    bundle.coverage = CoverageSummary(
        total_prompts=0,
        suite_source=spec.suite_source,
        untested_note=f"Evaluated 0 prompts from {spec.suite_source}.",
    )
    bundle.progress = RunProgress(
        stage="completed",
        message=verdict,
        completed_prompts=0,
        total_prompts=0,
    )
    bundle.worker_pid = os.getpid()
    store.save_run(bundle)
    return store.score_rule_measures(bundle.run_id)


def _run_job_preflight_step(
    store: RunStore,
    run_id: str,
    bundle: RunBundle,
    spec: _JobSpec,
) -> tuple[RunBundle, PreflightReport | None, RunBundle | None]:
    """Run preflight checks, adopt execution-plan settings onto `spec`, and return any failure bundle."""
    store.update_progress(
        run_id,
        RunProgress(
            stage="preflight",
            message="Running preflight checks",
            completed_prompts=0,
            total_prompts=len(spec.prompts),
        ),
    )
    try:
        preflight_report = _run_preflight_if_available(spec.ref_a, spec.ref_b, spec.params)
    except Exception as exc:
        failed = _mark_failed(
            store,
            bundle,
            StructuredError(
                error_code="PREFLIGHT_ERROR",
                message=f"Preflight failed: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            ),
        )
        return bundle, None, failed

    if preflight_report is None:
        return bundle, None, None

    bundle = store.load_run(run_id)
    bundle.preflight = preflight_report

    pf_fp_a = preflight_report.model_a.fingerprint
    pf_fp_b = preflight_report.model_b.fingerprint
    if pf_fp_a or pf_fp_b:
        bundle.fingerprint = _compute_job_fingerprint(
            spec.params,
            spec.ref_a,
            spec.ref_b,
            spec.prompts,
            spec.sampling,
            thresholds=spec.thresholds,
            fp_a_override=pf_fp_a,
            fp_b_override=pf_fp_b,
            ignore_explicit=True,
        )

    plan = preflight_report.execution_plan
    if plan is not None:
        if spec.gpu_index is None and plan.gpu_index is not None:
            spec.gpu_index = plan.gpu_index
        if plan.strategy == "sequential":
            spec.sequential = True

    store.save_run(bundle)
    if preflight_report.vram_error is not None:
        failed = _mark_failed(store, bundle, preflight_report.vram_error, preflight=preflight_report)
        return bundle, preflight_report, failed
    if not preflight_report.ok or preflight_report.has_fatal:
        fatal_msgs = [f.message for f in preflight_report.findings if f.severity == "fatal"]
        failed = _mark_failed(
            store,
            bundle,
            StructuredError(
                error_code="PREFLIGHT_FAILED",
                message="; ".join(fatal_msgs) or "Preflight failed with fatal findings",
                recoverable=True,
                details={"findings": [f.model_dump(mode="json") for f in preflight_report.findings]},
            ),
            preflight=preflight_report,
        )
        return bundle, preflight_report, failed
    return bundle, preflight_report, None


def _run_remote_job_step(
    store: RunStore,
    run_id: str,
    bundle: RunBundle,
    exec_host: str,
    spec: _JobSpec,
) -> RunBundle:
    """Execute the diff job on a remote SSH host and stream progress into `store`."""
    store.update_progress(
        run_id,
        RunProgress(
            stage="loading",
            message=f"Launching remote worker on '{exec_host}'",
            completed_prompts=0,
            total_prompts=len(spec.prompts),
        ),
    )

    def _handle_remote_event(evt: dict[str, Any]) -> None:
        etype = evt.get("event")
        if etype == "progress" and isinstance(evt.get("progress"), dict):
            prog = RunProgress.model_validate(evt["progress"])
            store.update_progress(run_id, prog)
        elif etype == "prompt_done" and isinstance(evt.get("prompt_result"), dict):
            pres = PromptDiffResult.model_validate(evt["prompt_result"])
            raw_prog = evt.get("progress")
            if isinstance(raw_prog, dict):
                prog = RunProgress.model_validate(raw_prog)
            else:
                cur = store.load_run(run_id)
                prog = RunProgress(
                    stage="running",
                    message=f"Completed prompt {pres.prompt_id}",
                    completed_prompts=len(cur.prompts) + 1,
                    total_prompts=len(spec.prompts),
                )
            store.update_progress(run_id, prog, prompt_result=pres)

    worker_payload = {
        "run_id": run_id,
        "fingerprint": bundle.fingerprint,
        "model_a": spec.ref_a.model_dump(mode="json"),
        "model_b": spec.ref_b.model_dump(mode="json"),
        "prompts": [p.model_dump(mode="json") for p in spec.prompts],
        "sampling": spec.sampling.model_dump(mode="json"),
        "thresholds": spec.thresholds.model_dump(mode="json"),
        "dtype": spec.dtype,
        "gpu_index": spec.gpu_index,
        "sequential": spec.sequential,
        "trust_remote_code": spec.trust_remote_code,
        "top_n_internals": spec.top_n_internals,
        "suite_source": spec.suite_source,
        "bidirectional": spec.bidirectional,
        "parity_mode": spec.parity_mode,
    }
    return run_remote_diff_job(
        exec_host,
        worker_payload,
        on_event=_handle_remote_event,
        python_path=spec.params.get("python_path"),
    )


def _run_local_job_step(
    store: RunStore,
    run_id: str,
    bundle: RunBundle,
    spec: _JobSpec,
    preflight_report: PreflightReport | None,
) -> tuple[RunBundle | None, RunBundle | None]:
    """Acquire a local GPU lease, run `DiffEngine`, and return `(final_bundle, lease_error_bundle)`."""
    lease: Lease | None = None
    gpu_key = resolve_gpu_lease_key(spec.gpu_index)
    try:
        lease = acquire_lease(
            gpu_key=gpu_key,
            run_id=run_id,
            owner="local_job",
            lease_dir=store.home / "leases",
        )
    except LeaseConflictError as exc:
        conflict_bundle = _mark_failed(
            store,
            bundle,
            StructuredError(
                error_code="GPU_LEASE_CONFLICT",
                message=str(exc),
                recoverable=True,
                details={"gpu_key": exc.gpu_key, "holder": exc.holder},
                remedies=[
                    RemedyOption(
                        flag="POST /api/worker/unload",
                        preserves_measurement=True,
                        note="Unload any cached live GUI/API model holding the GPU lease",
                    ),
                    RemedyOption(
                        flag="--gpu <other_index>",
                        preserves_measurement=True,
                        note="Run on another free GPU if available",
                    ),
                ],
            ),
            preflight=preflight_report,
        )
        return None, conflict_bundle

    try:
        store.update_progress(
            run_id,
            RunProgress(
                stage="loading",
                message="Loading models locally",
                completed_prompts=0,
                total_prompts=len(spec.prompts),
            ),
        )
        from difflens.engine.diff_engine import DiffEngine

        def _on_progress(
            prog: RunProgress | dict[str, Any],
            pres: PromptDiffResult | dict[str, Any] | None = None,
        ) -> None:
            p = prog if isinstance(prog, RunProgress) else RunProgress.model_validate(prog)
            res = (
                None if pres is None else (pres if isinstance(pres, PromptDiffResult) else PromptDiffResult.model_validate(pres))
            )
            store.update_progress(run_id, p, prompt_result=res)

        def _on_prompt_done(
            pres: PromptDiffResult | dict[str, Any],
            prog: RunProgress | dict[str, Any] | None = None,
        ) -> None:
            res = pres if isinstance(pres, PromptDiffResult) else PromptDiffResult.model_validate(pres)
            if prog is not None:
                p = prog if isinstance(prog, RunProgress) else RunProgress.model_validate(prog)
            else:
                cur = store.load_run(run_id)
                p = RunProgress(
                    stage="running",
                    message=f"Completed prompt {res.prompt_id}",
                    completed_prompts=len(cur.prompts) + 1,
                    total_prompts=len(spec.prompts),
                )
            store.update_progress(run_id, p, prompt_result=res)

        final_bundle = _invoke_diff_engine(
            DiffEngine,
            model_a=spec.ref_a,
            model_b=spec.ref_b,
            prompts=spec.prompts,
            sampling=spec.sampling,
            thresholds=spec.thresholds,
            dtype=spec.dtype,
            gpu_index=spec.gpu_index,
            sequential=spec.sequential,
            trust_remote_code=spec.trust_remote_code,
            top_n_internals=spec.top_n_internals,
            run_id=run_id,
            suite_source=spec.suite_source,
            fingerprint=bundle.fingerprint,
            preflight=preflight_report,
            bidirectional=spec.bidirectional,
            parity_mode=spec.parity_mode,
            on_progress=_on_progress,
            on_prompt_done=_on_prompt_done,
        )
        return final_bundle, None
    finally:
        if lease is not None:
            release_lease(lease)


def _finalize_job_bundle(
    store: RunStore,
    run_id: str,
    bundle: RunBundle,
    final_bundle: RunBundle,
    spec: _JobSpec,
    *,
    preflight_report: PreflightReport | None,
    started_at: str,
    t_exec_start: float,
) -> RunBundle:
    """Attach run metadata, existing annotations, and final HF Hub fingerprints, then persist."""
    latest_anns = store.read_annotations(run_id)
    final_bundle.run_id = run_id
    if preflight_report is not None and "hf_hub" in {spec.ref_a.kind, spec.ref_b.kind}:
        # The first run downloads the model, so its commit is known only now. Later requests use it.
        bundle.fingerprint = _compute_job_fingerprint(
            spec.params,
            spec.ref_a,
            spec.ref_b,
            spec.prompts,
            spec.sampling,
            thresholds=spec.thresholds,
            fp_a_override=None if spec.ref_a.kind == "hf_hub" else preflight_report.model_a.fingerprint,
            fp_b_override=None if spec.ref_b.kind == "hf_hub" else preflight_report.model_b.fingerprint,
            ignore_explicit=True,
        )
    final_bundle.fingerprint = bundle.fingerprint
    final_bundle.model_a = spec.ref_a
    final_bundle.model_b = spec.ref_b
    if preflight_report is not None and final_bundle.preflight is None:
        final_bundle.preflight = preflight_report
    if latest_anns and not final_bundle.annotations:
        final_bundle.annotations = latest_anns
    final_bundle.started_at = started_at
    final_bundle.duration_sec = round(max(0.0, time.monotonic() - t_exec_start), 2)
    final_bundle.status = "completed"
    final_bundle.metadata = {
        **bundle.metadata,
        **(final_bundle.metadata or {}),
        "gpu_index": spec.gpu_index,
        "sequential": spec.sequential,
        "trust_remote_code": spec.trust_remote_code,
    }
    final_bundle.progress = RunProgress(
        stage="completed",
        message="Diff completed",
        completed_prompts=len(final_bundle.prompts),
        total_prompts=len(spec.prompts) or len(final_bundle.prompts),
    )
    final_bundle.worker_pid = os.getpid()
    if spec.with_weights and not final_bundle.has_weights_diff and spec.ref_a.kind == "local" and spec.ref_b.kind == "local":
        try:
            from difflens.weights import diff_weights

            final_bundle.weights_diff = diff_weights(spec.ref_a.path, spec.ref_b.path)
            final_bundle.has_weights_diff = True
        except Exception:
            pass
    store.save_run(final_bundle)
    return store.score_rule_measures(run_id)


def _classify_job_exception(exc: Exception) -> StructuredError:
    """Turn an unexpected runtime exception into a structured OOM, model-load, or job error."""
    is_oom = is_out_of_memory(exc)
    load_side = exception_load_side(exc)
    side_details: dict[str, Any] = {"side": load_side} if load_side is not None else {}
    if is_oom:
        return StructuredError(
            error_code="OUT_OF_MEMORY",
            message=str(exc),
            recoverable=True,
            details={"exception_type": type(exc).__name__, **side_details},
            remedies=[
                RemedyOption(
                    flag="--sequential",
                    preserves_measurement=True,
                    note="Load Model A then Model B sequentially to halve peak VRAM",
                ),
                RemedyOption(
                    flag="--gpu <other_index>",
                    preserves_measurement=True,
                    note="Select another GPU with more free VRAM",
                ),
            ],
        )
    return classify_model_load_error(exc) or StructuredError(
        error_code="JOB_EXECUTION_ERROR",
        message=str(exc),
        recoverable=False,
        details={"exception_type": type(exc).__name__, **side_details},
    )


def execute_job(run_id: str, home: str | Path | None = None) -> RunBundle:
    """Execute a queued diff job synchronously (called inside the detached worker process)."""
    store = get_store(home)
    params = json.loads((store.run_dir(run_id) / "job_params.json").read_text(encoding="utf-8"))
    bundle = store.load_run(run_id)
    t_exec_start = time.monotonic()
    started_at = bundle.started_at or utcnow_iso()
    bundle.worker_pid = os.getpid()
    bundle.started_at = started_at
    bundle.status = "running"
    store.save_run(bundle)

    prompts, suite_source, suite_cfg = _coerce_prompts_source_and_config(params, store=store)
    spec = _JobSpec(
        params=params,
        ref_a=_coerce_model_ref(params["model_a"]),
        ref_b=_coerce_model_ref(params["model_b"]),
        prompts=prompts,
        suite_source=suite_source,
        sampling=_merge_sampling_config(params.get("sampling"), suite_cfg),
        thresholds=_merge_threshold_config(params.get("thresholds"), suite_cfg),
        dtype=str(params.get("dtype") or "bf16"),
        gpu_index=params.get("gpu_index"),
        sequential=bool(params.get("sequential", False)),
        trust_remote_code=bool(params.get("trust_remote_code", False)),
        top_n_internals=int(params.get("top_n_internals", 5)),
        bidirectional=bool(params.get("bidirectional", True)),
        parity_mode=bool(params.get("parity_mode", False)),
        with_weights=bool(params.get("with_weights", False)),
    )

    if len(spec.prompts) == 0:
        return _complete_empty_prompt_job(store, bundle, spec, started_at=started_at, t_exec_start=t_exec_start)

    ok_host, exec_host, host_err = validate_same_host(spec.ref_a, spec.ref_b)
    if not ok_host:
        return _mark_failed(
            store,
            bundle,
            StructuredError(
                error_code="CROSS_HOST_REFUSED",
                message=host_err or "Cross-host diff refused",
                recoverable=True,
            ),
        )

    preflight_report: PreflightReport | None = None
    if not params.get("skip_preflight", False):
        bundle, preflight_report, failed = _run_job_preflight_step(store, run_id, bundle, spec)
        if failed is not None:
            return failed

    try:
        if exec_host is not None:
            final_bundle = _run_remote_job_step(store, run_id, bundle, exec_host, spec)
        else:
            local_bundle, lease_error = _run_local_job_step(store, run_id, bundle, spec, preflight_report)
            if lease_error is not None:
                return lease_error
            assert local_bundle is not None
            final_bundle = local_bundle

        return _finalize_job_bundle(
            store,
            run_id,
            bundle,
            final_bundle,
            spec,
            preflight_report=preflight_report,
            started_at=started_at,
            t_exec_start=t_exec_start,
        )
    except RemoteWorkerError as exc:
        err = exc.structured or StructuredError(
            error_code="REMOTE_WORKER_ERROR",
            message=str(exc),
            recoverable=True,
        )
        return _mark_failed(
            store,
            store.load_run(run_id),
            err,
            preflight=preflight_report,
            started_at=started_at,
            t_exec_start=t_exec_start,
        )
    except Exception as exc:
        return _mark_failed(
            store,
            store.load_run(run_id),
            _classify_job_exception(exc),
            preflight=preflight_report,
            started_at=started_at,
            t_exec_start=t_exec_start,
        )


def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="DiffLens detached diff job runner")
    parser.add_argument("--run-id", required=True, help="Run ID to execute")
    parser.add_argument("--home", default=None, help="DiffLens home directory")
    args = parser.parse_args()

    result = execute_job(args.run_id, home=args.home)
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
