"""Remote GPU worker entrypoint executed via `python -m difflens.remote.worker` over SSH."""

from __future__ import annotations

import inspect
import json
import os
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from difflens.remote.leases import (
    Lease,
    LeaseConflictError,
    acquire_lease,
    release_lease,
    resolve_gpu_lease_key,
)
from difflens.schemas import (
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
)
from difflens.specs import classify_model_load_error, exception_load_side, parse_model_ref


def emit_event(event: dict[str, Any], stream: TextIO | None = None) -> None:
    """Write a single newline-delimited JSON event to stdout and flush immediately."""
    out = stream if stream is not None else sys.stdout
    # ASCII only, so the event does not depend on the remote locale
    out.write(json.dumps(event) + "\n")
    out.flush()


def _coerce_local_model_ref(raw: Any) -> ModelRef:
    """Convert a serialized ModelRef or string into a ModelRef local to this worker host."""
    if isinstance(raw, ModelRef):
        ref = raw.model_copy()
    elif isinstance(raw, dict):
        ref = ModelRef.model_validate(raw)
    else:
        ref = parse_model_ref(str(raw))

    updates: dict[str, Any] = {}
    # On the remote worker itself, an SSH ref pointing at this host is now a local path
    if ref.kind == "ssh":
        updates["kind"] = "local"
        updates["host"] = None
        updates["path"] = str(Path(ref.path).expanduser())

    # Strip SSH host prefix from base_model too (e.g. h100:models/base or ssh://h100/models/base)
    if ref.base_model:
        base_ref = parse_model_ref(ref.base_model)
        if base_ref.kind == "ssh":
            updates["base_model"] = str(Path(base_ref.path).expanduser())

    if updates:
        ref = ref.model_copy(update=updates)
    return ref


def _coerce_prompts(raw_prompts: Any) -> list[PromptItem]:
    if not raw_prompts:
        return []
    result: list[PromptItem] = []
    for idx, item in enumerate(raw_prompts, start=1):
        if isinstance(item, PromptItem):
            result.append(item)
        elif isinstance(item, dict):
            result.append(PromptItem.model_validate(item))
        else:
            result.append(PromptItem(id=f"p{idx}", prompt=str(item)))
    return result


def _invoke_diff_engine(
    engine_cls: type[Any],
    *,
    model_a: ModelRef,
    model_b: ModelRef,
    prompts: list[PromptItem],
    sampling: SamplingConfig,
    thresholds: ThresholdConfig,
    dtype: str,
    gpu_index: int | None,
    sequential: bool,
    trust_remote_code: bool,
    top_n_internals: int,
    run_id: str,
    suite_source: str,
    fingerprint: str | None,
    on_progress: Callable[..., None],
    on_prompt_done: Callable[..., None],
    preflight: PreflightReport | None = None,
) -> RunBundle:
    """Instantiate and run `DiffEngine`, adapting cleanly to its constructor/run_diff signature."""
    all_kwargs: dict[str, Any] = {
        "ref_a": model_a,
        "ref_b": model_b,
        "model_a": model_a,
        "model_b": model_b,
        "prompts": prompts,
        "sampling": sampling,
        "thresholds": thresholds,
        "preflight": preflight,
        "dtype": dtype,
        "gpu_index": gpu_index,
        "sequential": sequential,
        "trust_remote_code": trust_remote_code,
        "top_n_internals": top_n_internals,
        "run_id": run_id,
        "suite_source": suite_source,
        "fingerprint": fingerprint,
        "on_progress": on_progress,
        "progress_callback": on_progress,
        "progress_cb": on_progress,
        "on_prompt_done": on_prompt_done,
        "prompt_callback": on_prompt_done,
        "prompt_cb": on_prompt_done,
    }

    init_sig = inspect.signature(engine_cls.__init__)
    init_params = init_sig.parameters
    init_accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values())
    if init_accepts_varkw:
        init_kwargs = {
            k: v
            for k, v in all_kwargs.items()
            if k in {"ref_a", "ref_b", "dtype", "gpu_index", "sequential", "trust_remote_code"}
        }
    else:
        init_kwargs = {k: v for k, v in all_kwargs.items() if k in init_params}
        if "ref_a" in init_kwargs and "model_a" in init_kwargs:
            init_kwargs.pop("model_a", None)
            init_kwargs.pop("model_b", None)

    engine = engine_cls(**init_kwargs)
    try:
        run_fn = getattr(engine, "run_diff", None) or getattr(engine, "run", None)
        if run_fn is None:
            raise RuntimeError("DiffEngine does not expose a .run_diff() or .run() method")

        run_sig = inspect.signature(run_fn)
        run_params = run_sig.parameters
        run_accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in run_params.values())
        if run_accepts_varkw:
            run_kwargs = {
                k: v
                for k, v in all_kwargs.items()
                if k not in init_kwargs
                and k
                not in {
                    "ref_a",
                    "ref_b",
                    "model_a",
                    "model_b",
                    "progress_callback",
                    "progress_cb",
                    "prompt_callback",
                    "prompt_cb",
                }
            }
        else:
            run_kwargs = {k: v for k, v in all_kwargs.items() if k in run_params}

        result = run_fn(**run_kwargs)
    finally:
        unload_fn = getattr(engine, "unload", None)
        if callable(unload_fn):
            try:
                unload_fn()
            except Exception:
                pass

    if isinstance(result, RunBundle):
        return result
    if isinstance(result, dict):
        return RunBundle.model_validate(result)
    raise TypeError(f"DiffEngine returned unexpected type: {type(result)!r}")


def run_worker_payload(
    payload: dict[str, Any],
    emit: Callable[[dict[str, Any]], None] = emit_event,
) -> int:
    """Execute a diff job payload, streaming JSONL events and holding a GPU lease."""
    run_id = str(payload.get("run_id") or "run_worker")
    gpu_index = payload.get("gpu_index")
    gpu_key = resolve_gpu_lease_key(gpu_index)
    owner = str(payload.get("owner") or "remote_worker")
    ttl_sec = int(payload.get("lease_ttl_sec") or 3600)
    lease_dir_raw = payload.get("lease_dir")
    lease_dir = Path(lease_dir_raw) if lease_dir_raw else None

    lease: Lease | None = None
    try:
        lease = acquire_lease(
            gpu_key=gpu_key,
            run_id=run_id,
            owner=owner,
            ttl_sec=ttl_sec,
            lease_dir=lease_dir,
        )
    except LeaseConflictError as exc:
        err = StructuredError(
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
        )
        emit({"event": "error", "message": str(exc), "error": err.model_dump(mode="json")})
        return 1

    try:
        model_a = _coerce_local_model_ref(payload["model_a"])
        model_b = _coerce_local_model_ref(payload["model_b"])
        prompts = _coerce_prompts(payload.get("prompts"))
        sampling = SamplingConfig.model_validate(payload.get("sampling") or {})
        thresholds = ThresholdConfig.model_validate(payload.get("thresholds") or {})
        dtype = str(payload.get("dtype") or "bf16")
        sequential = bool(payload.get("sequential", False))
        trust_remote_code = bool(payload.get("trust_remote_code", False))
        top_n_internals = int(payload.get("top_n_internals", 5))
        suite_source = str(payload.get("suite_source") or "smoke_pack")
        fingerprint = payload.get("fingerprint")

        emit(
            {
                "event": "progress",
                "progress": RunProgress(
                    stage="loading",
                    message=f"Worker acquired lease {gpu_key}; initializing DiffEngine",
                    completed_prompts=0,
                    total_prompts=len(prompts),
                ).model_dump(mode="json"),
            }
        )

        from difflens.engine.diff_engine import DiffEngine

        def _on_progress(
            prog: RunProgress | dict[str, Any],
            prompt_res: PromptDiffResult | dict[str, Any] | None = None,
        ) -> None:
            prog_dict = prog.model_dump(mode="json") if isinstance(prog, RunProgress) else dict(prog)
            if prompt_res is not None:
                res_dict = prompt_res.model_dump(mode="json") if isinstance(prompt_res, PromptDiffResult) else dict(prompt_res)
                emit({"event": "prompt_done", "prompt_result": res_dict, "progress": prog_dict})
            else:
                emit({"event": "progress", "progress": prog_dict})

        def _on_prompt_done(
            prompt_res: PromptDiffResult | dict[str, Any],
            prog: RunProgress | dict[str, Any] | None = None,
        ) -> None:
            res_dict = prompt_res.model_dump(mode="json") if isinstance(prompt_res, PromptDiffResult) else dict(prompt_res)
            evt: dict[str, Any] = {"event": "prompt_done", "prompt_result": res_dict}
            if prog is not None:
                evt["progress"] = prog.model_dump(mode="json") if isinstance(prog, RunProgress) else dict(prog)
            emit(evt)

        bundle = _invoke_diff_engine(
            DiffEngine,
            model_a=model_a,
            model_b=model_b,
            prompts=prompts,
            sampling=sampling,
            thresholds=thresholds,
            dtype=dtype,
            gpu_index=gpu_index,
            sequential=sequential,
            trust_remote_code=trust_remote_code,
            top_n_internals=top_n_internals,
            run_id=run_id,
            suite_source=suite_source,
            fingerprint=fingerprint,
            on_progress=_on_progress,
            on_prompt_done=_on_prompt_done,
        )

        emit({"event": "complete", "bundle": bundle.model_dump(mode="json")})
        return 0
    except Exception as exc:
        is_oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
        if not is_oom:
            try:
                import torch

                oom_cls = getattr(torch, "OutOfMemoryError", None)
                cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
                if (oom_cls and isinstance(exc, oom_cls)) or (cuda_oom_cls and isinstance(exc, cuda_oom_cls)):
                    is_oom = True
            except Exception:
                pass
        load_side = exception_load_side(exc)
        side_details: dict[str, Any] = {"side": load_side} if load_side is not None else {}
        if is_oom:
            err = StructuredError(
                error_code="OUT_OF_MEMORY",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__, "run_id": run_id, **side_details},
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
        else:
            err = classify_model_load_error(exc, details={"run_id": run_id}) or StructuredError(
                error_code="WORKER_EXECUTION_ERROR",
                message=str(exc),
                recoverable=False,
                details={"exception_type": type(exc).__name__, "run_id": run_id, **side_details},
            )
        emit({"event": "error", "message": str(exc), "error": err.model_dump(mode="json")})
        return 1
    finally:
        if lease is not None:
            release_lease(lease)


def main() -> int:
    # Read single-line JSON payload first so stdin remains open to detect SSH disconnect (EOF)
    first_line = sys.stdin.readline()
    raw_input = first_line.strip()
    consumed_to_eof = False

    if not raw_input:
        rest = sys.stdin.read().strip()
        raw_input = rest
        consumed_to_eof = True

    if not raw_input:
        err = StructuredError(
            error_code="EMPTY_WORKER_PAYLOAD",
            message="No JSON job payload received on stdin",
            recoverable=False,
        )
        emit_event({"event": "error", "message": err.message, "error": err.model_dump(mode="json")})
        return 2

    try:
        payload = json.loads(raw_input)
    except json.JSONDecodeError:
        # Fallback for multi-line JSON payloads
        if not consumed_to_eof:
            raw_input = (first_line + sys.stdin.read()).strip()
            consumed_to_eof = True
        try:
            payload = json.loads(raw_input)
        except Exception as exc:
            err = StructuredError(
                error_code="INVALID_WORKER_PAYLOAD",
                message=f"Invalid JSON payload on stdin: {exc}",
                recoverable=False,
            )
            emit_event({"event": "error", "message": err.message, "error": err.model_dump(mode="json")})
            return 2

    if not isinstance(payload, dict):
        err = StructuredError(
            error_code="INVALID_WORKER_PAYLOAD",
            message="Worker payload must be a JSON object",
            recoverable=False,
        )
        emit_event({"event": "error", "message": err.message, "error": err.model_dump(mode="json")})
        return 2

    # Ensure SIGTERM triggers SystemExit so `finally: release_lease(lease)` executes cleanly
    # and any active hf_xet download aborts immediately.
    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        xet_mod = sys.modules.get("huggingface_hub.utils._xet")
        abort_fn = getattr(xet_mod, "abort_xet_session", None) if xet_mod is not None else None
        if callable(abort_fn):
            try:
                abort_fn()
            except Exception:
                pass
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    stop_watcher = threading.Event()
    if not consumed_to_eof:

        def _watch_stdin_eof() -> None:
            try:
                while not stop_watcher.is_set():
                    chunk = sys.stdin.read(1)
                    if chunk == "":
                        if not stop_watcher.is_set():
                            os.kill(os.getpid(), signal.SIGTERM)
                        return
            except Exception:
                if not stop_watcher.is_set():
                    try:
                        os.kill(os.getpid(), signal.SIGTERM)
                    except OSError:
                        pass

        watcher = threading.Thread(target=_watch_stdin_eof, name="difflens-stdin-watchdog", daemon=True)
        watcher.start()

    try:
        return run_worker_payload(payload)
    finally:
        stop_watcher.set()


if __name__ == "__main__":
    raise SystemExit(main())
