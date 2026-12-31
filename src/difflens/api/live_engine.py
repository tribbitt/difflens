"""The one engine that the server keeps loaded for layer views and for "what if" tokens, and its GPU lease."""

from __future__ import annotations

import logging
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from fastapi import FastAPI, HTTPException, status

from difflens.api.common import printable
from difflens.errors import is_out_of_memory
from difflens.remote.leases import LeaseConflictError, acquire_lease, release_lease, resolve_gpu_lease_key
from difflens.schemas import (
    ModelRef,
    RemedyOption,
    RunBundle,
    StructuredError,
)
from difflens.specs import (
    check_checkpoints_unchanged,
    classify_model_load_error,
    exception_load_side,
    fingerprint_local_checkpoint,
)

logger = logging.getLogger(__name__)


def _resolve_bundle_engine_params(bundle: RunBundle) -> tuple[str, int | None, bool, bool]:
    meta = bundle.metadata or {}
    ep = bundle.preflight.execution_plan if bundle.preflight else None
    dtype = str(meta.get("dtype") or (ep.dtype if ep else "bf16"))
    gpu_idx = meta.get("gpu_index") if meta.get("gpu_index") is not None else (ep.gpu_index if ep else None)
    sequential = bool(meta.get("sequential") if "sequential" in meta else (ep.strategy == "sequential" if ep else False))
    trust_remote_code = bool(meta.get("trust_remote_code", False))
    return dtype, gpu_idx, sequential, trust_remote_code


def _current_fingerprint(ref: ModelRef) -> str:
    if ref.kind == "local":
        return fingerprint_local_checkpoint(Path(ref.path), base_model=ref.base_model)
    return f"{ref.kind}:{ref.host}:{ref.path}:{ref.revision}"


def engine_cache_key(bundle: RunBundle) -> tuple[Any, ...]:
    """Full model + live content fingerprint + runtime identity key for caching the active DiffEngine."""
    dtype, gpu_idx, sequential, trust_remote_code = _resolve_bundle_engine_params(bundle)
    return (
        bundle.model_a.path,
        bundle.model_a.base_model,
        bundle.model_a.revision,
        _current_fingerprint(bundle.model_a),
        bundle.model_b.path,
        bundle.model_b.base_model,
        bundle.model_b.revision,
        _current_fingerprint(bundle.model_b),
        dtype,
        gpu_idx,
        sequential,
        trust_remote_code,
    )


def _check_checkpoints(bundle: RunBundle) -> None:
    """Raise a `CHECKPOINT_CHANGED` ValueError when a local checkpoint no longer holds the weights of the run."""
    local_refs = [ref for ref in (bundle.model_a, bundle.model_b) if ref.kind == "local"]
    # A deleted checkpoint is a different problem: no engine can attach, and that error says so.
    if all(Path(ref.path).exists() for ref in local_refs):
        check_checkpoints_unchanged(bundle)


def _is_checkpoint_changed(exc: BaseException) -> bool:
    return isinstance(exc, ValueError) and str(exc).startswith("CHECKPOINT_CHANGED")


def _release_frames(exc: BaseException) -> None:
    """Clear the local variables that a traceback keeps alive, so models named in them can be freed."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]


def free_device_cache() -> None:
    """Give cached GPU memory back to other processes. Never imports torch only for this."""
    if "torch" not in sys.modules:
        return
    try:
        from difflens.engine.loader import empty_device_cache

        empty_device_cache()
    except Exception:
        logger.exception("Could not free the device cache")


def unload_engine_locked(app: FastAPI) -> bool:
    """Unload the live engine and release its lease. The caller holds `engine_lock`."""
    engine = app.state.active_engine
    lease = app.state.active_engine_lease
    had_engine = engine is not None
    try:
        if engine is not None:
            engine.unload()
    finally:
        app.state.active_engine = None
        app.state.active_engine_key = None
        app.state.active_engine_lease = None
        if lease is not None:
            try:
                release_lease(lease)
            except Exception:
                pass
    return had_engine


def unload_active_engine(app: FastAPI, *, lock_timeout_sec: float = 5.0) -> bool:
    """Unload the live engine and release its GPU lease before the server process stops.

    Returns False when a request still uses the engine after `lock_timeout_sec`.
    """
    if not app.state.engine_lock.acquire(timeout=lock_timeout_sec):
        return False
    try:
        unload_engine_locked(app)
    finally:
        app.state.engine_lock.release()
    return True


def _get_or_attach_engine_locked(app: FastAPI, bundle: RunBundle, *, allow_attach: bool = False) -> Any:
    key = engine_cache_key(bundle)
    if app.state.active_engine is not None and app.state.active_engine_key == key:
        return app.state.active_engine
    if not allow_attach:
        return None
    if bundle.mode != "gpu_diff" or bundle.model_a.kind == "ssh" or bundle.model_b.kind == "ssh":
        return None
    if bundle.model_a.kind == "local" and not Path(bundle.model_a.path).exists():
        return None
    if bundle.model_b.kind == "local" and not Path(bundle.model_b.path).exists():
        return None
    try:
        from difflens.engine.diff_engine import DiffEngine
    except Exception:
        return None

    if app.state.active_engine is not None:
        try:
            unload_engine_locked(app)
        except Exception:
            pass

    dtype, gpu_idx, sequential, trust_remote_code = _resolve_bundle_engine_params(bundle)
    lease = None
    try:
        lease = acquire_lease(
            gpu_key=resolve_gpu_lease_key(gpu_idx),
            run_id=bundle.run_id,
            owner="api_worker",
            lease_dir=app.state.store.home / "leases",
        )
    except LeaseConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception:
        lease = None

    try:
        engine = DiffEngine(
            bundle.model_a,
            bundle.model_b,
            dtype=dtype,
            gpu_index=gpu_idx,
            sequential=sequential,
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        if lease is not None:
            try:
                release_lease(lease)
            except Exception:
                pass
        raise

    app.state.active_engine = engine
    app.state.active_engine_key = key
    app.state.active_engine_lease = lease
    return engine


def _raise_engine_error(exc: Exception) -> NoReturn:
    load_side = exception_load_side(exc)
    side_details: dict[str, Any] = {"side": load_side} if load_side is not None else {}
    if is_out_of_memory(exc):
        err = StructuredError(
            error_code="OUT_OF_MEMORY",
            message=str(exc),
            recoverable=True,
            details={"exception_type": type(exc).__name__, **side_details},
            remedies=[
                RemedyOption(
                    flag="POST /api/worker/unload",
                    preserves_measurement=True,
                    note="Unload VRAM and retry in --sequential mode",
                ),
            ],
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=err.model_dump()) from exc
    err = classify_model_load_error(exc) or StructuredError(
        error_code="ENGINE_ERROR",
        message=str(exc),
        recoverable=True,
        details={"exception_type": type(exc).__name__, **side_details},
    )
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=err.model_dump()) from exc


def use_live_engine(
    app: FastAPI,
    bundle: RunBundle,
    action: Callable[[Any], Any],
    *,
    allow_attach: bool,
    missing_detail: str,
) -> Any:
    """Return `action(engine)`. After a failure, no broken engine and no GPU lease stay behind."""
    with app.state.engine_lock:
        warm_engine = app.state.active_engine
        engine: Any = None
        keep_engine = True
        error: Exception
        try:
            _check_checkpoints(bundle)
            engine = _get_or_attach_engine_locked(app, bundle, allow_attach=allow_attach)
            if engine is None:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=missing_detail)
            keep_engine = False
            try:
                result = action(engine)
            except (HTTPException, IndexError, ValueError) as exc:
                # Bad input does not harm an engine that worked before.
                keep_engine = engine is warm_engine and not _is_checkpoint_changed(exc)
                raise
            # The weights load during `action`, so a training job can replace them after the first check.
            _check_checkpoints(bundle)
            return result
        except Exception as exc:
            error = exc
        # Unload outside `except`: until then the traceback keeps the models in memory.
        if not keep_engine:
            engine = None
            _release_frames(error)
            try:
                unload_engine_locked(app)
            except Exception:
                logger.exception("Could not unload the live engine")
            free_device_cache()

    if isinstance(error, HTTPException):
        raise error
    if _is_checkpoint_changed(error):
        changed = StructuredError(
            error_code="CHECKPOINT_CHANGED",
            message=str(error).removeprefix("CHECKPOINT_CHANGED: "),
            details={"run_id": bundle.run_id},
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=changed.model_dump()) from error
    if isinstance(error, (IndexError, ValueError)):
        raise HTTPException(status_code=400, detail=printable(error)) from error
    _raise_engine_error(error)
