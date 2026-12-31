"""Turns any exception into a StructuredError and an exit code."""

from __future__ import annotations

import sys
from typing import Any

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_RUNTIME_ERROR,
)
from difflens.remote.leases import LeaseConflictError
from difflens.schemas import (
    RemedyOption,
    StructuredError,
)
from difflens.specs import classify_model_load_error, exception_load_side

_INFRA_ERROR_KEYWORDS = (
    "PREFLIGHT",
    "VRAM",
    "OUT_OF_MEMORY",
    "OOM",
    "GPU_LEASE",
    "LEASE",
    "SSH",
    "REMOTE_WORKER",
    "CROSS_HOST",
    "INFRA",
    "MODEL_NOT_FOUND",
    "MODEL_ACCESS_DENIED",
    "MODEL_NETWORK_UNAVAILABLE",
)


def is_infra_error_code(error_code: str | None) -> bool:
    if not error_code:
        return False
    code = error_code.upper()
    return any(kw in code for kw in _INFRA_ERROR_KEYWORDS)


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return True
    # Never import torch here: it is slow, and it aborts the process in some agent sandboxes.
    torch = sys.modules.get("torch")
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return any(cls is not None and isinstance(exc, cls) for cls in (oom_cls, cuda_oom_cls))


def classify_exception(exc: BaseException) -> tuple[StructuredError, int]:
    """Convert any runtime/infra/OOM/lease/SSH error into a StructuredError + exit code."""
    if isinstance(exc, LeaseConflictError):
        return (
            StructuredError(
                error_code="GPU_LEASE_CONFLICT",
                message=str(exc),
                recoverable=True,
                details={"gpu_key": exc.gpu_key, "holder": exc.holder},
                remedies=[
                    RemedyOption(
                        flag="--gpu <other_index>",
                        preserves_measurement=True,
                        note="Use another free GPU, or wait for the active DiffLens job to finish.",
                    ),
                    RemedyOption(
                        flag="POST /api/worker/unload",
                        preserves_measurement=True,
                        note="If the DiffLens app or server holds the GPU, unload its live model or quit it.",
                    ),
                ],
            ),
            EXIT_INFRA_OR_PREFLIGHT,
        )

    load_side = exception_load_side(exc)
    side_details: dict[str, Any] = {"side": load_side} if load_side is not None else {}

    if is_out_of_memory(exc):
        return (
            StructuredError(
                error_code="OUT_OF_MEMORY",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__, **side_details},
                remedies=[
                    RemedyOption(
                        flag="--sequential",
                        preserves_measurement=True,
                        note="Load models one at a time to reduce peak VRAM.",
                    )
                ],
            ),
            EXIT_INFRA_OR_PREFLIGHT,
        )

    # Check Hub/model lookup, access-denied, and offline/network load failures
    model_err = classify_model_load_error(exc)
    if model_err is not None:
        return model_err, EXIT_INFRA_OR_PREFLIGHT

    # Check SSH / RemoteWorkerError
    structured = getattr(exc, "structured", None)
    if isinstance(structured, StructuredError):
        code = EXIT_INFRA_OR_PREFLIGHT if is_infra_error_code(structured.error_code) else EXIT_RUNTIME_ERROR
        return structured, code

    exc_name = type(exc).__name__.upper()
    if any(tok in exc_name for tok in ("SSH", "REMOTE", "PREFLIGHT", "VRAM", "LEASE")):
        return (
            StructuredError(
                error_code="INFRA_OR_SSH_ERROR",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__, **side_details},
            ),
            EXIT_INFRA_OR_PREFLIGHT,
        )

    if isinstance(exc, FileNotFoundError):
        return (
            StructuredError(
                error_code="FILE_NOT_FOUND",
                message=str(exc),
                recoverable=False,
                details=dict(side_details),
            ),
            EXIT_RUNTIME_ERROR,
        )

    if isinstance(exc, ValueError):
        return (
            StructuredError(
                error_code="INVALID_INPUT",
                message=str(exc),
                recoverable=False,
                details=dict(side_details),
            ),
            EXIT_RUNTIME_ERROR,
        )

    return (
        StructuredError(
            error_code="RUNTIME_ERROR",
            message=str(exc),
            recoverable=False,
            details={"exception_type": type(exc).__name__, **side_details},
        ),
        EXIT_RUNTIME_ERROR,
    )
