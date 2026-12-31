"""Pillar 1: Zero-VRAM static checkpoint preflight, GPU detection, and execution planning."""

from __future__ import annotations

import shutil  # noqa: F401
import subprocess  # noqa: F401
import time
from typing import Literal

from difflens.preflight.checks import (
    _build_vram_remedies,  # noqa: F401
    _check_cross_side_chat_template,
    _check_cross_side_eos_drift,
    _check_cross_side_lora_compatibility,
    _check_cross_side_vocab,
    _check_side_existence_and_format,
    _check_side_hub_ambiguity,
    _check_side_lora_noop,
    _check_side_tokenizer_hazards,
    _check_side_weight_integrity,
    _plan_execution_and_vram,
)
from difflens.preflight.gpus import (
    _detect_cuda_via_nvidia_smi,  # noqa: F401
    _detect_cuda_via_torch,  # noqa: F401
    _detect_mps_via_torch,  # noqa: F401
    _estimate_macos_unified_memory_gb,  # noqa: F401
    _usable_vram_gb,  # noqa: F401
    detect_local_gpus,
)
from difflens.preflight.inspect import (
    _collect_added_tokens,  # noqa: F401
    _estimate_params_and_vram,  # noqa: F401
    _extract_attached_integrity_issues,  # noqa: F401
    _extract_token_str,  # noqa: F401
    _has_double_bos_hazard,  # noqa: F401
    _inspect_local_checkpoint_detailed,
    _inspect_lora_b_weights,  # noqa: F401
    _is_tokenizer_inspected,  # noqa: F401
    _LocalInspectExtras,
    _normalize_str_list,  # noqa: F401
    _normalize_token_id_set,  # noqa: F401
    _read_hf_cached_chat_template,  # noqa: F401
    _resolve_local_base_dir,  # noqa: F401
    _try_read_hf_cached_json,  # noqa: F401
    _validate_safetensors_file,  # noqa: F401
    inspect_local_checkpoint,  # noqa: F401
)
from difflens.schemas import (
    CheckpointInspectInfo,
    GpuInfo,
    ModelRef,
    PreflightFinding,
    PreflightReport,
)
from difflens.specs import (
    absolute_if_local_dir,
    parse_model_ref,
    validate_same_host,
)


def _with_explicit_base(ref: ModelRef, base_model: str | None) -> ModelRef:
    if not base_model:
        return ref
    base = base_model if ref.kind == "ssh" else absolute_if_local_dir(base_model)
    return ref.model_copy(update={"base_model": base})


def _inspect_pair_and_gpus(
    ref_a: ModelRef,
    ref_b: ModelRef,
    *,
    exec_host: str | None,
    dtype: str,
) -> tuple[CheckpointInspectInfo, _LocalInspectExtras, CheckpointInspectInfo, _LocalInspectExtras, list[GpuInfo]]:
    """Inspect both checkpoints and probe GPUs locally or over SSH."""
    extras_a = _LocalInspectExtras()
    extras_b = _LocalInspectExtras()

    if exec_host is None:
        info_a, extras_a = _inspect_local_checkpoint_detailed(ref_a, dtype=dtype)
        info_b, extras_b = _inspect_local_checkpoint_detailed(ref_b, dtype=dtype)
        return info_a, extras_a, info_b, extras_b, detect_local_gpus()

    from difflens.remote.ssh import (  # type: ignore[import-not-found]
        probe_remote_checkpoint,
        probe_remote_gpus,
    )

    if ref_a.kind == "ssh":
        info_a = probe_remote_checkpoint(exec_host, ref_a, dtype=dtype)
    else:
        info_a, extras_a = _inspect_local_checkpoint_detailed(ref_a, dtype=dtype)

    if ref_b.kind == "ssh":
        info_b = probe_remote_checkpoint(exec_host, ref_b, dtype=dtype)
    else:
        info_b, extras_b = _inspect_local_checkpoint_detailed(ref_b, dtype=dtype)

    # Enforce explicit --base precedence for remote LoRAs as well
    if info_a.format == "lora_adapter" and ref_a.base_model:
        info_a.base_model_name_or_path = ref_a.base_model
        info_a.ref.base_model = ref_a.base_model
    if info_b.format == "lora_adapter" and ref_b.base_model:
        info_b.base_model_name_or_path = ref_b.base_model
        info_b.ref.base_model = ref_b.base_model

    return info_a, extras_a, info_b, extras_b, probe_remote_gpus(exec_host)


def run_preflight(
    model_a: str | ModelRef,
    model_b: str | ModelRef,
    *,
    base_model: str | None = None,
    dtype: str = "bf16",
    gpu_index: int | None = None,
    sequential: bool = False,
) -> PreflightReport:
    """Run zero-VRAM preflight checks, checkpoint comparisons, and VRAM-safe execution planning."""
    t0 = time.perf_counter()

    ref_a = (
        _with_explicit_base(model_a, base_model)
        if isinstance(model_a, ModelRef)
        else parse_model_ref(model_a, base_model=base_model)
    )
    ref_b = (
        _with_explicit_base(model_b, base_model)
        if isinstance(model_b, ModelRef)
        else parse_model_ref(model_b, base_model=base_model)
    )

    findings: list[PreflightFinding] = []

    same_host_ok, exec_host, host_err = validate_same_host(ref_a, ref_b)
    if not same_host_ok:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="CROSS_HOST_REFUSED",
                message=host_err or "Cross-host checkpoint diff is refused.",
                side="both",
                fix_hint="Place both checkpoints on the same host, or pass a HuggingFace Hub ID for the base model.",
            )
        )
        return PreflightReport(
            ok=False,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            model_a=CheckpointInspectInfo(ref=ref_a),
            model_b=CheckpointInspectInfo(ref=ref_b),
            findings=findings,
            execution_plan=None,
            gpus=[],
            vram_error=None,
        )

    try:
        info_a, extras_a, info_b, extras_b, gpus = _inspect_pair_and_gpus(
            ref_a,
            ref_b,
            exec_host=exec_host,
            dtype=dtype,
        )
    except Exception as exc:
        if exec_host is None:
            raise
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="SSH_UNREACHABLE",
                message=f"Failed to probe remote host '{exec_host}' over SSH: {exc}",
                side="both",
                fix_hint=f"Verify SSH connectivity (`ssh {exec_host} true`) and remote DiffLens environment.",
            )
        )
        return PreflightReport(
            ok=False,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            model_a=CheckpointInspectInfo(ref=ref_a),
            model_b=CheckpointInspectInfo(ref=ref_b),
            findings=findings,
            execution_plan=None,
            gpus=[],
            vram_error=None,
        )

    # 1. Per-side static checks (order preserved)
    sides: tuple[tuple[Literal["a", "b"], CheckpointInspectInfo, _LocalInspectExtras], ...] = (
        ("a", info_a, extras_a),
        ("b", info_b, extras_b),
    )
    for side, info, extras in sides:
        label = "Model A" if side == "a" else "Model B"
        if not _check_side_existence_and_format(side, label, info, extras, findings):
            continue
        _check_side_hub_ambiguity(side, label, info, extras, findings)
        _check_side_weight_integrity(side, label, info, extras, findings)
        _check_side_tokenizer_hazards(side, label, info, extras, findings)
        _check_side_lora_noop(side, label, info, findings)

    # 2. Cross-side static comparisons (order preserved)
    lora_hot_swap_eligible = False
    if info_a.exists and info_b.exists:
        _check_cross_side_chat_template(info_a, info_b, findings)
        _check_cross_side_eos_drift(info_a, info_b, extras_a, extras_b, findings)
        _check_cross_side_vocab(info_a, info_b, findings)
        lora_hot_swap_eligible = _check_cross_side_lora_compatibility(
            ref_a,
            ref_b,
            info_a,
            info_b,
            extras_a,
            extras_b,
            base_model,
            findings,
        )

    # 3. Execution plan & VRAM headroom check
    execution_plan, gpus, vram_error = _plan_execution_and_vram(
        info_a,
        info_b,
        gpus,
        exec_host=exec_host,
        dtype=dtype,
        gpu_index=gpu_index,
        sequential=sequential,
        lora_hot_swap_eligible=lora_hot_swap_eligible,
        findings=findings,
    )

    has_fatal = any(f.severity == "fatal" for f in findings)
    ok = (not has_fatal) and (vram_error is None)

    return PreflightReport(
        ok=ok,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        model_a=info_a,
        model_b=info_b,
        findings=findings,
        execution_plan=execution_plan,
        gpus=gpus,
        vram_error=vram_error,
    )
