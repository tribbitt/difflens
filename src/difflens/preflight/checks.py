"""Per-side checks, cross-side checks, and VRAM execution planning for preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from difflens.preflight.gpus import _usable_vram_gb
from difflens.preflight.inspect import (
    _extract_attached_integrity_issues,
    _has_double_bos_hazard,
    _is_tokenizer_inspected,
    _LocalInspectExtras,
    _normalize_token_id_set,
)
from difflens.schemas import (
    CheckpointInspectInfo,
    ExecutionPlan,
    GpuInfo,
    ModelRef,
    PreflightFinding,
    RemedyOption,
    StructuredError,
)
from difflens.specs import compare_model_identities, safe_path_is_dir

_LOCAL_DIR_PREFIXES = frozenset(
    {
        "runs",
        "checkpoints",
        "ckpt",
        "models",
        "outputs",
        "tmp",
        "data",
        "weights",
        "lora",
    }
)


def _check_side_existence_and_format(
    side: Literal["a", "b"],
    label: str,
    info: CheckpointInspectInfo,
    extras: _LocalInspectExtras,
    findings: list[PreflightFinding],
) -> bool:
    """Validate existence, sharded-checkpoint state, config readability, and format.

    Returns False if the checkpoint does not exist (caller skips remaining per-side checks).
    """
    if not info.exists:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="CHECKPOINT_NOT_FOUND",
                message=f"{label} checkpoint path does not exist: {info.ref.path}",
                side=side,
                fix_hint="Verify the checkpoint path exists and is readable.",
            )
        )
        return False

    if info.format == "fsdp_unmerged":
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="FSDP_UNMERGED",
                message=f"{label} contains unmerged FSDP checkpoint shards ({info.ref.path}).",
                side=side,
                fix_hint=(
                    "Consolidate FSDP shards into a HuggingFace checkpoint before diffing "
                    "(e.g., save with FULL_STATE_DICT or `accelerate merge-weights`)."
                ),
            )
        )
    elif info.format == "deepspeed_unmerged":
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="DEEPSPEED_UNMERGED",
                message=f"{label} contains unmerged DeepSpeed ZeRO shards ({info.ref.path}).",
                side=side,
                fix_hint="Run `zero_to_fp32.py` to merge DeepSpeed shards into a standard HF checkpoint.",
            )
        )

    if extras.config_errors:
        for cfg_name, cfg_reason in extras.config_errors:
            cfg_path = Path(info.ref.path) / cfg_name
            if info.format == "lora_adapter" and cfg_name == "config.json":
                # PEFT loads adapter_config.json and the base model's config.json; a stray broken
                # config.json inside a LoRA directory should warn rather than block preflight.
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="CHECKPOINT_CONFIG_WARNING",
                        message=(
                            f"{label} is a LoRA adapter; stray config.json ({cfg_path}) cannot be read "
                            f"and is ignored by PEFT ({cfg_reason})."
                        ),
                        side=side,
                        details={"file": cfg_name, "reason": cfg_reason},
                    )
                )
                continue
            hint = (
                "Fix or regenerate adapter_config.json so it contains valid PEFT adapter configuration JSON."
                if cfg_name == "adapter_config.json"
                else "Fix or regenerate config.json so it contains valid HuggingFace model configuration JSON."
            )
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="CHECKPOINT_INVALID_FORMAT",
                    message=f"{label} {cfg_name} cannot be read ({cfg_path}): {cfg_reason}.",
                    side=side,
                    fix_hint=hint,
                    details={"file": cfg_name, "reason": cfg_reason},
                )
            )
    elif info.format == "unknown":
        if extras.path_is_file:
            msg = f"{label} path '{info.ref.path}' is a file, not a checkpoint directory."
            hint = (
                "Pass a checkpoint directory containing config.json and model weights "
                "(or adapter_config.json for a LoRA adapter)."
            )
        elif extras.has_valid_config:
            msg = f"{label} directory ({info.ref.path}) has a valid config.json but no model weight files (.safetensors or .bin)."
            hint = "Ensure the checkpoint weights were saved or downloaded into this directory, or pass a LoRA adapter directory."
        else:
            msg = (
                f"{label} path exists ({info.ref.path}) but does not contain a recognized "
                "checkpoint format (no config.json, adapter_config.json, or weight files)."
            )
            hint = (
                "Point to a valid HuggingFace checkpoint directory containing config.json "
                "and model weights (or adapter_config.json for a LoRA adapter)."
            )
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="CHECKPOINT_INVALID_FORMAT",
                message=msg,
                side=side,
                fix_hint=hint,
            )
        )
    elif info.ref.kind == "local" and info.format in {"hf_safetensors", "hf_pytorch"} and not extras.has_valid_config:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="CHECKPOINT_INVALID_FORMAT",
                message=f"{label} directory ({info.ref.path}) has model weight files but no config.json.",
                side=side,
                fix_hint=(
                    "Add config.json to this checkpoint directory so HuggingFace can load the model "
                    "(or adapter_config.json if it is a LoRA adapter)."
                ),
            )
        )
    return True


def _check_side_hub_ambiguity(
    side: Literal["a", "b"],
    label: str,
    info: CheckpointInspectInfo,
    extras: _LocalInspectExtras,
    findings: list[PreflightFinding],
) -> None:
    """Flag uncached HF Hub IDs that look like missing local relative paths, or note offline unverified status."""
    if info.ref.kind != "hf_hub" or extras.hf_hub_cached:
        return
    first_seg = info.ref.path.split("/", 1)[0].lower()
    parent_dir = Path(info.ref.path).parent
    parent_exists_locally = str(parent_dir) not in {"", "."} and safe_path_is_dir(parent_dir)
    if parent_exists_locally:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="AMBIGUOUS_LOCAL_PATH_AS_HUB",
                message=(
                    f"{label} '{info.ref.path}' was parsed as a HuggingFace Hub repo ID, "
                    f"but local directory '{parent_dir}/' exists and '{info.ref.path}' was not found on disk."
                ),
                side=side,
                fix_hint=f"Verify that local checkpoint '{info.ref.path}' exists, or prefix local paths with './'.",
                details={"parent_dir": str(parent_dir), "raw": info.ref.raw},
            )
        )
    elif first_seg in _LOCAL_DIR_PREFIXES:
        findings.append(
            PreflightFinding(
                severity="warning",
                code="AMBIGUOUS_LOCAL_PATH_AS_HUB",
                message=(
                    f"{label} '{info.ref.path}' looks like a relative local path ('{first_seg}/...') "
                    "that was not found on disk and was classified as a HuggingFace Hub ID."
                ),
                side=side,
                fix_hint=f"If you meant a local checkpoint, check that '{info.ref.path}' exists (or prefix with './').",
                details={"first_segment": first_seg, "raw": info.ref.raw},
            )
        )
    else:
        findings.append(
            PreflightFinding(
                severity="info",
                code="HF_HUB_UNVERIFIED_OFFLINE",
                message=(
                    f"{label} '{info.ref.path}' is a HuggingFace Hub ID not present in the local HF cache; "
                    "existence and weights will be verified when loading."
                ),
                side=side,
            )
        )


def _check_side_weight_integrity(
    side: Literal["a", "b"],
    label: str,
    info: CheckpointInspectInfo,
    extras: _LocalInspectExtras,
    findings: list[PreflightFinding],
) -> None:
    """Report corrupt safetensors headers/offsets and missing shard files."""
    corrupt_items, missing_shards = _extract_attached_integrity_issues(info, extras)
    for bad_file, reason in corrupt_items:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="SAFETENSORS_CORRUPT",
                message=f"{label} safetensors file '{bad_file}' failed header integrity check: {reason}",
                side=side,
                fix_hint="Checkpoint appears half-written or truncated; finish saving or re-sync the shard.",
                details={"file": bad_file, "reason": reason},
            )
        )

    if missing_shards:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="MISSING_SHARD_FILES",
                message=(
                    f"{label} shard index references {len(missing_shards)} missing file(s): " + ", ".join(missing_shards[:5])
                ),
                side=side,
                fix_hint="Ensure all weight shard files listed in the index JSON are present in the checkpoint directory.",
                details={"missing_shards": missing_shards},
            )
        )


def _check_side_tokenizer_hazards(
    side: Literal["a", "b"],
    label: str,
    info: CheckpointInspectInfo,
    extras: _LocalInspectExtras,
    findings: list[PreflightFinding],
) -> None:
    """Flag double-BOS chat template hazards and pad_token_id == eos_token_id warnings."""
    if _has_double_bos_hazard(extras):
        findings.append(
            PreflightFinding(
                severity="warning",
                code="DOUBLE_BOS_HAZARD",
                message=(
                    f"{label} has add_bos_token=True while its chat_template also inserts a BOS token; "
                    "naive tokenization will prepend duplicate BOS tokens."
                ),
                side=side,
                fix_hint="Tokenize rendered chat prompts with `add_special_tokens=False`.",
            )
        )

    eos_ids = _normalize_token_id_set(info.eos_token_id)
    if info.pad_token_id is not None and eos_ids is not None and info.pad_token_id in eos_ids:
        findings.append(
            PreflightFinding(
                severity="warning",
                code="PAD_EQUALS_EOS_WARNING",
                message=(
                    f"{label} sets pad_token_id == eos_token_id ({info.pad_token_id}); "
                    "this commonly masks EOS loss during SFT and causes endless generation."
                ),
                side=side,
                fix_hint="Assign a distinct pad_token (or ensure EOS tokens are unmasked in training loss).",
                details={"pad_token_id": info.pad_token_id, "eos_token_id": info.eos_token_id},
            )
        )


def _check_side_lora_noop(
    side: Literal["a", "b"],
    label: str,
    info: CheckpointInspectInfo,
    findings: list[PreflightFinding],
) -> None:
    """Detect zero-scaling or all-zero lora_B silent no-op LoRA adapters."""
    if info.format != "lora_adapter":
        return
    if (info.lora_alpha is not None and info.lora_alpha == 0) or (info.lora_r is not None and info.lora_r == 0):
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="LORA_NOOP_ADAPTER",
                message=(
                    f"{label} is a silent no-op LoRA adapter "
                    f"(lora_alpha={info.lora_alpha}, r={info.lora_r} -> zero effective scaling)."
                ),
                side=side,
                fix_hint="Verify LoRA config (`lora_alpha > 0` and `r > 0`) before training/eval.",
                details={"lora_alpha": info.lora_alpha, "lora_r": info.lora_r},
            )
        )
    elif info.lora_b_max_abs is not None and info.lora_b_max_abs == 0.0:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="LORA_NOOP_ADAPTER",
                message=(
                    f"{label} LoRA adapter has all-zero lora_B weights (max_abs=0.0, l2_norm=0.0) — adapter is a silent no-op."
                ),
                side=side,
                fix_hint="Confirm LoRA parameters were trainable and updated before saving the adapter.",
                details={"lora_b_max_abs": info.lora_b_max_abs, "lora_b_l2_norm": info.lora_b_l2_norm},
            )
        )


def _check_cross_side_chat_template(
    info_a: CheckpointInspectInfo,
    info_b: CheckpointInspectInfo,
    findings: list[PreflightFinding],
) -> None:
    ct_presence_diff = (
        info_a.has_chat_template is not None
        and info_b.has_chat_template is not None
        and info_a.has_chat_template != info_b.has_chat_template
    )
    ct_hash_diff = (
        info_a.chat_template_hash is not None
        and info_b.chat_template_hash is not None
        and info_a.chat_template_hash != info_b.chat_template_hash
    )
    if ct_presence_diff or ct_hash_diff:
        findings.append(
            PreflightFinding(
                severity="warning",
                code="CHAT_TEMPLATE_MISMATCH",
                message=(
                    f"Chat template differs between Model A "
                    f"(present={info_a.has_chat_template}, hash={info_a.chat_template_hash}) and Model B "
                    f"(present={info_b.has_chat_template}, hash={info_b.chat_template_hash})."
                ),
                side="both",
                fix_hint="Confirm chat template drift is intentional; DiffLens will render with each model's template and flag prompt mismatches.",
                details={
                    "hash_a": info_a.chat_template_hash,
                    "hash_b": info_b.chat_template_hash,
                },
            )
        )


def _check_cross_side_eos_drift(
    info_a: CheckpointInspectInfo,
    info_b: CheckpointInspectInfo,
    extras_a: _LocalInspectExtras,
    extras_b: _LocalInspectExtras,
    findings: list[PreflightFinding],
) -> None:
    eos_a = _normalize_token_id_set(info_a.eos_token_id)
    eos_b = _normalize_token_id_set(info_b.eos_token_id)
    eos_id_drift = eos_a is not None and eos_b is not None and eos_a != eos_b
    eos_str_drift = (
        eos_a is None
        and eos_b is None
        and extras_a.eos_token_str is not None
        and extras_b.eos_token_str is not None
        and extras_a.eos_token_str != extras_b.eos_token_str
    )
    if eos_id_drift or eos_str_drift:
        eos_a_label = info_a.eos_token_id if info_a.eos_token_id is not None else extras_a.eos_token_str
        eos_b_label = info_b.eos_token_id if info_b.eos_token_id is not None else extras_b.eos_token_str
        findings.append(
            PreflightFinding(
                severity="warning",
                code="EOS_TOKEN_DRIFT",
                message=f"EOS/stop token drifted between Model A ({eos_a_label}) and Model B ({eos_b_label}).",
                side="both",
                fix_hint="Verify generation_config.json and tokenizer eos_token match your serving stop tokens.",
                details={"eos_a": info_a.eos_token_id, "eos_b": info_b.eos_token_id},
            )
        )


def _check_cross_side_vocab(
    info_a: CheckpointInspectInfo,
    info_b: CheckpointInspectInfo,
    findings: list[PreflightFinding],
) -> None:
    both_toks_inspected = _is_tokenizer_inspected(info_a) and _is_tokenizer_inspected(info_b)
    added_diff = both_toks_inspected and (set(info_a.added_tokens) != set(info_b.added_tokens))
    vocab_diff = info_a.vocab_size is not None and info_b.vocab_size is not None and info_a.vocab_size != info_b.vocab_size
    if vocab_diff or added_diff:
        only_b = sorted(set(info_b.added_tokens) - set(info_a.added_tokens))
        only_a = sorted(set(info_a.added_tokens) - set(info_b.added_tokens))
        findings.append(
            PreflightFinding(
                severity="warning",
                code="VOCAB_SIZE_MISMATCH",
                message=(
                    f"Vocabulary or added special tokens differ between A "
                    f"(vocab={info_a.vocab_size}, added={len(info_a.added_tokens)}) and B "
                    f"(vocab={info_b.vocab_size}, added={len(info_b.added_tokens)}). "
                    "DiffLens will score KL/flips over the shared vocabulary and track new-vocab probability mass."
                ),
                side="both",
                details={
                    "vocab_size_a": info_a.vocab_size,
                    "vocab_size_b": info_b.vocab_size,
                    "added_only_a": only_a[:10],
                    "added_only_b": only_b[:10],
                },
            )
        )


def _check_cross_side_lora_compatibility(
    ref_a: ModelRef,
    ref_b: ModelRef,
    info_a: CheckpointInspectInfo,
    info_b: CheckpointInspectInfo,
    extras_a: _LocalInspectExtras,
    extras_b: _LocalInspectExtras,
    base_model: str | None,
    findings: list[PreflightFinding],
) -> bool:
    """Check LoRA base matching and hot-swap eligibility; returns True when eligible."""
    a_is_lora = info_a.format == "lora_adapter"
    b_is_lora = info_b.format == "lora_adapter"
    if not (a_is_lora or b_is_lora):
        return False

    rev_a_base = (info_a.adapter_base_revision or extras_a.adapter_base_revision) if a_is_lora else (ref_a.revision or None)
    rev_b_base = (info_b.adapter_base_revision or extras_b.adapter_base_revision) if b_is_lora else (ref_b.revision or None)

    def _hot_swap_block_reasons(*, check_revisions: bool = True) -> list[str]:
        reasons: list[str] = []
        bias_a = info_a.lora_bias or extras_a.lora_bias
        bias_b = info_b.lora_bias or extras_b.lora_bias
        if a_is_lora:
            if info_a.lora_modules_to_save:
                reasons.append(f"Model A sets modules_to_save={info_a.lora_modules_to_save}")
            if bias_a and bias_a != "none":
                reasons.append(f"Model A sets LoRA bias='{bias_a}'")
        if b_is_lora:
            if info_b.lora_modules_to_save:
                reasons.append(f"Model B sets modules_to_save={info_b.lora_modules_to_save}")
            if bias_b and bias_b != "none":
                reasons.append(f"Model B sets LoRA bias='{bias_b}'")
        if check_revisions and rev_a_base != rev_b_base:
            reasons.append(f"base revisions differ (A={rev_a_base!r} vs B={rev_b_base!r})")
        return reasons

    def _match_lora_base(
        base_id: str,
        other_path: str,
        other_raw: str | None,
        *,
        rev_base: str | None,
        rev_other: str | None,
    ) -> Literal["same", "different_revision", "different"]:
        res = compare_model_identities(base_id, other_path, rev_a=rev_base, rev_b=rev_other)
        if res == "different" and other_raw and other_raw != other_path:
            res = compare_model_identities(base_id, other_raw, rev_a=rev_base, rev_b=rev_other)
        return res

    def _record_hot_swap_decision(eligible_message: str, *, check_revisions: bool = False) -> bool:
        blockers = _hot_swap_block_reasons(check_revisions=check_revisions)
        if blockers:
            findings.append(
                PreflightFinding(
                    severity="info",
                    code="LORA_HOT_SWAP_DISABLED",
                    message=f"Single-base LoRA hot-swap disabled; loading separate models because {'; '.join(blockers)}.",
                    side="both",
                )
            )
            return False
        findings.append(
            PreflightFinding(
                severity="info",
                code="LORA_HOT_SWAP_ELIGIBLE",
                message=eligible_message,
                side="both",
            )
        )
        return True

    if a_is_lora and b_is_lora:
        if info_a.base_model_name_or_path and info_b.base_model_name_or_path:
            match = _match_lora_base(
                info_a.base_model_name_or_path,
                info_b.base_model_name_or_path,
                None,
                rev_base=rev_a_base,
                rev_other=rev_b_base,
            )
            if match == "same":
                return _record_hot_swap_decision(
                    f"Model A and Model B are LoRA adapters sharing base model "
                    f"'{info_a.base_model_name_or_path}' — eligible for single-base LoRA hot-swap."
                )
            if match == "different_revision":
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="LORA_BASE_REVISION_MISMATCH",
                        message=(
                            f"LoRA Model A and Model B target the same base repo, but at different revisions "
                            f"('{info_a.base_model_name_or_path}' vs '{info_b.base_model_name_or_path}'); "
                            "loading separate models."
                        ),
                        side="both",
                        fix_hint="Align both adapters to the same base revision to share a single base load.",
                    )
                )
            else:
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="LORA_BASE_MISMATCH",
                        message=(
                            f"LoRA Model A base ('{info_a.base_model_name_or_path}') differs from "
                            f"LoRA Model B base ('{info_b.base_model_name_or_path}'); cannot share a single base."
                        ),
                        side="both",
                        fix_hint="Ensure both adapters target the same base checkpoint, or expect separate base loads.",
                    )
                )
        elif base_model:
            return _record_hot_swap_decision(
                f"Both LoRA adapters will share explicit base model '{base_model}' via hot-swap.",
                check_revisions=True,
            )
        return False

    if b_is_lora and not a_is_lora:
        b_base = info_b.base_model_name_or_path
        if b_base:
            match = _match_lora_base(b_base, ref_a.path, ref_a.raw, rev_base=rev_b_base, rev_other=rev_a_base)
            if match == "same":
                return _record_hot_swap_decision(
                    f"Model B is a LoRA adapter on Model A ('{b_base}') — eligible for single-base LoRA hot-swap (halves VRAM)."
                )
            if match == "different_revision":
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="LORA_BASE_REVISION_MISMATCH",
                        message=(
                            f"Model B LoRA targets the same repo as Model A ('{b_base}'), "
                            f"but at a different revision than Model A ('{ref_a.path}'); loading separate models."
                        ),
                        side="b",
                        fix_hint="Use the same revision for Model A and the LoRA base to share one base load.",
                    )
                )
            else:
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="LORA_BASE_MISMATCH",
                        message=(f"Model B LoRA base_model_name_or_path ('{b_base}') does not match Model A ('{ref_a.path}')."),
                        side="b",
                        fix_hint="Diff the LoRA adapter against its actual base model or pass `--base` explicitly.",
                    )
                )
        return False

    a_base = info_a.base_model_name_or_path
    if a_base:
        match = _match_lora_base(a_base, ref_b.path, ref_b.raw, rev_base=rev_a_base, rev_other=rev_b_base)
        if match == "same":
            return _record_hot_swap_decision(
                f"Model A is a LoRA adapter on Model B ('{a_base}') — eligible for single-base LoRA hot-swap (halves VRAM)."
            )
        if match == "different_revision":
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="LORA_BASE_REVISION_MISMATCH",
                    message=(
                        f"Model A LoRA targets the same repo as Model B ('{a_base}'), "
                        f"but at a different revision than Model B ('{ref_b.path}'); loading separate models."
                    ),
                    side="a",
                    fix_hint="Use the same revision for Model B and the LoRA base to share one base load.",
                )
            )
        else:
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="LORA_BASE_MISMATCH",
                    message=f"Model A LoRA base_model_name_or_path ('{a_base}') does not match Model B ('{ref_b.path}').",
                    side="a",
                    fix_hint="Diff the LoRA adapter against its actual base model or pass `--base` explicitly.",
                )
            )
    return False


def _build_vram_remedies(
    gpus: list[GpuInfo],
    selected_gpu: GpuInfo,
    peak_dual: float,
    peak_seq: float,
    dtype: str,
    allow_sequential_remedy: bool,
) -> list[RemedyOption]:
    remedies: list[RemedyOption] = []
    usable_selected = _usable_vram_gb(selected_gpu)

    if allow_sequential_remedy and peak_seq <= usable_selected:
        remedies.append(
            RemedyOption(
                flag="--sequential",
                preserves_measurement=True,
                note=(
                    f"Run Model A then Model B sequentially (~{peak_seq:.1f} GB peak <= "
                    f"{usable_selected:.1f} GB usable on GPU {selected_gpu.index}); "
                    "gives the same answers, and scores that can differ slightly from rounding."
                ),
            )
        )

    for alt in sorted(gpus, key=lambda g: -g.free_vram_gb):
        if alt.index == selected_gpu.index:
            continue
        alt_usable = _usable_vram_gb(alt)
        if alt_usable >= peak_dual:
            remedies.append(
                RemedyOption(
                    flag=f"--gpu {alt.index}",
                    preserves_measurement=True,
                    note=(
                        f"Use GPU {alt.index} ({alt.name}) with {alt.free_vram_gb:.1f} GB free "
                        f"({alt_usable:.1f} GB usable >= {peak_dual:.1f} GB dual peak)."
                    ),
                )
            )
        elif alt_usable >= peak_seq:
            remedies.append(
                RemedyOption(
                    flag=f"--gpu {alt.index} --sequential",
                    preserves_measurement=True,
                    note=(
                        f"Use GPU {alt.index} ({alt.name}) sequentially with {alt.free_vram_gb:.1f} GB free "
                        f"({alt_usable:.1f} GB usable >= {peak_seq:.1f} GB sequential peak)."
                    ),
                )
            )

    dt_lower = dtype.lower()
    if dt_lower in {"fp32", "float32"}:
        remedies.append(
            RemedyOption(
                flag="--dtype fp16",
                preserves_measurement=False,
                note="Halves memory footprint (~2.2 B/param) but changes precision from fp32.",
            )
        )

    return remedies


def _plan_execution_and_vram(
    info_a: CheckpointInspectInfo,
    info_b: CheckpointInspectInfo,
    gpus: list[GpuInfo],
    *,
    exec_host: str | None,
    dtype: str,
    gpu_index: int | None,
    sequential: bool,
    lora_hot_swap_eligible: bool,
    findings: list[PreflightFinding],
) -> tuple[ExecutionPlan, list[GpuInfo], StructuredError | None]:
    """Select GPU, verify VRAM headroom, and build the execution plan and any VRAM error."""
    a_vram_unknown = (
        info_a.exists
        and info_a.format not in {"unknown", "fsdp_unmerged", "deepspeed_unmerged"}
        and info_a.estimated_vram_gb is None
    )
    b_vram_unknown = (
        info_b.exists
        and info_b.format not in {"unknown", "fsdp_unmerged", "deepspeed_unmerged"}
        and info_b.estimated_vram_gb is None
    )
    vram_unknown = a_vram_unknown or b_vram_unknown
    unknown_vram_sides: list[Literal["a", "b"]] = [
        side_key for side_key, is_unk in (("a", a_vram_unknown), ("b", b_vram_unknown)) if is_unk
    ]
    estimate_partial = vram_unknown
    unknown_label = ""
    if vram_unknown:
        if a_vram_unknown and b_vram_unknown:
            unknown_label = "Model A and Model B"
            unknown_side: Literal["a", "b", "both"] = "both"
        elif a_vram_unknown:
            unknown_label = "Model A"
            unknown_side = "a"
        else:
            unknown_label = "Model B"
            unknown_side = "b"
        findings.append(
            PreflightFinding(
                severity="warning",
                code="VRAM_ESTIMATE_UNKNOWN",
                message=f"Could not determine weight size for {unknown_label}; VRAM safety cannot be guaranteed.",
                side=unknown_side,
                fix_hint="Verify GPU VRAM headroom manually before running, or pass --sequential if VRAM is tight.",
            )
        )

    est_a = info_a.estimated_vram_gb or 0.0
    est_b = info_b.estimated_vram_gb or 0.0
    partial_prefix = (
        f"Partial memory estimate ({unknown_label} size unknown)"
        if (vram_unknown and (est_a > 0.0 or est_b > 0.0))
        else f"VRAM size unknown ({unknown_label})"
    )
    peak_lora = round(max(est_a, est_b) + 0.2, 2) if (est_a > 0.0 or est_b > 0.0) else 0.0
    peak_seq = round(max(est_a, est_b), 2)
    peak_dual = round(est_a + est_b, 2)

    vram_error: StructuredError | None = None
    gpus = [g.model_copy(update={"usable_vram_gb": _usable_vram_gb(g)}) for g in gpus]

    selected_gpu: GpuInfo | None = None
    if gpus:
        if gpu_index is not None:
            matching = [g for g in gpus if g.index == gpu_index]
            if matching:
                selected_gpu = matching[0]
            else:
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="GPU_NOT_FOUND",
                        message=f"Requested --gpu {gpu_index} not found (available indices: {[g.index for g in gpus]}).",
                        side="both",
                        fix_hint=f"Pass one of the available GPU indices: {[g.index for g in gpus]}.",
                    )
                )
                selected_gpu = max(gpus, key=lambda g: g.free_vram_gb)
        else:
            selected_gpu = max(gpus, key=lambda g: g.free_vram_gb)

    if selected_gpu is None:
        if lora_hot_swap_eligible:
            plan = ExecutionPlan(
                strategy="lora_hot_swap",
                host=exec_host,
                device="cpu",
                gpu_index=None,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_lora,
                requested_peak_vram_gb=peak_lora,
                free_vram_gb=None,
                usable_vram_gb=None,
                safe=not vram_unknown,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=(
                    f"{partial_prefix} — verify memory headroom manually (no GPU detected; running on CPU)."
                    if vram_unknown
                    else "No local GPU detected; single-base LoRA hot-swap will run on CPU."
                ),
            )
        else:
            requested_cpu_peak = peak_seq if sequential else peak_dual
            plan = ExecutionPlan(
                strategy="cpu",
                host=exec_host,
                device="cpu",
                gpu_index=None,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=requested_cpu_peak,
                requested_peak_vram_gb=requested_cpu_peak,
                free_vram_gb=None,
                usable_vram_gb=None,
                safe=not vram_unknown,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=(
                    f"{partial_prefix} — verify memory headroom manually (no GPU detected; running on CPU)."
                    if vram_unknown
                    else "No GPU detected; running on CPU."
                ),
            )
        return plan, gpus, None

    device = f"cuda:{selected_gpu.index}" if selected_gpu.backend == "cuda" else "mps"
    usable = _usable_vram_gb(selected_gpu)

    if lora_hot_swap_eligible:
        fits = (not vram_unknown) and (peak_lora <= usable)
        known_exceeds = peak_lora > usable
        remedies = (
            _build_vram_remedies(
                gpus,
                selected_gpu,
                peak_dual=peak_lora,
                peak_seq=peak_lora,
                dtype=dtype,
                allow_sequential_remedy=False,
            )
            if known_exceeds
            else []
        )
        if known_exceeds:
            vram_error = StructuredError(
                error_code="VRAM_INSUFFICIENT",
                message=(
                    f"Single-base LoRA hot-swap needs ~{peak_lora:.1f} GB VRAM, exceeding "
                    f"safe usable budget of {usable:.1f} GB on GPU {selected_gpu.index} "
                    f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin)."
                ),
                recoverable=True,
                details={
                    "strategy": "lora_hot_swap",
                    "estimated_peak_vram_gb": peak_lora,
                    "free_vram_gb": selected_gpu.free_vram_gb,
                    "usable_vram_gb": usable,
                    "gpu_index": selected_gpu.index,
                },
                remedies=remedies,
            )
            plan_note = f"LoRA hot-swap (~{peak_lora:.1f} GB) exceeds usable VRAM ({usable:.1f} GB) on {device}."
        elif vram_unknown:
            plan_note = f"{partial_prefix} — verify GPU headroom manually ({selected_gpu.free_vram_gb:.1f} GB free on {device})."
        else:
            plan_note = f"Single-base LoRA hot-swap fits (~{peak_lora:.1f} GB <= {usable:.1f} GB usable on {device})."
        plan = ExecutionPlan(
            strategy="lora_hot_swap",
            host=exec_host,
            device=device,
            gpu_index=selected_gpu.index,
            dtype=dtype,
            estimated_model_a_gb=est_a,
            estimated_model_b_gb=est_b,
            estimated_peak_vram_gb=peak_lora,
            requested_peak_vram_gb=peak_lora,
            free_vram_gb=selected_gpu.free_vram_gb,
            usable_vram_gb=usable,
            safe=fits,
            estimate_partial=estimate_partial,
            unknown_vram_sides=unknown_vram_sides,
            note=plan_note,
            remedies=remedies,
        )
        return plan, gpus, vram_error

    if sequential:
        fits = (not vram_unknown) and (peak_seq <= usable)
        known_exceeds = peak_seq > usable
        remedies = (
            _build_vram_remedies(
                gpus,
                selected_gpu,
                peak_dual=peak_dual,
                peak_seq=peak_seq,
                dtype=dtype,
                allow_sequential_remedy=False,
            )
            if known_exceeds
            else []
        )
        if known_exceeds:
            vram_error = StructuredError(
                error_code="VRAM_INSUFFICIENT",
                message=(
                    f"Sequential load needs ~{peak_seq:.1f} GB VRAM, exceeding safe usable budget "
                    f"of {usable:.1f} GB on GPU {selected_gpu.index} "
                    f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin)."
                ),
                recoverable=True,
                details={
                    "strategy": "sequential",
                    "estimated_peak_vram_gb": peak_seq,
                    "free_vram_gb": selected_gpu.free_vram_gb,
                    "usable_vram_gb": usable,
                    "gpu_index": selected_gpu.index,
                },
                remedies=remedies,
            )
            plan_note = f"Sequential load (~{peak_seq:.1f} GB) exceeds usable VRAM ({usable:.1f} GB) on {device}."
        elif vram_unknown:
            plan_note = f"{partial_prefix} — verify GPU headroom manually ({selected_gpu.free_vram_gb:.1f} GB free on {device})."
        else:
            plan_note = f"Sequential load fits (~{peak_seq:.1f} GB <= {usable:.1f} GB usable on {device})."
        plan = ExecutionPlan(
            strategy="sequential",
            host=exec_host,
            device=device,
            gpu_index=selected_gpu.index,
            dtype=dtype,
            estimated_model_a_gb=est_a,
            estimated_model_b_gb=est_b,
            estimated_peak_vram_gb=peak_seq,
            requested_peak_vram_gb=peak_seq,
            free_vram_gb=selected_gpu.free_vram_gb,
            usable_vram_gb=usable,
            safe=fits,
            estimate_partial=estimate_partial,
            unknown_vram_sides=unknown_vram_sides,
            note=plan_note,
            remedies=remedies,
        )
        return plan, gpus, vram_error

    if peak_dual <= usable:
        if vram_unknown:
            plan = ExecutionPlan(
                strategy="dual",
                host=exec_host,
                device=device,
                gpu_index=selected_gpu.index,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_dual,
                requested_peak_vram_gb=peak_dual,
                free_vram_gb=selected_gpu.free_vram_gb,
                usable_vram_gb=usable,
                safe=False,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=(f"{partial_prefix} — verify GPU headroom manually ({selected_gpu.free_vram_gb:.1f} GB free on {device})."),
            )
        else:
            plan = ExecutionPlan(
                strategy="dual",
                host=exec_host,
                device=device,
                gpu_index=selected_gpu.index,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_dual,
                requested_peak_vram_gb=peak_dual,
                free_vram_gb=selected_gpu.free_vram_gb,
                usable_vram_gb=usable,
                safe=True,
                estimate_partial=False,
                unknown_vram_sides=[],
                note=f"Dual load fits (~{peak_dual:.1f} GB <= {usable:.1f} GB usable on {device}).",
            )
        return plan, gpus, None

    seq_fits = (not vram_unknown) and (peak_seq <= usable)
    remedies = _build_vram_remedies(
        gpus,
        selected_gpu,
        peak_dual=peak_dual,
        peak_seq=peak_seq,
        dtype=dtype,
        allow_sequential_remedy=True,
    )
    extra_msg = (
        f" Sequential mode (~{peak_seq:.1f} GB) fits — pass `--sequential` to preserve exact measurements."
        if seq_fits
        else f" Even sequential mode (~{peak_seq:.1f} GB) exceeds usable VRAM on GPU {selected_gpu.index}."
    )
    vram_error = StructuredError(
        error_code="VRAM_INSUFFICIENT",
        message=(
            f"Dual load needs ~{peak_dual:.1f} GB VRAM, exceeding safe usable budget "
            f"of {usable:.1f} GB on GPU {selected_gpu.index} "
            f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin).{extra_msg}"
        ),
        recoverable=True,
        details={
            "strategy": "sequential" if seq_fits else "dual",
            "dual_peak_vram_gb": peak_dual,
            "sequential_peak_vram_gb": peak_seq,
            "sequential_fits": seq_fits,
            "free_vram_gb": selected_gpu.free_vram_gb,
            "usable_vram_gb": usable,
            "gpu_index": selected_gpu.index,
        },
        remedies=remedies,
    )
    plan = ExecutionPlan(
        strategy="sequential" if seq_fits else "dual",
        host=exec_host,
        device=device,
        gpu_index=selected_gpu.index,
        dtype=dtype,
        estimated_model_a_gb=est_a,
        estimated_model_b_gb=est_b,
        estimated_peak_vram_gb=peak_seq if seq_fits else peak_dual,
        requested_peak_vram_gb=peak_dual,
        free_vram_gb=selected_gpu.free_vram_gb,
        usable_vram_gb=usable,
        safe=False,
        estimate_partial=estimate_partial,
        unknown_vram_sides=unknown_vram_sides,
        note=(
            f"Dual load (~{peak_dual:.1f} GB) exceeds usable VRAM ({usable:.1f} GB on {device}); "
            + (
                f"sequential (~{peak_seq:.1f} GB) fits — pass --sequential."
                if seq_fits
                else f"sequential (~{peak_seq:.1f} GB) also exceeds usable VRAM."
            )
        ),
        remedies=remedies,
    )
    return plan, gpus, vram_error
