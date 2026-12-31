"""Core Pydantic schemas for DiffLens runs, preflight, token diffs, internals, and errors."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _new_annotation_id() -> str:
    return f"ann_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Model specification & execution plan
# ---------------------------------------------------------------------------


class ModelRef(BaseModel):
    """Parsed reference to a local, HuggingFace Hub, or remote SSH checkpoint."""

    raw: str
    kind: Literal["local", "hf_hub", "ssh"]
    host: str | None = None  # SSH host alias from ~/.ssh/config or hostname
    path: str  # Local path, remote path, or HF repo ID
    base_model: str | None = None  # Optional explicit or detected base model for LoRA
    is_lora: bool = False
    revision: str | None = None


class RemedyOption(BaseModel):
    flag: str
    preserves_measurement: bool
    note: str


class StructuredError(BaseModel):
    error_code: str
    message: str
    recoverable: bool = True
    details: dict[str, Any] = Field(default_factory=dict)
    remedies: list[RemedyOption] = Field(default_factory=list)


def compute_usable_vram_gb(free_vram_gb: float) -> float:
    """Safe usable memory budget after leaving max(10% of free memory, 1.5 GB) headroom.

    On CUDA, this is free dedicated VRAM minus the safety margin. On Apple Silicon MPS,
    `free_vram_gb` is capped at Metal's recommended working set (~75% of unified RAM minus
    current MPS allocations) and grounded in OS available/reclaimable unified memory, so
    `usable_vram_gb` is the safe slice of that unified-memory budget left for DiffLens after
    reserving headroom for macOS, other apps, and PyTorch allocator/KV-cache spikes.
    """
    margin = max(free_vram_gb * 0.10, 1.5)
    return round(max(0.0, free_vram_gb - margin), 2)


class GpuInfo(BaseModel):
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    used_vram_gb: float = 0.0
    usable_vram_gb: float | None = None
    backend: Literal["cuda", "mps", "cpu"] = "cuda"


class ExecutionPlan(BaseModel):
    strategy: Literal["dual", "lora_hot_swap", "sequential", "cpu"]
    host: str | None = None
    device: str = "cpu"
    gpu_index: int | None = None
    dtype: str = "bf16"
    estimated_model_a_gb: float = 0.0
    estimated_model_b_gb: float = 0.0
    estimated_peak_vram_gb: float = 0.0
    requested_peak_vram_gb: float | None = None
    free_vram_gb: float | None = None
    usable_vram_gb: float | None = None
    safe: bool = True
    estimate_partial: bool = False
    unknown_vram_sides: list[Literal["a", "b"]] = Field(default_factory=list)
    note: str = ""
    remedies: list[RemedyOption] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


class PreflightFinding(BaseModel):
    severity: Literal["fatal", "warning", "info"]
    code: str
    message: str
    side: Literal["a", "b", "both"] = "both"
    fix_hint: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CheckpointInspectInfo(BaseModel):
    ref: ModelRef
    exists: bool = False
    format: Literal[
        "hf_safetensors", "hf_pytorch", "lora_adapter", "fsdp_unmerged", "deepspeed_unmerged", "hf_hub", "unknown"
    ] = "unknown"
    architecture: str | None = None
    model_type: str | None = None
    num_hidden_layers: int | None = None
    hidden_size: int | None = None
    vocab_size: int | None = None
    estimated_params_b: float | None = None
    estimated_vram_gb: float | None = None
    has_chat_template: bool | None = None
    chat_template_hash: str | None = None
    bos_token_id: int | list[int] | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    added_tokens: list[str] = Field(default_factory=list)
    tokenizer_inspected: bool | None = None
    base_model_name_or_path: str | None = None
    lora_r: int | None = None
    lora_alpha: float | None = None
    lora_target_modules: list[str] = Field(default_factory=list)
    lora_modules_to_save: list[str] = Field(default_factory=list)
    lora_bias: str | None = None
    adapter_base_revision: str | None = None
    lora_b_max_abs: float | None = None
    lora_b_l2_norm: float | None = None
    fingerprint: str | None = None


class PreflightReport(BaseModel):
    ok: bool
    elapsed_sec: float = 0.0
    model_a: CheckpointInspectInfo
    model_b: CheckpointInspectInfo
    findings: list[PreflightFinding] = Field(default_factory=list)
    execution_plan: ExecutionPlan | None = None
    gpus: list[GpuInfo] = Field(default_factory=list)
    vram_error: StructuredError | None = None

    @property
    def has_fatal(self) -> bool:
        return any(f.severity == "fatal" for f in self.findings)


# ---------------------------------------------------------------------------
# Suite, prompts, checks, config
# ---------------------------------------------------------------------------


class CheckSpec(BaseModel):
    type: Literal[
        "json",
        "regex",
        "contains",
        "not_contains",
        "stop_reason",
        "max_length",
        "min_length",
        "exact_match",
    ]
    pattern: str | None = None
    value: str | int | None = None
    disallow: list[str] = Field(default_factory=list)
    case_sensitive: bool = False
    name: str | None = None


class PromptItem(BaseModel):
    id: str
    prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    tag: Literal["target", "guard", "neutral"] = "guard"
    category: str | None = None
    checks: list[CheckSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def display_prompt(self) -> str:
        if self.prompt is not None:
            return self.prompt
        if self.messages:
            parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in self.messages]
            return "\n".join(parts)
        return ""


class SamplingConfig(BaseModel):
    mode: Literal["greedy", "sampled"] = "greedy"
    k: int = 1
    temperature: float = 0.6
    top_p: float = 0.95
    seed: int = 42
    max_new_tokens: int = 256


class ThresholdConfig(BaseModel):
    max_guard_regressions: int = 0
    confident_flip_margin: float = 0.15  # Min (p1 - p2) in model A to count as confident flip
    confident_flip_min_prob_delta: float = 0.10


class MeasureValue(BaseModel):
    a: StrictBool | StrictInt | StrictFloat | StrictStr | None = None
    b: StrictBool | StrictInt | StrictFloat | StrictStr | None = None
    why_a: str = ""
    why_b: str = ""
    change: Literal["worse", "better", "same", "changed"] | None = None


class MeasureSummary(BaseModel):
    a: float | dict[str, int] | None = None
    b: float | dict[str, int] | None = None
    compared: int = 0
    worse: int = 0
    improved: int = 0
    same: int = 0
    changed: int = 0
    missing: int = 0


class Measure(BaseModel):
    name: str
    rule: str | None = None
    ask: str | None = None
    kind: Literal["number", "yes_no", "choice"] = "number"
    scale: list[StrictInt | StrictFloat] | None = None
    choices: list[str] | None = None
    better: str | None = None
    margin: StrictInt | StrictFloat = 0
    values: dict[str, MeasureValue] = Field(default_factory=dict)
    summary: MeasureSummary = Field(default_factory=MeasureSummary)


class DiffLensConfig(BaseModel):
    suite: str | None = None
    checks: dict[str, CheckSpec] = Field(default_factory=dict)
    measures: dict[str, str | dict[str, Any]] = Field(default_factory=dict)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)

    @field_validator("measures")
    @classmethod
    def _validate_measures(cls, raw: dict[str, str | dict[str, Any]]) -> dict[str, str | dict[str, Any]]:
        if not raw:
            return raw
        from difflens.measures import parse_measure

        seen: set[str] = set()
        for key, spec in raw.items():
            if not isinstance(key, str):
                raise ValueError("Measure names in difflens.yaml must be strings.")
            norm = key.strip().lower()
            if norm in seen:
                raise ValueError(f"Duplicate measure name '{key}' (names are unique without regard to case).")
            seen.add(norm)
            if isinstance(spec, str):
                parse_measure({"name": key, "rule": spec})
            elif isinstance(spec, dict):
                if "name" in spec and spec["name"] is not None and str(spec["name"]).strip() != key.strip():
                    raise ValueError(f"Measure '{key}' cannot specify a different name '{spec['name']}'.")
                parse_measure({**spec, "name": key})
            else:
                raise ValueError(f"Measure '{key}' must be a rule string or a mapping of fields.")
        return raw


# ---------------------------------------------------------------------------
# Diff results, token metrics, X-ray internals
# ---------------------------------------------------------------------------


class CheckOutcome(BaseModel):
    name: str
    passed: bool
    detail: str = ""
    error: bool = False  # The check itself is invalid (for example a bad regex), so `passed` says nothing about the model


class SegmentSpan(BaseModel):
    kind: Literal["think", "answer", "tool"]
    text: str
    start_char: int
    end_char: int
    token_start: int | None = None
    token_end: int | None = None
    mean_kl: float | None = None
    max_kl: float | None = None
    kl_sparkline: list[float] = Field(default_factory=list)


class TokenCandidate(BaseModel):
    token_id: int
    token_text: str
    prob: float
    logit: float | None = None
    rank: int


class TokenDiff(BaseModel):
    pos: int  # 0-based position in completion
    token_id: int
    token_text: str
    segment: Literal["think", "answer", "tool"] = "answer"
    kl: float
    js: float = 0.0
    prob_a: float
    prob_b: float
    top1_id_a: int
    top1_text_a: str
    top1_prob_a: float
    top1_id_b: int
    top1_text_b: str
    top1_prob_b: float
    rank_of_a_top1_in_b: int | None = None
    rank_of_b_top1_in_a: int | None = None
    margin_a: float = 0.0  # p1 - p2 in Model A
    is_rank1_flip: bool = False
    is_confident_flip: bool = False
    top_k_a: list[TokenCandidate] = Field(default_factory=list)
    top_k_b: list[TokenCandidate] = Field(default_factory=list)
    new_vocab_mass_a: float = 0.0
    new_vocab_mass_b: float = 0.0
    oov_side: Literal["a", "b", "both", "none"] = "none"  # Model(s) whose vocabulary does not have `token_id`


class TopKDeltaItem(BaseModel):
    token_id: int
    token_text: str
    prob_a: float
    prob_b: float
    rank_a: int | None = None
    rank_b: int | None = None
    logit_a: float | None = None
    logit_b: float | None = None
    delta_logit: float | None = None


class LayerLensPoint(BaseModel):
    layer: int
    logit_a_token_a: float
    logit_a_token_b: float
    logit_b_token_a: float
    logit_b_token_b: float
    # Delta Logit Lens: (logit_B(tok_B) - logit_B(tok_A)) - (logit_A(tok_B) - logit_A(tok_A))
    delta_logit_diff: float
    top_promoted_token: str | None = None
    top_promoted_delta: float | None = None
    top_demoted_token: str | None = None
    top_demoted_delta: float | None = None


class LayerResidualPoint(BaseModel):
    layer: int
    norm_a: float
    norm_b: float
    l2_delta: float
    cosine_sim: float | None = None


class LayerDLAPoint(BaseModel):
    layer: int
    attn_delta_logit: float | None = None
    mlp_delta_logit: float | None = None
    total_delta_logit: float | None = None
    component_kind_a: str | None = None
    component_kind_b: str | None = None


class TokenInternals(BaseModel):
    token_ref: str  # e.g. "p3.b.t42"
    prompt_id: str
    side: Literal["a", "b"] = "b"
    token_pos: int
    evidence_type: Literal["observational"] = "observational"
    token_a_id: int
    token_a_text: str
    token_b_id: int
    token_b_text: str
    num_layers_a: int | None = None
    num_layers_b: int | None = None
    layer_count_mismatch: bool = False
    lens_available: bool = True
    lens_unavailable_reason: str | None = None
    lens_last_layer_error: float | None = None
    top_k_delta: list[TopKDeltaItem] = Field(default_factory=list)
    delta_logit_lens: list[LayerLensPoint] = Field(default_factory=list)
    inflection_layer: int | None = (
        None  # Earliest layer from which A and B continuously favor opposite tokens through the final layer
    )
    largest_step_layer: int | None = None  # Layer with the largest one-layer change of the logit gap
    inflection_summary: str = ""
    inflection_rule_version: int | None = None
    _legacy_inflection: dict[str, Any] | None = PrivateAttr(default=None)
    residual_shift: list[LayerResidualPoint] = Field(default_factory=list)
    block_dla: list[LayerDLAPoint] = Field(default_factory=list)
    dla_available: bool = True
    dla_unavailable_reason: str | None = None
    dla_residual_rel_error: float | None = None
    dla_summary: str = ""
    peak_layer_band: list[int] = Field(default_factory=list)
    # Input positions where a side got a substitute token because it has no embedding for the real one
    oov_input_tokens_a: int = 0
    oov_input_tokens_b: int = 0


class RebranchResult(BaseModel):
    token_ref: str
    forced_token_id: int
    forced_token_text: str
    continuation_a: str
    continuation_b: str
    stop_reason_a: Literal["eos", "max_tokens", "loop", "unknown"] = "unknown"
    stop_reason_b: Literal["eos", "max_tokens", "loop", "unknown"] = "unknown"
    tokens_generated_a: int = 0
    tokens_generated_b: int = 0
    oov_input_tokens_a: int = 0
    oov_input_tokens_b: int = 0


class PromptDiffResult(BaseModel):
    prompt_id: str
    tag: Literal["target", "guard", "neutral"] = "guard"
    category: str | None = None
    prompt_text: str
    original_prompt: PromptItem | None = None
    error: str | None = None  # Set when this prompt could not run; all measurements are then empty
    rendered_prompt_a: str | None = None
    rendered_prompt_b: str | None = None
    rendered_prompt_match: bool = True
    prompt_token_count_a: int = 0
    prompt_token_count_b: int = 0

    # Free-run outputs
    text_a: str = ""
    text_b: str = ""
    stop_reason_a: Literal["eos", "max_tokens", "loop", "unknown"] = "unknown"
    stop_reason_b: Literal["eos", "max_tokens", "loop", "unknown"] = "unknown"
    token_count_a: int = 0
    token_count_b: int = 0
    segments_a: list[SegmentSpan] = Field(default_factory=list)
    segments_b: list[SegmentSpan] = Field(default_factory=list)

    # Multi-sample k stats
    k_samples: int = 1
    pass_count_a: int | None = None
    pass_count_b: int | None = None
    sample_caution: str | None = None

    # Checks
    checks_a: list[CheckOutcome] = Field(default_factory=list)
    checks_b: list[CheckOutcome] = Field(default_factory=list)
    passed_a: bool | None = None
    passed_b: bool | None = None
    check_delta: Literal["pass->fail", "fail->pass", "pass->pass", "fail->fail", "none"] = "none"

    # Lockstep metrics (exact raw token IDs)
    lockstep_source: Literal["a", "b", "none"] = "none"
    lockstep_tokens: list[TokenDiff] = Field(default_factory=list)
    confident_flips: int = 0
    rank1_flips: int = 0
    mean_kl: float = 0.0
    max_kl: float = 0.0
    answer_mean_kl: float = 0.0
    think_mean_kl: float | None = None
    calibrated_divergence: float = 0.0  # ratio relative to noise floor
    noise_floor_kl: float = 0.0
    has_non_finite_logits: bool = False
    non_finite_side: Literal["a", "b", "both", "none"] = "none"
    oov_input_tokens_a: int = 0
    oov_input_tokens_b: int = 0
    lockstep_caution: str | None = None

    # Fingerprints of the local checkpoints that produced this result
    checkpoint_fingerprint_a: str | None = None
    checkpoint_fingerprint_b: str | None = None

    # Raw token IDs for exact teacher forcing / rebranching / snippet export
    prompt_token_ids: list[int] = Field(default_factory=list)
    prompt_token_ids_a: list[int] = Field(default_factory=list)
    prompt_token_ids_b: list[int] = Field(default_factory=list)
    completion_token_ids_a: list[int] = Field(default_factory=list)
    completion_token_ids_b: list[int] = Field(default_factory=list)

    # Precomputed internals for top-N diverged tokens (and per-token errors if any failed)
    internals: dict[str, TokenInternals] = Field(default_factory=dict)
    internals_errors: dict[str, str] = Field(default_factory=dict)

    # Triage ranking score (higher = show first)
    triage_score: float = 0.0


class Annotation(BaseModel):
    id: str = Field(default_factory=_new_annotation_id)
    prompt_id: str
    label: Literal["expected_change", "regression", "noise", "investigate", "other"] = "expected_change"
    note: str = ""
    author: str = "user"
    created_at: str = Field(default_factory=utcnow_iso)


class RunProgress(BaseModel):
    stage: Literal["queued", "preflight", "loading", "running", "internals", "completed", "failed", "cancelled"] = "queued"
    message: str = ""
    completed_prompts: int = 0
    total_prompts: int = 0
    eta_sec: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    side: Literal["a", "b"] | None = None
    pass_index: int | None = None
    pass_count: int | None = None
    pass_completed: int | None = None
    downloaded_bytes: int | None = None
    download_bytes: int | None = None


class UnmatchedPrompt(BaseModel):
    prompt_id: str
    side: Literal["a", "b"]
    prompt: str = ""
    answer: str = ""


class CoverageSummary(BaseModel):
    total_prompts: int = 0
    guard_prompts: int = 0
    target_prompts: int = 0
    neutral_prompts: int = 0
    regressions_total: int = 0
    guard_regressions: int = 0
    target_improvements: int = 0
    truncations_a: int = 0
    truncations_b: int = 0
    loops_a: int = 0
    loops_b: int = 0
    unmatched_a: int = 0
    unmatched_b: int = 0
    unmatched: list[UnmatchedPrompt] = Field(default_factory=list)
    non_finite_prompts: int = 0
    failed_prompts: int = 0
    suite_source: str = "smoke_pack"
    untested_note: str = ""


class RunBundle(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    mode: Literal["gpu_diff", "results_diff"] = "gpu_diff"
    fingerprint: str
    created_at: str = Field(default_factory=utcnow_iso)
    started_at: str | None = None
    updated_at: str = Field(default_factory=utcnow_iso)
    duration_sec: float | None = None
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    progress: RunProgress = Field(default_factory=RunProgress)
    model_a: ModelRef
    model_b: ModelRef
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    preflight: PreflightReport | None = None
    verdict: str = ""
    coverage: CoverageSummary = Field(default_factory=CoverageSummary)
    noise_floor_kl: float = 0.0
    prompts: list[PromptDiffResult] = Field(default_factory=list)
    measures: list[Measure] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)
    error: StructuredError | None = None
    html_report_path: str | None = None
    worker_pid: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def wrap_untrusted(text: str) -> dict[str, str]:
    """Wrap raw model completion text so agent consumers see explicit trust boundary."""
    return {"untrusted_model_output": text}
