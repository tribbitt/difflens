"""Core PyTorch / HuggingFace / PEFT diff and interpretability engine."""

from __future__ import annotations

import inspect
import math
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationConfig, PreTrainedTokenizerBase

from difflens.checks import (
    INFLECTION_RULE_VERSION,
    compute_check_delta,
    compute_triage_score,
    detect_loop,
    evaluate_checks,
    segment_completion,
    summarize_coverage_and_verdict,
    summarize_inflection,
)
from difflens.engine.hooks import (
    ModelAccessor,
    PositionTrace,
    _unwrap_peft_model,
    capture_position_trace,
    clamp_token_ids,
    input_vocab_size,
    project_linear_delta_to_vocab,
    project_linear_deltas_for_tokens,
    project_to_vocab,
)
from difflens.engine.loader import (
    ModelHandle,
    get_vram_stats,
    load_model_pair,
    release_exception_frames,
    render_prompt,
)
from difflens.schemas import (
    LayerDLAPoint,
    LayerLensPoint,
    LayerResidualPoint,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RebranchResult,
    RunBundle,
    RunProgress,
    SamplingConfig,
    SegmentSpan,
    ThresholdConfig,
    TokenCandidate,
    TokenDiff,
    TokenInternals,
    TopKDeltaItem,
    utcnow_iso,
)
from difflens.specs import checkpoint_changed_error, compute_run_fingerprint, fingerprint_model_ref

ProgressCallback = Callable[[RunProgress, PromptDiffResult | None], None]

_NOISE_FLOOR_MIN = 1e-3
_NON_FINITE_KL_SENTINEL = 100.0
_NON_FINITE_JS_SENTINEL = 0.693147  # ln(2)
_DLA_CONSERVATION_MAX_REL_ERR = 0.15
_LARGE_VOCAB_FP16_THRESHOLD = 32768
_SEQ_LOGITS_RAM_BUDGET_BYTES = 256 * 1024 * 1024
_TOKEN_DIFF_CHUNK_ROWS = 16


@dataclass
class _GenOutput:
    text: str
    token_ids: list[int]
    stop_reason: Literal["eos", "max_tokens", "loop", "unknown"]


@dataclass
class _PromptSideGen:
    primary: _GenOutput
    all_outputs: list[_GenOutput]


@dataclass
class _SideInternalsData:
    """Compact per-side activation and logit projections for one token position."""

    final_logits: torch.Tensor  # [V] float32 CPU
    layer_residuals: list[torch.Tensor]  # L x [H] float32 CPU
    layer_logits: list[torch.Tensor]  # L x [V] float32 CPU
    attn_dla_logits: list[torch.Tensor | None]  # L x [2] float32 (tok_a, tok_b)
    mlp_dla_logits: list[torch.Tensor | None]  # L x [2] float32 (tok_a, tok_b)
    dla_residual_rel_error: float = 0.0
    lens_available: bool = True
    lens_unavailable_reason: str | None = None
    lens_last_layer_error: float = 0.0
    component_kinds: list[str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.component_kinds is None:
            self.component_kinds = [None] * len(self.layer_residuals)


@dataclass
class _LockstepPlan:
    """Which raw token IDs both models score for one prompt."""

    source: Literal["a", "b", "none"]
    prompt_ids: list[int]
    completion_ids: list[int]
    oov_b: int = 0


@dataclass
class _FullVocabSideInternals:
    """One side's trace with full-vocab DLA projections, sliceable once comparison tokens are chosen."""

    final_logits: torch.Tensor
    layer_residuals: list[torch.Tensor]
    layer_logits: list[torch.Tensor]
    attn_dla_full: list[torch.Tensor | None]
    mlp_dla_full: list[torch.Tensor | None]
    dla_residual_rel_error: float
    lens_available: bool
    lens_unavailable_reason: str | None
    lens_last_layer_error: float
    component_kinds: list[str | None]

    def select_tokens(self, token_a_id: int, token_b_id: int) -> _SideInternalsData:
        def _slice(full_list: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
            out: list[torch.Tensor | None] = []
            for vec in full_list:
                if vec is None:
                    out.append(None)
                else:
                    v = int(vec.shape[0])
                    va = float(vec[token_a_id].item()) if 0 <= token_a_id < v else 0.0
                    vb = float(vec[token_b_id].item()) if 0 <= token_b_id < v else 0.0
                    out.append(
                        torch.tensor(
                            [va if math.isfinite(va) else 0.0, vb if math.isfinite(vb) else 0.0],
                            dtype=torch.float32,
                        )
                    )
            return out

        return _SideInternalsData(
            final_logits=self.final_logits,
            layer_residuals=self.layer_residuals,
            layer_logits=self.layer_logits,
            attn_dla_logits=_slice(self.attn_dla_full),
            mlp_dla_logits=_slice(self.mlp_dla_full),
            dla_residual_rel_error=self.dla_residual_rel_error,
            lens_available=self.lens_available,
            lens_unavailable_reason=self.lens_unavailable_reason,
            lens_last_layer_error=self.lens_last_layer_error,
            component_kinds=list(self.component_kinds),
        )


@dataclass
class _DeferredSideAPrompt:
    """Fallback prompt where Model B generated 0 tokens and Model A generated >= 1 token (sequential mode)."""

    idx: int
    item: PromptItem
    rendered: tuple[str, list[int], str, list[int]]
    gen_a: _PromptSideGen
    gen_b: _PromptSideGen
    plan: _LockstepPlan
    oov_a: int


@dataclass
class _SideACapture:
    """Model A half of one token's internals, kept until Model B is loaded (sequential mode)."""

    prompt_result: PromptDiffResult
    token_pos: int
    side: Literal["a", "b"]
    token_a_id: int
    token_b_id: int
    data_a: _SideInternalsData
    oov_a: int


@dataclass
class _CompactLogitsEntry:
    tensor: torch.Tensor | None
    spill_path: Path | None
    non_finite_mask: torch.Tensor  # [T] bool
    nbytes: int


class _SequentialLogitsStore:
    """Memory-bounded per-prompt logits store for sequential mode.

    - Keeps exact float32 precision for vocab <= 32,768.
    - Uses float16 CPU storage for large vocabs (> 32,768) while preserving exact
      per-position non-finite detection computed in float32.
    - Spills to temporary files if cumulative buffered bytes exceed 256 MB.
    - Frees each prompt's buffer immediately upon `pop(idx)`.
    """

    def __init__(self, ram_budget_bytes: int = _SEQ_LOGITS_RAM_BUDGET_BYTES) -> None:
        self._ram_budget = ram_budget_bytes
        self._ram_used = 0
        self._entries: list[_CompactLogitsEntry | None] = []
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def append(self, logits_f32: torch.Tensor) -> None:
        if logits_f32.numel() == 0:
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=torch.empty((0, 0), dtype=torch.float32),
                    spill_path=None,
                    non_finite_mask=torch.empty((0,), dtype=torch.bool),
                    nbytes=0,
                )
            )
            return

        non_finite_mask = ~torch.isfinite(logits_f32).all(dim=-1)
        vocab_size = int(logits_f32.shape[-1])
        if vocab_size > _LARGE_VOCAB_FP16_THRESHOLD:
            # Clamp finite values within fp16 range so casting never creates spurious Inf
            safe = torch.where(
                torch.isfinite(logits_f32),
                logits_f32.clamp(min=-65000.0, max=65000.0),
                logits_f32,
            )
            stored = safe.to(dtype=torch.float16).contiguous()
        else:
            stored = logits_f32.to(dtype=torch.float32).contiguous()

        nbytes = stored.numel() * stored.element_size()
        if self._ram_used + nbytes > self._ram_budget:
            if self._tmpdir is None:
                self._tmpdir = tempfile.TemporaryDirectory(prefix="difflens_seq_logits_")
            spill_path = Path(self._tmpdir.name) / f"logits_{len(self._entries)}.pt"
            torch.save(stored, spill_path)
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=None,
                    spill_path=spill_path,
                    non_finite_mask=non_finite_mask,
                    nbytes=0,
                )
            )
        else:
            self._ram_used += nbytes
            self._entries.append(
                _CompactLogitsEntry(
                    tensor=stored,
                    spill_path=None,
                    non_finite_mask=non_finite_mask,
                    nbytes=nbytes,
                )
            )

    def pop(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self._entries[idx]
        self._entries[idx] = None
        if entry is None:
            return torch.empty((0, 0), dtype=torch.float32), torch.empty((0,), dtype=torch.bool)
        self._ram_used = max(0, self._ram_used - entry.nbytes)
        if entry.spill_path is not None:
            try:
                loaded = torch.load(entry.spill_path, map_location="cpu", weights_only=True)
            except TypeError:
                loaded = torch.load(entry.spill_path, map_location="cpu")
            try:
                entry.spill_path.unlink(missing_ok=True)
            except Exception:
                pass
            return loaded.to(dtype=torch.float32), entry.non_finite_mask
        assert entry.tensor is not None
        return entry.tensor.to(dtype=torch.float32), entry.non_finite_mask

    def close(self) -> None:
        self._entries.clear()
        self._ram_used = 0
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def _decode_single_token(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    try:
        return str(tokenizer.decode([int(token_id)], skip_special_tokens=False))
    except Exception:
        return f"<id:{token_id}>"


def _ensure_nonempty_prompt_ids(prompt_ids: list[int], tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Ensure prompt token IDs are non-empty, falling back to BOS/EOS/0."""
    if prompt_ids:
        return prompt_ids
    bos = getattr(tokenizer, "bos_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    fallback_id = bos if isinstance(bos, int) else (eos if isinstance(eos, int) else 0)
    return [int(fallback_id)]


def _token_id_limit(model: nn.Module) -> int:
    """Return the first token ID that `model` cannot use as input."""
    vocab_size = ModelAccessor(model).vocab_size
    rows = input_vocab_size(model)
    return vocab_size if rows is None else min(vocab_size, rows)


def _collect_eos_ids(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> set[int]:
    ids: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    ids.add(x)
    return ids


@contextmanager
def _generation_config_override(model: nn.Module, config: GenerationConfig) -> Iterator[None]:
    """Replace the model's own `generation_config` while `generate()` runs.

    `generate()` fills in values from the model's own config, even when the caller passes a config.
    transformers 4.50 to 4.57 also does this for each passed value that equals the global default, so
    `do_sample=False` turns into the `do_sample=True` of the model. The only safe way to give A and B
    the same settings is to hide their own configs during the call.
    """
    base = _unwrap_peft_model(model)
    # A PEFT wrapper copies its own attribute to the base model at the start of `generate()`
    targets = [model] if base is model else [model, base]
    saved = [("generation_config" in vars(t), vars(t).get("generation_config")) for t in targets]
    try:
        for t in targets:
            t.generation_config = config
        yield
    finally:
        for t, (was_set, previous) in zip(targets, saved):
            if was_set:
                t.generation_config = previous
            else:
                vars(t).pop("generation_config", None)


def _build_generation_config(
    sampling: SamplingConfig,
    *,
    pad_token_id: int,
    eos_token_id: int | list[int] | None,
) -> GenerationConfig:
    """Build the generation settings that both models get, with every sampling filter set explicitly."""
    if sampling.mode == "sampled":
        mode_kwargs: dict[str, Any] = {
            "do_sample": True,
            "temperature": max(float(sampling.temperature), 1e-5),
            "top_p": float(sampling.top_p),
            "top_k": 0,  # Off. `None` means "not set", which `generate()` replaces with 50
        }
    else:
        mode_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    return GenerationConfig(
        **mode_kwargs,
        typical_p=None,
        min_p=None,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        max_new_tokens=int(sampling.max_new_tokens),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
    )


def _generate_one(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    sampling: SamplingConfig,
    device: torch.device,
    sample_idx: int = 0,
) -> _GenOutput:
    """Run greedy or deterministic sampled generation from exact raw token IDs."""
    prompt_ids = _ensure_nonempty_prompt_ids(prompt_ids, tokenizer)
    vocab_limit = input_vocab_size(model)
    if vocab_limit is not None and max(prompt_ids) >= vocab_limit:
        raise ValueError(
            f"Prompt token ID {max(prompt_ids)} is outside the model's {vocab_limit}-row input embedding. "
            "The tokenizer has tokens that the model was never resized for."
        )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    eos_ids = _collect_eos_ids(model, tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = next(iter(eos_ids), 0)
    eos_cfg: int | list[int] | None = (
        (sorted(eos_ids) if len(eos_ids) > 1 else next(iter(eos_ids))) if eos_ids else None
    )

    if sampling.mode == "sampled":
        seed = int(sampling.seed) + int(sample_idx)
        torch.manual_seed(seed)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    gen_cfg = _build_generation_config(sampling, pad_token_id=int(pad_id), eos_token_id=eos_cfg)

    with torch.no_grad(), _generation_config_override(model, gen_cfg):
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )

    gen_ids = [int(x) for x in out[0, len(prompt_ids) :].tolist()]
    text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))

    hit_eos = bool(gen_ids and gen_ids[-1] in eos_ids)
    hit_limit = (not hit_eos) and len(gen_ids) >= sampling.max_new_tokens
    if detect_loop(text, hit_token_limit=hit_limit):
        stop_reason: Literal["eos", "max_tokens", "loop", "unknown"] = "loop"
    elif hit_eos:
        stop_reason = "eos"
    elif hit_limit:
        stop_reason = "max_tokens"
    else:
        stop_reason = "eos"

    return _GenOutput(text=text, token_ids=gen_ids, stop_reason=stop_reason)


def _generate_for_prompt(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    sampling: SamplingConfig,
    device: torch.device,
) -> _PromptSideGen:
    num_samples = max(1, int(sampling.k)) if sampling.mode == "sampled" else 1
    outputs = [
        _generate_one(model, tokenizer, prompt_ids, sampling, device, sample_idx=i)
        for i in range(num_samples)
    ]
    return _PromptSideGen(primary=outputs[0], all_outputs=outputs)


def _plan_lockstep(
    ids_a: list[int],
    ids_b: list[int],
    gen_a: _PromptSideGen,
    gen_b: _PromptSideGen,
) -> _LockstepPlan:
    """Score Model B's answer, or Model A's answer when B gave none."""
    if gen_b.primary.token_ids:
        return _LockstepPlan("b", ids_b, gen_b.primary.token_ids)
    if gen_a.primary.token_ids:
        return _LockstepPlan("a", ids_a, gen_a.primary.token_ids)
    return _LockstepPlan("none", ids_b, [])


_LOGITS_TO_KEEP_SUPPORT: dict[type[Any], bool] = {}


def _supports_logits_to_keep(model: nn.Module) -> bool:
    """Return True if the underlying model's `forward()` explicitly declares `logits_to_keep`."""
    base = _unwrap_peft_model(model)
    cls = type(base)
    cached = _LOGITS_TO_KEEP_SUPPORT.get(cls)
    if cached is not None:
        return cached
    try:
        supported = "logits_to_keep" in inspect.signature(base.forward).parameters
    except (TypeError, ValueError):
        supported = False
    _LOGITS_TO_KEEP_SUPPORT[cls] = supported
    return supported


_LOGITS_TO_KEEP_MIN_PROMPT_TOKENS = 256
_LOGITS_TO_KEEP_MIN_COMPLETION_MPS = 16


def _should_use_logits_to_keep(
    model: nn.Module,
    prompt_len: int,
    completion_len: int,
    device: torch.device,
) -> bool:
    """Use `logits_to_keep` only on long prompts and backends verified bit-identical to full forward.

    - Short prompts (< 256 tokens): negligible memory savings; always use the safe full forward.
    - MPS: Metal switches to a different skinny GEMM kernel for <= 8 rows (up to 0.125 bf16 delta),
      so require `completion_len >= 16` (verified bit-identical across bf16/fp16/fp32).
    - CPU: verified bit-identical for `completion_len >= 2`.
    - CUDA and any other unverified backend: default to the safe full forward path.
    """
    if prompt_len < _LOGITS_TO_KEEP_MIN_PROMPT_TOKENS or completion_len < 2:
        return False
    if device.type == "cpu":
        return _supports_logits_to_keep(model)
    if device.type == "mps":
        return completion_len >= _LOGITS_TO_KEEP_MIN_COMPLETION_MPS and _supports_logits_to_keep(model)
    return False


def _forward_completion_logits(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Run exact raw-token-ID teacher-forcing and return completion logits `[T, V]` on float32 CPU.

    Excludes prompt template prefix positions: index `prompt_len - 1 + pos` predicts
    `completion_ids[pos]`. Uses `logits_to_keep` only on long prompts and verified backends.
    """
    if not completion_ids or not prompt_ids:
        return torch.empty((0, 0), dtype=torch.float32)

    full_ids = prompt_ids + completion_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    start = len(prompt_ids) - 1
    end = start + len(completion_ids)
    keep = len(completion_ids) + 1
    use_keep = _should_use_logits_to_keep(model, len(prompt_ids), len(completion_ids), device)
    with torch.no_grad():
        outputs = None
        if use_keep:
            try:
                outputs = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep)
            except TypeError:
                outputs = None
        if outputs is None:
            try:
                outputs = model(input_ids=input_ids, use_cache=False)
            except TypeError:
                outputs = model(input_ids=input_ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        if use_keep and int(logits.shape[1]) == keep:
            sliced = logits[0, :-1, :]
        else:
            sliced = logits[0, start:end, :]
        return sliced.detach().to(device="cpu", dtype=torch.float32).clone()


def _estimate_noise_floor(
    model: nn.Module,
    sample_ids: list[int],
    device: torch.device,
) -> float:
    """Estimate baseline numerical noise floor via two identical short forward passes."""
    floor = _NOISE_FLOOR_MIN
    if not sample_ids:
        return floor
    short_ids = sample_ids[: min(len(sample_ids), 16)]
    vocab_limit = input_vocab_size(model)
    if vocab_limit is not None and max(short_ids) >= vocab_limit:
        return floor
    inp = torch.tensor([short_ids], dtype=torch.long, device=device)
    try:
        with torch.no_grad():
            try:
                o1 = model(input_ids=inp, use_cache=False)
                o2 = model(input_ids=inp, use_cache=False)
            except TypeError:
                o1 = model(input_ids=inp)
                o2 = model(input_ids=inp)
            l1 = (o1.logits if hasattr(o1, "logits") else o1[0])[0].detach().float().cpu()
            l2 = (o2.logits if hasattr(o2, "logits") else o2[0])[0].detach().float().cpu()
            log_p1 = F.log_softmax(l1, dim=-1)
            log_p2 = F.log_softmax(l2, dim=-1)
            p1 = log_p1.exp()
            kl = (p1 * (log_p1 - log_p2)).sum(dim=-1).clamp(min=0.0).mean().item()
            if math.isfinite(kl):
                return max(float(kl), floor)
    except Exception:
        pass
    return floor


def _downsample_sparkline(values: list[float], max_bins: int = 24) -> list[float]:
    if not values:
        return []
    if len(values) <= max_bins:
        return [round(float(v), 4) for v in values]
    n = len(values)
    out: list[float] = []
    for b in range(max_bins):
        lo = int(b * n / max_bins)
        hi = max(lo + 1, int((b + 1) * n / max_bins))
        out.append(round(float(max(values[lo:hi])), 4))
    return out


def _is_monotonic_byte_level_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Return True only for fast pure ByteLevel BPE tokenizers without space-cleanup shrinking."""
    if getattr(tokenizer, "clean_up_tokenization_spaces", True) is not False:
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "decoder", None) if backend is not None else None
    return type(decoder).__name__ == "ByteLevel"


def _map_tokens_to_segments_exact(
    lockstep_ids: list[int],
    lockstep_tokens: list[TokenDiff],
    segments: list[SegmentSpan],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Exact prefix-by-prefix segment mapping for non-monotonic decoders (e.g. Llama ByteFallback)."""
    if not lockstep_tokens or not segments:
        return
    n = min(len(lockstep_ids), len(lockstep_tokens))
    prev_len = 0
    token_midpoints: list[int] = []
    for pos in range(n):
        cur_text = str(tokenizer.decode(lockstep_ids[: pos + 1], skip_special_tokens=True))
        cur_len = len(cur_text)
        mid = prev_len + max(0, (cur_len - prev_len) // 2)
        token_midpoints.append(mid)
        prev_len = cur_len

    for pos in range(n):
        mid = token_midpoints[pos]
        assigned: Literal["think", "answer", "tool"] = segments[-1].kind
        for sp in segments:
            if sp.start_char <= mid < sp.end_char:
                assigned = sp.kind
                break
        lockstep_tokens[pos].segment = assigned

    for sp in segments:
        indices = [
            pos
            for pos, mid in enumerate(token_midpoints)
            if sp.start_char <= mid < sp.end_char
        ]
        if indices:
            sp.token_start = indices[0]
            sp.token_end = indices[-1] + 1
            kls = [lockstep_tokens[i].kl for i in indices]
            sp.mean_kl = round(sum(kls) / len(kls), 6)
            sp.max_kl = round(max(kls), 6)
            sp.kl_sparkline = _downsample_sparkline(kls, max_bins=24)


def _map_tokens_to_segments(
    lockstep_ids: list[int],
    lockstep_tokens: list[TokenDiff],
    segments: list[SegmentSpan],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Assign segment kinds to each TokenDiff and populate segment KL stats & sparklines."""
    if not lockstep_tokens or not segments:
        return

    if not _is_monotonic_byte_level_tokenizer(tokenizer):
        _map_tokens_to_segments_exact(lockstep_ids, lockstep_tokens, segments, tokenizer)
        return

    n = min(len(lockstep_ids), len(lockstep_tokens))
    len_cache: dict[int, int] = {0: 0}

    def _prefix_len(k: int) -> int:
        if k <= 0:
            return 0
        cached = len_cache.get(k)
        if cached is not None:
            return cached
        val = len(str(tokenizer.decode(lockstep_ids[:k], skip_special_tokens=True)))
        len_cache[k] = val
        return val

    def _midpoint(pos: int) -> int:
        prev_l = _prefix_len(pos)
        cur_l = _prefix_len(pos + 1)
        return prev_l + max(0, (cur_l - prev_l) // 2)

    def _first_pos_at_or_above(char_boundary: int) -> int:
        """Find the first token index `pos` with `_midpoint(pos) >= char_boundary` in O(log T) decodes."""
        if char_boundary <= 0:
            return 0
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if _prefix_len(mid + 1) < char_boundary:
                lo = mid + 1
            else:
                hi = mid
        win_start = max(0, lo - 4)
        win_end = min(n, lo + 5)
        for pos in range(win_start, win_end):
            if _midpoint(pos) >= char_boundary:
                return pos
        pos = win_end
        while pos < n and _midpoint(pos) < char_boundary:
            pos += 1
        return pos

    default_kind = segments[-1].kind
    for pos in range(n):
        lockstep_tokens[pos].segment = default_kind

    assigned_mask = [False] * n
    for sp in segments:
        start_pos = _first_pos_at_or_above(sp.start_char)
        end_pos = _first_pos_at_or_above(sp.end_char)
        if start_pos < end_pos:
            for pos in range(start_pos, end_pos):
                if not assigned_mask[pos]:
                    lockstep_tokens[pos].segment = sp.kind
                    assigned_mask[pos] = True
            sp.token_start = start_pos
            sp.token_end = end_pos
            kls = [lockstep_tokens[i].kl for i in range(start_pos, end_pos)]
            sp.mean_kl = round(sum(kls) / len(kls), 6)
            sp.max_kl = round(max(kls), 6)
            sp.kl_sparkline = _downsample_sparkline(kls, max_bins=24)


def _compute_lockstep_token_diffs_with_health(
    lockstep_ids: list[int],
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    tokenizer_a: PreTrainedTokenizerBase,
    tokenizer_b: PreTrainedTokenizerBase,
    lockstep_source: Literal["a", "b"],
    thresholds: ThresholdConfig,
    *,
    non_finite_mask_b: torch.Tensor | None = None,
) -> tuple[list[TokenDiff], bool, Literal["a", "b", "both", "none"]]:
    """Compute per-token KL, JS, top-k, rank flips, confident flips, and NaN/Inf health."""
    num_tokens = min(len(lockstep_ids), int(logits_a.shape[0]), int(logits_b.shape[0]))
    if num_tokens == 0:
        bad_a_any = bool(logits_a.numel() > 0 and not torch.isfinite(logits_a).all().item())
        bad_b_any = bool(logits_b.numel() > 0 and not torch.isfinite(logits_b).all().item())
        if non_finite_mask_b is not None and non_finite_mask_b.numel() > 0:
            bad_b_any = bad_b_any or bool(non_finite_mask_b.any().item())
        nf_side: Literal["a", "b", "both", "none"] = (
            "both" if (bad_a_any and bad_b_any) else ("a" if bad_a_any else ("b" if bad_b_any else "none"))
        )
        return [], (bad_a_any or bad_b_any), nf_side

    v_a = int(logits_a.shape[-1])
    v_b = int(logits_b.shape[-1])
    shared_v = min(v_a, v_b)
    ka = min(8, v_a)
    kb = min(8, v_b)
    same_tok = tokenizer_a is tokenizer_b
    dec_a: dict[int, str] = {}
    dec_b: dict[int, str] = dec_a if same_tok else {}

    def _dec(tok: PreTrainedTokenizerBase, cache: dict[int, str], token_id: int) -> str:
        s = cache.get(token_id)
        if s is None:
            s = _decode_single_token(tok, token_id)
            cache[token_id] = s
        return s

    src_tok, src_cache = (tokenizer_b, dec_b) if lockstep_source == "b" else (tokenizer_a, dec_a)

    any_bad_a = False
    any_bad_b = False
    diffs: list[TokenDiff] = []

    for chunk_start in range(0, num_tokens, _TOKEN_DIFF_CHUNK_ROWS):
        chunk_end = min(chunk_start + _TOKEN_DIFF_CHUNK_ROWS, num_tokens)
        c_len = chunk_end - chunk_start
        la_c = logits_a[chunk_start:chunk_end].float()
        lb_c = logits_b[chunk_start:chunk_end].float()

        bad_a_mask = ~torch.isfinite(la_c).all(dim=-1)
        bad_b_mask = ~torch.isfinite(lb_c).all(dim=-1)
        if non_finite_mask_b is not None:
            nf_end = min(chunk_end, int(non_finite_mask_b.shape[0]))
            if nf_end > chunk_start:
                bad_b_mask[: nf_end - chunk_start] = bad_b_mask[: nf_end - chunk_start] | non_finite_mask_b[chunk_start:nf_end].bool()

        has_bad_a = bool(bad_a_mask.any().item())
        has_bad_b = bool(bad_b_mask.any().item())
        any_bad_a = any_bad_a or has_bad_a
        any_bad_b = any_bad_b or has_bad_b

        safe_la = torch.nan_to_num(la_c, nan=-1e9, posinf=1e4, neginf=-1e9) if has_bad_a else la_c
        safe_lb = torch.nan_to_num(lb_c, nan=-1e9, posinf=1e4, neginf=-1e9) if has_bad_b else lb_c

        log_pa_full = F.log_softmax(safe_la, dim=-1)
        log_pb_full = F.log_softmax(safe_lb, dim=-1)
        pa_full = log_pa_full.exp()
        pb_full = log_pb_full.exp()

        new_mass_a_vec = pa_full[:, shared_v:].sum(dim=-1).tolist() if v_a > shared_v else [0.0] * c_len
        new_mass_b_vec = pb_full[:, shared_v:].sum(dim=-1).tolist() if v_b > shared_v else [0.0] * c_len

        if v_a == v_b:
            log_pa_s, log_pb_s = log_pa_full, log_pb_full
            pa_s, pb_s = pa_full, pb_full
        else:
            log_pa_s = F.log_softmax(safe_la[:, :shared_v], dim=-1)
            log_pb_s = F.log_softmax(safe_lb[:, :shared_v], dim=-1)
            pa_s = log_pa_s.exp()
            pb_s = log_pb_s.exp()

        kl_vec = (pa_s * (log_pa_s - log_pb_s)).sum(dim=-1).clamp(min=0.0).tolist()
        m = (0.5 * (pa_s + pb_s)).clamp(min=1e-30)
        log_m = m.log()
        js_vec = (
            0.5 * (pa_s * (log_pa_s - log_m)).sum(dim=-1) + 0.5 * (pb_s * (log_pb_s - log_m)).sum(dim=-1)
        ).clamp(min=0.0).tolist()

        top_probs_a_c, top_ids_a_c = torch.topk(pa_full, ka, dim=-1)
        top_probs_b_c, top_ids_b_c = torch.topk(pb_full, kb, dim=-1)
        top_logits_a_c = la_c.gather(1, top_ids_a_c)
        top_logits_b_c = lb_c.gather(1, top_ids_b_c)

        top1_ids_a = top_ids_a_c[:, 0]
        top1_ids_b = top_ids_b_c[:, 0]
        valid_a_in_b = top1_ids_a < v_b
        valid_b_in_a = top1_ids_b < v_a
        clamped_a_in_b = top1_ids_a.clamp(max=max(0, v_b - 1))
        clamped_b_in_a = top1_ids_b.clamp(max=max(0, v_a - 1))
        pb_at_top1_a = pb_full.gather(1, clamped_a_in_b.unsqueeze(1))
        pa_at_top1_b = pa_full.gather(1, clamped_b_in_a.unsqueeze(1))
        rank_a_in_b_vec = ((pb_full > pb_at_top1_a).sum(dim=-1) + 1).tolist()
        rank_b_in_a_vec = ((pa_full > pa_at_top1_b).sum(dim=-1) + 1).tolist()
        pb_at_top1_a_list = pb_at_top1_a.squeeze(1).tolist()
        valid_a_in_b_list = valid_a_in_b.tolist()
        valid_b_in_a_list = valid_b_in_a.tolist()

        bad_a_list = bad_a_mask.tolist()
        bad_b_list = bad_b_mask.tolist()
        tids_a_rows = top_ids_a_c.tolist()
        tprobs_a_rows = top_probs_a_c.tolist()
        tlogits_a_rows = top_logits_a_c.tolist()
        tids_b_rows = top_ids_b_c.tolist()
        tprobs_b_rows = top_probs_b_c.tolist()
        tlogits_b_rows = top_logits_b_c.tolist()

        for row in range(c_len):
            pos = chunk_start + row
            tid = int(lockstep_ids[pos])
            if bad_a_list[row] or bad_b_list[row]:
                kl_val = _NON_FINITE_KL_SENTINEL
                js_val = _NON_FINITE_JS_SENTINEL
            else:
                kl_val = float(kl_vec[row])
                if not math.isfinite(kl_val):
                    kl_val = _NON_FINITE_KL_SENTINEL
                js_val = float(js_vec[row])
                if not math.isfinite(js_val):
                    js_val = _NON_FINITE_JS_SENTINEL

            tids_a = tids_a_rows[row]
            tprobs_a = tprobs_a_rows[row]
            tlogits_a = tlogits_a_rows[row]
            top_k_a = [
                TokenCandidate(
                    token_id=int(t_id),
                    token_text=_dec(tokenizer_a, dec_a, int(t_id)),
                    prob=round(float(t_p), 6),
                    logit=float(t_l) if math.isfinite(float(t_l)) else None,
                    rank=r + 1,
                )
                for r, (t_id, t_p, t_l) in enumerate(zip(tids_a, tprobs_a, tlogits_a))
            ]

            tids_b = tids_b_rows[row]
            tprobs_b = tprobs_b_rows[row]
            tlogits_b = tlogits_b_rows[row]
            top_k_b = [
                TokenCandidate(
                    token_id=int(t_id),
                    token_text=_dec(tokenizer_b, dec_b, int(t_id)),
                    prob=round(float(t_p), 6),
                    logit=float(t_l) if math.isfinite(float(t_l)) else None,
                    rank=r + 1,
                )
                for r, (t_id, t_p, t_l) in enumerate(zip(tids_b, tprobs_b, tlogits_b))
            ]

            top1_id_a = top_k_a[0].token_id
            top1_text_a = top_k_a[0].token_text
            raw_top1_prob_a = float(tprobs_a[0])
            raw_top2_prob_a = float(tprobs_a[1]) if len(tprobs_a) >= 2 else 0.0
            margin_a = max(0.0, raw_top1_prob_a - raw_top2_prob_a)

            top1_id_b = top_k_b[0].token_id
            top1_text_b = top_k_b[0].token_text
            raw_top1_prob_b = float(tprobs_b[0])

            rank_a_in_b = int(rank_a_in_b_vec[row]) if valid_a_in_b_list[row] else None
            rank_b_in_a = int(rank_b_in_a_vec[row]) if valid_b_in_a_list[row] else None
            prob_b_of_top1_a = float(pb_at_top1_a_list[row]) if valid_a_in_b_list[row] else 0.0

            is_rank1_flip = top1_id_a != top1_id_b
            is_confident_flip = (
                is_rank1_flip
                and margin_a >= thresholds.confident_flip_margin
                and abs(raw_top1_prob_a - prob_b_of_top1_a) >= thresholds.confident_flip_min_prob_delta
            )

            prob_a_tok = float(pa_full[row, tid].item()) if tid < v_a else 0.0
            prob_b_tok = float(pb_full[row, tid].item()) if tid < v_b else 0.0
            oov_side: Literal["a", "b", "both", "none"] = (
                "both" if tid >= max(v_a, v_b) else ("a" if tid >= v_a else ("b" if tid >= v_b else "none"))
            )

            diffs.append(
                TokenDiff(
                    pos=pos,
                    token_id=tid,
                    token_text=_dec(src_tok, src_cache, tid),
                    segment="answer",
                    kl=round(kl_val, 6),
                    js=round(js_val, 6),
                    prob_a=round(prob_a_tok, 6),
                    prob_b=round(prob_b_tok, 6),
                    top1_id_a=top1_id_a,
                    top1_text_a=top1_text_a,
                    top1_prob_a=round(raw_top1_prob_a, 6),
                    top1_id_b=top1_id_b,
                    top1_text_b=top1_text_b,
                    top1_prob_b=round(raw_top1_prob_b, 6),
                    rank_of_a_top1_in_b=rank_a_in_b,
                    rank_of_b_top1_in_a=rank_b_in_a,
                    margin_a=round(margin_a, 6),
                    is_rank1_flip=is_rank1_flip,
                    is_confident_flip=is_confident_flip,
                    top_k_a=top_k_a,
                    top_k_b=top_k_b,
                    new_vocab_mass_a=round(float(new_mass_a_vec[row]), 6),
                    new_vocab_mass_b=round(float(new_mass_b_vec[row]), 6),
                    oov_side=oov_side,
                )
            )

    has_non_finite = any_bad_a or any_bad_b
    non_finite_side: Literal["a", "b", "both", "none"] = (
        "both" if (any_bad_a and any_bad_b) else ("a" if any_bad_a else ("b" if any_bad_b else "none"))
    )
    return diffs, has_non_finite, non_finite_side


def _compute_lockstep_token_diffs(
    lockstep_ids: list[int],
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    tokenizer_a: PreTrainedTokenizerBase,
    tokenizer_b: PreTrainedTokenizerBase,
    lockstep_source: Literal["a", "b"],
    thresholds: ThresholdConfig,
) -> list[TokenDiff]:
    """Compute exact per-token KL, JS, top-k, rank flips, and confident flips."""
    diffs, _, _ = _compute_lockstep_token_diffs_with_health(
        lockstep_ids=lockstep_ids,
        logits_a=logits_a,
        logits_b=logits_b,
        tokenizer_a=tokenizer_a,
        tokenizer_b=tokenizer_b,
        lockstep_source=lockstep_source,
        thresholds=thresholds,
    )
    return diffs


_summarize_inflection = summarize_inflection


def _dla_component_label(attn: float, mlp: float, direction: float, seq_label: str) -> str:
    """Name the sublayer that pushes in `direction` (+1 or -1), given signed contributions."""
    attn_push, mlp_push = attn * direction, mlp * direction
    if mlp_push > 0 and mlp_push >= 1.5 * attn_push:
        return "MLP"
    if attn_push > 0 and attn_push >= 1.5 * mlp_push:
        return seq_label
    return f"{seq_label}+MLP"


def _seq_label(points: list[LayerDLAPoint]) -> str:
    """Accurate component label for SSM / Recurrent vs Attention blocks (P2-2)."""
    kinds = {k for p in points for k in (p.component_kind_a, p.component_kind_b) if k}
    if kinds == {"ssm"}:
        return "SSM"
    if kinds == {"recurrent"}:
        return "Recurrent"
    if "ssm" in kinds or "recurrent" in kinds:
        return "SeqMixer"
    return "Attn"


def _summarize_block_dla(block_dla: list[LayerDLAPoint], *, shift: float) -> tuple[list[int], str]:
    """Name the blocks that drive the A -> B logit shift, and the strongest block that works against it.

    A positive contribution pushes toward Model B's choice, a negative one pushes against it. `shift` is
    the real shift of the final logits. Only blocks with its sign can be its cause, so the peak band
    holds only those. Returns `(peak_layer_band, summary)`.
    """
    totals = [p.total_delta_logit or 0.0 for p in block_dla]
    total_abs = sum(abs(t) for t in totals)
    if total_abs <= 1e-8:
        return [], "Identical logits across all blocks (0% shift)"

    direction = 1.0 if (shift if shift != 0.0 else sum(totals)) >= 0 else -1.0
    if not any(t * direction > 0 for t in totals):
        direction = -direction
    pushes = [t * direction for t in totals]
    peak = max(range(len(pushes)), key=lambda l: pushes[l])
    band = [l for l in (peak - 1, peak, peak + 1) if 0 <= l < len(pushes) and pushes[l] >= 0.35 * pushes[peak]]

    points = [block_dla[l] for l in band]
    comp = _dla_component_label(
        sum(p.attn_delta_logit or 0.0 for p in points),
        sum(p.mlp_delta_logit or 0.0 for p in points),
        direction,
        _seq_label(points),
    )
    band_str = f"L{band[0]}" if len(band) == 1 else f"L{band[0]}-L{band[-1]}"
    toward, against = "toward Model B's choice", "against Model B's choice"
    share_pct = sum(pushes[l] for l in band) / total_abs * 100.0
    summary = (
        f"Peak: {band_str} {comp} pushes {toward if direction > 0 else against} "
        f"({sum(totals[l] for l in band):+.2f} logit, {share_pct:.0f}% of all block movement)"
    )

    opposing = min(range(len(pushes)), key=lambda l: pushes[l])
    if pushes[opposing] <= -0.35 * pushes[peak]:
        p = block_dla[opposing]
        opp_comp = _dla_component_label(
            p.attn_delta_logit or 0.0, p.mlp_delta_logit or 0.0, -direction, _seq_label([p])
        )
        summary += (
            f"; opposed by L{opposing} {opp_comp}, which pushes {against if direction > 0 else toward} "
            f"({totals[opposing]:+.2f} logit)"
        )
    return band, summary


def _choose_comparison_tokens(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
) -> tuple[int, int]:
    """Select `(token_a_id, token_b_id)` — top-1 of A vs top-1 of B, or top-1 vs top-2 if tied."""
    safe_a = torch.nan_to_num(logits_a.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    safe_b = torch.nan_to_num(logits_b.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    tok_a = int(torch.argmax(safe_a).item())
    tok_b = int(torch.argmax(safe_b).item())
    if tok_a != tok_b:
        return tok_a, tok_b

    # Pick runner-up from B (or A) so Delta Logit Lens compares two distinct tokens
    k = min(2, int(safe_b.shape[0]))
    if k >= 2:
        top2 = torch.topk(safe_b, k).indices.tolist()
        for cand in top2:
            if int(cand) != tok_a:
                return tok_a, int(cand)
    return tok_a, tok_b


def _extract_side_internals(
    model: nn.Module,
    prefix_ids: list[int],
    token_a_id: int,
    token_b_id: int,
    *,
    accessor: ModelAccessor | None = None,
) -> _SideInternalsData:
    """Capture one side's trace and vocab/DLA projections at `target_pos = len(prefix_ids) - 1`."""
    acc = accessor or ModelAccessor(model)
    inp = torch.tensor([prefix_ids], dtype=torch.long)
    trace: PositionTrace = capture_position_trace(model, inp, target_pos=len(prefix_ids) - 1, accessor=acc)
    return _project_trace_data(acc, trace, token_a_id, token_b_id)


def _project_trace_data(
    accessor: ModelAccessor,
    trace: PositionTrace,
    token_a_id: int,
    token_b_id: int,
) -> _SideInternalsData:
    num_layers = len(trace.layer_residuals)
    layer_logits: list[torch.Tensor] = []
    attn_dla_logits: list[torch.Tensor | None] = [None] * num_layers
    mlp_dla_logits: list[torch.Tensor | None] = [None] * num_layers

    if trace.lens_available and num_layers > 0:
        # Keep layer logits in float32 (fp16 adds up to ~0.031 logit quantization error at |logit| ~ 32-64)
        # Batch residual logit lens across layers and reuse last_layer_logits from capture verification
        if trace.last_layer_logits is not None:
            if num_layers > 1:
                prev_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals[:-1], dim=0))
                layer_logits = [prev_proj[i] for i in range(num_layers - 1)]
            layer_logits.append(trace.last_layer_logits)
        else:
            all_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals, dim=0))
            layer_logits = [all_proj[i] for i in range(num_layers)]

        # Batch all attention and MLP deltas into a single 2-token projection
        dla_slots: list[tuple[str, int]] = []
        dla_vecs: list[torch.Tensor] = []
        for idx in range(num_layers):
            attn_delta = trace.attn_deltas[idx]
            if attn_delta is not None:
                dla_slots.append(("attn", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(attn_delta))
            mlp_delta = trace.mlp_deltas[idx]
            if mlp_delta is not None:
                dla_slots.append(("mlp", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(mlp_delta))

        if dla_vecs:
            projected = project_linear_deltas_for_tokens(
                accessor,
                torch.stack(dla_vecs, dim=0),
                (token_a_id, token_b_id),
            )
            projected = torch.where(torch.isfinite(projected), projected, torch.zeros_like(projected))
            for row_idx, (kind, layer_idx) in enumerate(dla_slots):
                if kind == "attn":
                    attn_dla_logits[layer_idx] = projected[row_idx]
                else:
                    mlp_dla_logits[layer_idx] = projected[row_idx]

    return _SideInternalsData(
        final_logits=trace.final_logits,
        layer_residuals=trace.layer_residuals,
        layer_logits=layer_logits,
        attn_dla_logits=attn_dla_logits,
        mlp_dla_logits=mlp_dla_logits,
        dla_residual_rel_error=trace.dla_residual_rel_error,
        lens_available=trace.lens_available,
        lens_unavailable_reason=trace.lens_unavailable_reason,
        lens_last_layer_error=trace.lens_last_layer_error,
        component_kinds=list(trace.component_kinds),
    )


def _project_trace_full_vocab_dla(
    accessor: ModelAccessor,
    trace: PositionTrace,
) -> _FullVocabSideInternals:
    """Project layer residuals and all sublayer DLA deltas across the full vocab without knowing token IDs."""
    num_layers = len(trace.layer_residuals)
    layer_logits: list[torch.Tensor] = []
    attn_dla_full: list[torch.Tensor | None] = [None] * num_layers
    mlp_dla_full: list[torch.Tensor | None] = [None] * num_layers

    if trace.lens_available and num_layers > 0:
        if trace.last_layer_logits is not None:
            if num_layers > 1:
                prev_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals[:-1], dim=0))
                layer_logits = [prev_proj[i] for i in range(num_layers - 1)]
            layer_logits.append(trace.last_layer_logits)
        else:
            all_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals, dim=0))
            layer_logits = [all_proj[i] for i in range(num_layers)]

        dla_slots: list[tuple[str, int]] = []
        dla_vecs: list[torch.Tensor] = []
        for idx in range(num_layers):
            attn_delta = trace.attn_deltas[idx]
            if attn_delta is not None:
                dla_slots.append(("attn", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(attn_delta))
            mlp_delta = trace.mlp_deltas[idx]
            if mlp_delta is not None:
                dla_slots.append(("mlp", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(mlp_delta))

        if dla_vecs:
            projected = project_linear_delta_to_vocab(accessor, torch.stack(dla_vecs, dim=0))
            for row_idx, (kind, layer_idx) in enumerate(dla_slots):
                if kind == "attn":
                    attn_dla_full[layer_idx] = projected[row_idx]
                else:
                    mlp_dla_full[layer_idx] = projected[row_idx]

    return _FullVocabSideInternals(
        final_logits=trace.final_logits,
        layer_residuals=trace.layer_residuals,
        layer_logits=layer_logits,
        attn_dla_full=attn_dla_full,
        mlp_dla_full=mlp_dla_full,
        dla_residual_rel_error=trace.dla_residual_rel_error,
        lens_available=trace.lens_available,
        lens_unavailable_reason=trace.lens_unavailable_reason,
        lens_last_layer_error=trace.lens_last_layer_error,
        component_kinds=list(trace.component_kinds),
    )


def _assemble_token_internals(
    prompt_id: str,
    side: Literal["a", "b"],
    token_pos: int,
    token_a_id: int,
    token_b_id: int,
    data_a: _SideInternalsData,
    data_b: _SideInternalsData,
    tokenizer_a: PreTrainedTokenizerBase,
    tokenizer_b: PreTrainedTokenizerBase,
    *,
    oov_input_tokens_a: int = 0,
    oov_input_tokens_b: int = 0,
) -> TokenInternals:
    """Combine Model A and Model B side traces into a complete `TokenInternals` object."""
    la_final = torch.nan_to_num(data_a.final_logits.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    lb_final = torch.nan_to_num(data_b.final_logits.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    v_a = int(la_final.shape[0])
    v_b = int(lb_final.shape[0])
    shared_v = min(v_a, v_b)

    pa_final = F.softmax(la_final, dim=-1)
    pb_final = F.softmax(lb_final, dim=-1)

    # Top-k delta: merged union of top-6 from A and top-6 from B
    top6_a = torch.topk(pa_final, min(6, v_a)).indices.tolist()
    top6_b = torch.topk(pb_final, min(6, v_b)).indices.tolist()
    union_ids = list(dict.fromkeys([int(i) for i in top6_a] + [int(i) for i in top6_b]))

    top_k_delta: list[TopKDeltaItem] = []
    for tid in union_ids:
        in_a = tid < v_a
        in_b = tid < v_b
        pa = float(pa_final[tid].item()) if in_a else 0.0
        pb = float(pb_final[tid].item()) if in_b else 0.0
        ra = int((pa_final > pa_final[tid]).sum().item()) + 1 if in_a else None
        rb = int((pb_final > pb_final[tid]).sum().item()) + 1 if in_b else None
        loga = float(data_a.final_logits[tid].item()) if in_a else None
        logb = float(data_b.final_logits[tid].item()) if in_b else None
        if loga is not None and not math.isfinite(loga):
            loga = None
        if logb is not None and not math.isfinite(logb):
            logb = None
        dlog = round(logb - loga, 4) if (loga is not None and logb is not None) else None
        tok_text = _decode_single_token(tokenizer_b if in_b else tokenizer_a, tid)
        top_k_delta.append(
            TopKDeltaItem(
                token_id=tid,
                token_text=tok_text,
                prob_a=round(pa, 6),
                prob_b=round(pb, 6),
                rank_a=ra,
                rank_b=rb,
                logit_a=round(loga, 4) if loga is not None else None,
                logit_b=round(logb, 4) if logb is not None else None,
                delta_logit=dlog,
            )
        )
    top_k_delta.sort(key=lambda item: abs(item.delta_logit) if item.delta_logit is not None else 0.0, reverse=True)

    # Delta Logit Lens across layers (P0-1 self-verification + P1-1 layer-count tracking)
    num_layers_a = len(data_a.layer_residuals)
    num_layers_b = len(data_b.layer_residuals)
    layer_count_mismatch = num_layers_a != num_layers_b
    num_layers = min(num_layers_a, num_layers_b)

    lens_available = bool(data_a.lens_available and data_b.lens_available)
    lens_reasons = [r for r in (data_a.lens_unavailable_reason, data_b.lens_unavailable_reason) if r]
    lens_unavailable_reason = "; ".join(lens_reasons) if lens_reasons else None
    lens_last_err = round(max(data_a.lens_last_layer_error, data_b.lens_last_layer_error), 5)

    delta_logit_lens: list[LayerLensPoint] = []
    if lens_available:
        for l in range(num_layers):
            lla = torch.nan_to_num(data_a.layer_logits[l].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            llb = torch.nan_to_num(data_b.layer_logits[l].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            la_ta = float(lla[token_a_id].item()) if token_a_id < lla.shape[0] else 0.0
            la_tb = float(lla[token_b_id].item()) if token_b_id < lla.shape[0] else 0.0
            lb_ta = float(llb[token_a_id].item()) if token_a_id < llb.shape[0] else 0.0
            lb_tb = float(llb[token_b_id].item()) if token_b_id < llb.shape[0] else 0.0
            delta_diff = (lb_tb - lb_ta) - (la_tb - la_ta)

            # Mean-centered logit diff over shared vocab for top promoted/demoted tokens
            ca = lla[:shared_v] - lla[:shared_v].mean()
            cb = llb[:shared_v] - llb[:shared_v].mean()
            diff_vec = cb - ca
            promo_id = int(torch.argmax(diff_vec).item())
            demo_id = int(torch.argmin(diff_vec).item())

            delta_logit_lens.append(
                LayerLensPoint(
                    layer=l,
                    logit_a_token_a=round(la_ta, 4),
                    logit_a_token_b=round(la_tb, 4),
                    logit_b_token_a=round(lb_ta, 4),
                    logit_b_token_b=round(lb_tb, 4),
                    delta_logit_diff=round(delta_diff, 4),
                    top_promoted_token=_decode_single_token(tokenizer_b, promo_id),
                    top_promoted_delta=round(float(diff_vec[promo_id].item()), 4),
                    top_demoted_token=_decode_single_token(tokenizer_a, demo_id),
                    top_demoted_delta=round(float(diff_vec[demo_id].item()), 4),
                )
            )

    # Compared tokens that one side has no logit for: their logit counts as 0 on that side
    missing_note = "".join(
        f" (Model {name} has no logit for token ID {tid}; it counts as 0)"
        for name, size in (("A", v_a), ("B", v_b))
        for tid in dict.fromkeys((token_a_id, token_b_id))
        if tid >= size
    )

    inflection_layer: int | None = None
    largest_step_layer: int | None = None
    inflection_summary = ""
    if not lens_available:
        inflection_summary = lens_unavailable_reason or "Logit lens unavailable on this architecture"
    elif delta_logit_lens:
        inflection_layer, largest_step_layer, inflection_summary = summarize_inflection(
            delta_logit_lens,
            num_layers_a=num_layers_a,
            num_layers_b=num_layers_b,
            layer_count_mismatch=layer_count_mismatch,
        )
        if inflection_summary and missing_note and (largest_step_layer is not None or layer_count_mismatch):
            inflection_summary += missing_note

    # Residual stream shift (cosine_sim is None when hidden dimensions differ)
    residual_shift: list[LayerResidualPoint] = []
    for l in range(num_layers):
        ra_vec = torch.nan_to_num(data_a.layer_residuals[l].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        rb_vec = torch.nan_to_num(data_b.layer_residuals[l].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        na = float(ra_vec.norm().item())
        nb = float(rb_vec.norm().item())
        if ra_vec.shape == rb_vec.shape:
            l2_d = float((rb_vec - ra_vec).norm().item())
            cos_val = float(F.cosine_similarity(ra_vec.unsqueeze(0), rb_vec.unsqueeze(0), eps=1e-8).item())
            cos_sim: float | None = round(cos_val if math.isfinite(cos_val) else 0.0, 6)
        else:
            l2_d = abs(nb - na)
            cos_sim = None
        residual_shift.append(
            LayerResidualPoint(
                layer=l,
                norm_a=round(na if math.isfinite(na) else 0.0, 4),
                norm_b=round(nb if math.isfinite(nb) else 0.0, 4),
                l2_delta=round(l2_d if math.isfinite(l2_d) else 0.0, 4),
                cosine_sim=cos_sim,
            )
        )

    # Residual conservation & lens validity check for Block DLA
    rel_err = max(data_a.dla_residual_rel_error, data_b.dla_residual_rel_error)
    if (not lens_available) or rel_err > _DLA_CONSERVATION_MAX_REL_ERR:
        dla_reason = (
            "Block DLA disabled because last-layer logit lens verification failed."
            if not lens_available
            else (
                f"Block DLA disabled: attn+mlp does not conserve layer residual delta "
                f"(rel_err={rel_err:.2f}) on this architecture."
            )
        )
        return TokenInternals(
            token_ref=f"{prompt_id}.{side}.t{token_pos}",
            prompt_id=prompt_id,
            side=side,
            token_pos=token_pos,
            evidence_type="observational",
            token_a_id=token_a_id,
            token_a_text=_decode_single_token(tokenizer_a, token_a_id),
            token_b_id=token_b_id,
            token_b_text=_decode_single_token(tokenizer_b, token_b_id),
            num_layers_a=num_layers_a,
            num_layers_b=num_layers_b,
            layer_count_mismatch=layer_count_mismatch,
            lens_available=lens_available,
            lens_unavailable_reason=lens_unavailable_reason,
            lens_last_layer_error=lens_last_err,
            top_k_delta=top_k_delta,
            delta_logit_lens=delta_logit_lens,
            inflection_layer=inflection_layer,
            largest_step_layer=largest_step_layer,
            inflection_summary=inflection_summary,
            inflection_rule_version=INFLECTION_RULE_VERSION,
            residual_shift=residual_shift,
            block_dla=[],
            dla_available=False,
            dla_unavailable_reason=dla_reason,
            dla_residual_rel_error=round(rel_err, 4),
            dla_summary="DLA unavailable (lens/conservation check failed)",
            peak_layer_band=[],
            oov_input_tokens_a=oov_input_tokens_a,
            oov_input_tokens_b=oov_input_tokens_b,
        )

    # Block DLA (Attention/Mixer + MLP delta logit contribution to tok_B - tok_A).
    # P1-2: If a sublayer is missing on ONE side only (e.g. Mamba vs Llama MLP), treat the
    # missing side as 0.0 so the present side's contribution is NOT erased; None only if both missing.
    block_dla: list[LayerDLAPoint] = []
    for l in range(num_layers):
        aa = data_a.attn_dla_logits[l]
        ab = data_b.attn_dla_logits[l]
        if aa is None and ab is None:
            attn_delta: float | None = None
        else:
            va = float((aa[1] - aa[0]).item()) if aa is not None else 0.0
            vb = float((ab[1] - ab[0]).item()) if ab is not None else 0.0
            attn_delta = round(vb - va, 4)

        ma = data_a.mlp_dla_logits[l]
        mb = data_b.mlp_dla_logits[l]
        if ma is None and mb is None:
            mlp_delta: float | None = None
        else:
            va = float((ma[1] - ma[0]).item()) if ma is not None else 0.0
            vb = float((mb[1] - mb[0]).item()) if mb is not None else 0.0
            mlp_delta = round(vb - va, 4)

        if attn_delta is None and mlp_delta is None:
            tot_delta: float | None = None
        else:
            tot_delta = round((attn_delta or 0.0) + (mlp_delta or 0.0), 4)

        kind_a = data_a.component_kinds[l] if l < len(data_a.component_kinds) else None
        kind_b = data_b.component_kinds[l] if l < len(data_b.component_kinds) else None

        block_dla.append(
            LayerDLAPoint(
                layer=l,
                attn_delta_logit=attn_delta,
                mlp_delta_logit=mlp_delta,
                total_delta_logit=tot_delta,
                component_kind_a=kind_a,
                component_kind_b=kind_b,
            )
        )

    peak_layer_band: list[int] = []
    dla_summary = ""
    if block_dla:
        if layer_count_mismatch:
            dla_summary = (
                f"Layer counts differ (A={num_layers_a}L vs B={num_layers_b}L); "
                f"showing unaligned shared prefix L0-L{num_layers - 1} without peak share."
            )
        else:
            peak_layer_band, dla_summary = _summarize_block_dla(
                block_dla, shift=delta_logit_lens[-1].delta_logit_diff
            )
            if peak_layer_band:
                dla_summary += missing_note

    return TokenInternals(
        token_ref=f"{prompt_id}.{side}.t{token_pos}",
        prompt_id=prompt_id,
        side=side,
        token_pos=token_pos,
        evidence_type="observational",
        token_a_id=token_a_id,
        token_a_text=_decode_single_token(tokenizer_a, token_a_id),
        token_b_id=token_b_id,
        token_b_text=_decode_single_token(tokenizer_b, token_b_id),
        num_layers_a=num_layers_a,
        num_layers_b=num_layers_b,
        layer_count_mismatch=layer_count_mismatch,
        lens_available=lens_available,
        lens_unavailable_reason=lens_unavailable_reason,
        lens_last_layer_error=lens_last_err,
        top_k_delta=top_k_delta,
        delta_logit_lens=delta_logit_lens,
        inflection_layer=inflection_layer,
        largest_step_layer=largest_step_layer,
        inflection_summary=inflection_summary,
        inflection_rule_version=INFLECTION_RULE_VERSION,
        residual_shift=residual_shift,
        block_dla=block_dla,
        dla_available=True,
        dla_unavailable_reason=None,
        dla_residual_rel_error=round(rel_err, 4),
        dla_summary=dla_summary,
        peak_layer_band=peak_layer_band,
        oov_input_tokens_a=oov_input_tokens_a,
        oov_input_tokens_b=oov_input_tokens_b,
    )


def _estimate_eta_sec(prompt_durations: list[float], total: int) -> float | None:
    """Estimate remaining seconds from per-prompt wall durations (excluding model load & warmup).

    Returns None when there is not yet a reliable basis (fewer than 3 prompts on suites of 5+,
    or fewer than 2 prompts on smaller suites) or when no prompts remain.
    """
    done = len(prompt_durations)
    remaining = total - done
    if remaining <= 0:
        return None
    min_samples = 3 if total >= 5 else 2
    if done < min_samples:
        return None

    samples = list(prompt_durations)
    # Drop a clear prompt-0 JIT/shader warmup spike once we have >= 3 samples.
    # Compare against max(samples[1:]) so a normal full-length prompt 0 is never dropped
    # just because later prompts stopped early on EOS.
    if len(samples) >= 3:
        rest_max = max(samples[1:])
        if rest_max > 0 and samples[0] > 2.0 * rest_max:
            samples = samples[1:]

    # Use mean rather than median so bimodal suites (fast EOS vs max_tokens answers)
    # reflect the true expected time per prompt without cliff-jumping at 50/50 splits.
    per_prompt = sum(samples) / len(samples)
    return round(max(0.0, per_prompt * remaining), 2)


def _select_top_n_candidates(
    prompts: list[PromptDiffResult],
    top_n: int,
) -> list[tuple[PromptDiffResult, int, Literal["a", "b"]]]:
    """Select up to `top_n` highest-priority `(prompt, token_pos, side)` targets for X-ray."""
    if top_n <= 0:
        return []

    scored: list[tuple[float, int, PromptDiffResult, int, Literal["a", "b"]]] = []
    for p_rank, pr in enumerate(prompts):
        if not pr.lockstep_tokens or pr.lockstep_source == "none":
            continue
        side: Literal["a", "b"] = pr.lockstep_source
        # Score each token in this prompt, boosting the top token of each prompt for diversity
        per_prompt: list[tuple[float, int]] = []
        for td in pr.lockstep_tokens:
            tok_score = td.kl * 10.0
            if td.is_confident_flip:
                tok_score += 1000.0
            elif td.is_rank1_flip:
                tok_score += 200.0
            per_prompt.append((tok_score, td.pos))
        per_prompt.sort(key=lambda x: x[0], reverse=True)
        for rank_in_prompt, (tok_score, pos) in enumerate(per_prompt[:top_n]):
            diversity_bonus = 50.0 if rank_in_prompt == 0 else -10.0 * rank_in_prompt
            combined = tok_score + pr.triage_score * 0.1 + diversity_bonus
            scored.append((combined, -p_rank, pr, pos, side))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    selected: list[tuple[PromptDiffResult, int, Literal["a", "b"]]] = []
    seen: set[tuple[str, int]] = set()
    for _, _, pr, pos, side in scored:
        key = (pr.prompt_id, pos)
        if key in seen:
            continue
        seen.add(key)
        selected.append((pr, pos, side))
        if len(selected) >= top_n:
            break
    return selected


def _is_fatal_engine_error(exc: BaseException) -> bool:
    """True for errors that would also stop every later prompt: out of memory, or a broken CUDA context."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (isinstance(oom_cls, type) and isinstance(exc, oom_cls)):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "device-side assert" in text or "cuda error" in text


def _describe_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _failed_prompt_result(item: PromptItem, error: str) -> PromptDiffResult:
    """Record a prompt that could not run, so the other prompts still give results."""
    result = PromptDiffResult(
        prompt_id=item.id,
        tag=item.tag,
        category=item.category,
        prompt_text=item.display_prompt(),
        original_prompt=item.model_copy(deep=True),
        error=error,
    )
    result.triage_score = compute_triage_score(result)
    return result


def _oov_caution(oov_a: int, oov_b: int) -> str | None:
    parts = [f"Model {name} has no embedding for {n} input token(s)" for name, n in (("A", oov_a), ("B", oov_b)) if n]
    if not parts:
        return None
    return (
        f"{' and '.join(parts)}. Each one was replaced by a substitute token on that side, "
        "so KL and flips after it also show the effect of the replacement."
    )


class DiffEngine:
    """PyTorch / HuggingFace / PEFT diff and click-to-X-ray interpretability engine."""

    def __init__(
        self,
        ref_a: ModelRef,
        ref_b: ModelRef,
        *,
        dtype: str = "bf16",
        device: str | None = None,
        gpu_index: int | None = None,
        sequential: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        self.ref_a = ref_a
        self.ref_b = ref_b
        self.dtype = dtype
        self.device_spec = device
        self.gpu_index = gpu_index
        self.sequential = sequential
        self.trust_remote_code = trust_remote_code
        self._handle: ModelHandle | None = None
        self._on_load_side: Callable[[Literal["a", "b"]], None] | None = None
        self._on_download_progress: Callable[[Literal["a", "b"], int, int | None], None] | None = None
        # Fingerprints of the local checkpoints that the current handle loaded
        self._loaded_fingerprints: dict[str, str | None] = {"a": None, "b": None}

    @property
    def handle(self) -> ModelHandle:
        if self._handle is None:
            # Fingerprint before the load: a checkpoint that changes during the load then counts as changed
            self._loaded_fingerprints = self._disk_fingerprints()
            self._handle = load_model_pair(
                self.ref_a,
                self.ref_b,
                dtype=self.dtype,
                device=self.device_spec,
                gpu_index=self.gpu_index,
                sequential=self.sequential,
                trust_remote_code=self.trust_remote_code,
                eager=True,
                on_load_side=self._on_load_side,
                on_download_progress=self._on_download_progress,
            )
        return self._handle

    def _disk_fingerprints(self) -> dict[str, str | None]:
        return {
            side: fingerprint_model_ref(ref) if ref.kind == "local" else None
            for side, ref in (("a", self.ref_a), ("b", self.ref_b))
        }

    def _check_fingerprints(self, expected_a: str | None, expected_b: str | None) -> None:
        """Raise `ValueError("CHECKPOINT_CHANGED: ...")` if this engine uses other weights than expected.

        Sides without an expected fingerprint are not checked.
        """
        h = self.handle
        # Sequential mode reads the weights from disk again on every model switch
        current = self._disk_fingerprints() if h.strategy == "sequential" else self._loaded_fingerprints
        for side, ref, expected in (("a", self.ref_a, expected_a), ("b", self.ref_b, expected_b)):
            if expected and current[side] and current[side] != expected:
                raise checkpoint_changed_error(ref, side)

    @contextmanager
    def _unload_on_failure(self, *, keep_loaded: tuple[type[BaseException], ...] = ()) -> Iterator[None]:
        """Free the models when the body fails, except for the bad-input errors in `keep_loaded`."""
        try:
            yield
        except keep_loaded:
            raise
        except BaseException as exc:
            release_exception_frames(exc)
            self.unload()
            raise

    def _emit_progress(
        self,
        on_progress: ProgressCallback | None,
        progress: RunProgress,
        prompt_result: PromptDiffResult | None = None,
    ) -> None:
        if on_progress is not None:
            on_progress(progress, prompt_result)

    def _build_prompt_result(
        self,
        item: PromptItem,
        rendered_a: str,
        rendered_b: str,
        prompt_ids_a: list[int],
        prompt_ids_b: list[int],
        gen_a: _PromptSideGen,
        gen_b: _PromptSideGen,
        logits_a: torch.Tensor,
        logits_b: torch.Tensor,
        lockstep_source: Literal["a", "b", "none"],
        lockstep_ids: list[int],
        sampling: SamplingConfig,
        thresholds: ThresholdConfig,
        noise_floor_kl: float,
        *,
        non_finite_mask_b: torch.Tensor | None = None,
        oov_input_tokens_a: int = 0,
        oov_input_tokens_b: int = 0,
    ) -> PromptDiffResult:
        h = self.handle
        prim_a = gen_a.primary
        prim_b = gen_b.primary

        segments_a = segment_completion(prim_a.text)
        segments_b = segment_completion(prim_b.text)

        checks_a, passed_a = evaluate_checks(item.checks, prim_a.text, prim_a.stop_reason)
        checks_b, passed_b = evaluate_checks(item.checks, prim_b.text, prim_b.stop_reason)

        k_samples = max(1, int(sampling.k)) if sampling.mode == "sampled" else 1
        pass_count_a: int | None = None
        pass_count_b: int | None = None
        sample_caution: str | None = None

        if k_samples > 1:
            if item.checks:
                pass_count_a = sum(
                    1
                    for o in gen_a.all_outputs
                    if evaluate_checks(item.checks, o.text, o.stop_reason)[1] is True
                )
                pass_count_b = sum(
                    1
                    for o in gen_b.all_outputs
                    if evaluate_checks(item.checks, o.text, o.stop_reason)[1] is True
                )
                passed_a = pass_count_a >= (k_samples + 1) // 2
                passed_b = pass_count_b >= (k_samples + 1) // 2
                if k_samples < 10:
                    sample_caution = (
                        f"Small sample size (k={k_samples}): pass counts "
                        f"({pass_count_a}/{k_samples} vs {pass_count_b}/{k_samples}) "
                        "have wide variance; treat pass-rate deltas with caution."
                    )
            elif k_samples < 10:
                sample_caution = (
                    f"Small sample size (k={k_samples}): stochastic sampling variance "
                    "may account for surface differences."
                )

        check_delta = compute_check_delta(passed_a, passed_b)

        lockstep_tokens: list[TokenDiff] = []
        has_non_finite = False
        non_finite_side: Literal["a", "b", "both", "none"] = "none"
        if lockstep_source != "none" and lockstep_ids:
            lockstep_tokens, has_non_finite, non_finite_side = _compute_lockstep_token_diffs_with_health(
                lockstep_ids=lockstep_ids,
                logits_a=logits_a,
                logits_b=logits_b,
                tokenizer_a=h.tokenizer_a,
                tokenizer_b=h.tokenizer_b,
                lockstep_source=lockstep_source,
                thresholds=thresholds,
                non_finite_mask_b=non_finite_mask_b,
            )
            seg_target = segments_b if lockstep_source == "b" else segments_a
            tok_target = h.tokenizer_b if lockstep_source == "b" else h.tokenizer_a
            _map_tokens_to_segments(lockstep_ids, lockstep_tokens, seg_target, tok_target)

        confident_flips = sum(1 for t in lockstep_tokens if t.is_confident_flip)
        rank1_flips = sum(1 for t in lockstep_tokens if t.is_rank1_flip)
        mean_kl = sum(t.kl for t in lockstep_tokens) / len(lockstep_tokens) if lockstep_tokens else 0.0
        max_kl = max((t.kl for t in lockstep_tokens), default=0.0)

        answer_kls = [t.kl for t in lockstep_tokens if t.segment == "answer"]
        think_kls = [t.kl for t in lockstep_tokens if t.segment == "think"]
        answer_mean_kl = (sum(answer_kls) / len(answer_kls)) if answer_kls else mean_kl
        think_mean_kl = round(sum(think_kls) / len(think_kls), 6) if think_kls else None

        effective_floor = max(float(noise_floor_kl), _NOISE_FLOOR_MIN)
        calibrated_div = mean_kl / effective_floor

        prompt_ids_canonical = prompt_ids_b if lockstep_source == "b" else prompt_ids_a

        result = PromptDiffResult(
            prompt_id=item.id,
            tag=item.tag,
            category=item.category,
            prompt_text=item.display_prompt(),
            original_prompt=item.model_copy(deep=True),
            rendered_prompt_a=rendered_a,
            rendered_prompt_b=rendered_b,
            rendered_prompt_match=(rendered_a == rendered_b),
            prompt_token_count_a=len(prompt_ids_a),
            prompt_token_count_b=len(prompt_ids_b),
            text_a=prim_a.text,
            text_b=prim_b.text,
            stop_reason_a=prim_a.stop_reason,
            stop_reason_b=prim_b.stop_reason,
            token_count_a=len(prim_a.token_ids),
            token_count_b=len(prim_b.token_ids),
            segments_a=segments_a,
            segments_b=segments_b,
            k_samples=k_samples,
            pass_count_a=pass_count_a,
            pass_count_b=pass_count_b,
            sample_caution=sample_caution,
            checks_a=checks_a,
            checks_b=checks_b,
            passed_a=passed_a,
            passed_b=passed_b,
            check_delta=check_delta,  # type: ignore[arg-type]
            lockstep_source=lockstep_source,
            lockstep_tokens=lockstep_tokens,
            confident_flips=confident_flips,
            rank1_flips=rank1_flips,
            mean_kl=round(mean_kl, 6),
            max_kl=round(max_kl, 6),
            answer_mean_kl=round(answer_mean_kl, 6),
            think_mean_kl=think_mean_kl,
            calibrated_divergence=round(calibrated_div, 4),
            noise_floor_kl=round(effective_floor, 6),
            has_non_finite_logits=has_non_finite,
            non_finite_side=non_finite_side,
            oov_input_tokens_a=oov_input_tokens_a,
            oov_input_tokens_b=oov_input_tokens_b,
            lockstep_caution=_oov_caution(oov_input_tokens_a, oov_input_tokens_b),
            checkpoint_fingerprint_a=self._loaded_fingerprints["a"],
            checkpoint_fingerprint_b=self._loaded_fingerprints["b"],
            prompt_token_ids=prompt_ids_canonical,
            prompt_token_ids_a=list(prompt_ids_a),
            prompt_token_ids_b=list(prompt_ids_b),
            completion_token_ids_a=prim_a.token_ids,
            completion_token_ids_b=prim_b.token_ids,
        )
        result.triage_score = compute_triage_score(result)
        return result

    def _prompt_ids_for_side(self, prompt_result: PromptDiffResult, side: Literal["a", "b"]) -> list[int]:
        if side == "a":
            return list(prompt_result.prompt_token_ids_a or prompt_result.prompt_token_ids)
        return list(prompt_result.prompt_token_ids_b or prompt_result.prompt_token_ids)

    def _build_prefix_for_internals(
        self,
        prompt_result: PromptDiffResult,
        token_pos: int,
        side: Literal["a", "b"],
    ) -> list[int]:
        completion_ids = (
            prompt_result.completion_token_ids_b
            if side == "b" and prompt_result.completion_token_ids_b
            else prompt_result.completion_token_ids_a
        )
        if token_pos < 0 or token_pos > len(completion_ids):
            raise IndexError(
                f"token_pos={token_pos} out of range for completion length {len(completion_ids)}"
            )
        prefix = self._prompt_ids_for_side(prompt_result, side) + completion_ids[:token_pos]
        if not prefix:
            raise ValueError("Cannot compute internals on an empty token prefix.")
        return prefix

    def _score_completion(
        self,
        model: nn.Module,
        side: Literal["a", "b"],
        prompt_ids: list[int],
        completion_ids: list[int],
    ) -> tuple[torch.Tensor, int]:
        """Return the lockstep logits of one side, and how many context tokens needed a substitute."""
        h = self.handle
        tok = h.get_tokenizer(side)
        safe_prompt, _ = clamp_token_ids(model, tok, prompt_ids)
        safe_completion, _ = clamp_token_ids(model, tok, completion_ids)
        logits = _forward_completion_logits(model, safe_prompt, safe_completion, h.device)
        if not completion_ids:
            return logits, 0
        # The last completion token is never the context of a scored token, so it is not counted
        _, oov_context = clamp_token_ids(model, tok, prompt_ids + completion_ids[:-1])
        return logits, oov_context

    def _single_side_final_logits(self, side: Literal["a", "b"], prefix: list[int]) -> torch.Tensor:
        h = self.handle
        with h.use_model(side) as model:
            safe_prefix, _ = clamp_token_ids(model, h.get_tokenizer(side), prefix)
            inp = torch.tensor([safe_prefix], dtype=torch.long, device=h.device)
            try:
                out = model(input_ids=inp, use_cache=False)
            except TypeError:
                out = model(input_ids=inp)
            return (out.logits if hasattr(out, "logits") else out[0])[0, -1].detach().float().cpu()

    def _single_side_internals(
        self,
        side: Literal["a", "b"],
        prefix: list[int],
        token_a_id: int,
        token_b_id: int,
    ) -> tuple[_SideInternalsData, int]:
        h = self.handle
        with h.use_model(side) as model:
            safe_prefix, oov = clamp_token_ids(model, h.get_tokenizer(side), prefix)
            return _extract_side_internals(model, safe_prefix, token_a_id, token_b_id), oov

    def _single_side_full_vocab_internals(
        self,
        side: Literal["a", "b"],
        prefix: list[int],
    ) -> tuple[_FullVocabSideInternals, int]:
        h = self.handle
        with h.use_model(side) as model:
            safe_prefix, oov = clamp_token_ids(model, h.get_tokenizer(side), prefix)
            acc = ModelAccessor(model)
            inp = torch.tensor([safe_prefix], dtype=torch.long)
            trace = capture_position_trace(model, inp, target_pos=len(safe_prefix) - 1, accessor=acc)
            return _project_trace_full_vocab_dla(acc, trace), oov

    def _single_side_resolve_and_internals(
        self,
        second_side: Literal["a", "b"],
        prefix: list[int],
        first_side: Literal["a", "b"],
        first_final_logits: torch.Tensor,
    ) -> tuple[_SideInternalsData, int, int, int]:
        h = self.handle
        with h.use_model(second_side) as model:
            safe_prefix, oov = clamp_token_ids(model, h.get_tokenizer(second_side), prefix)
            acc = ModelAccessor(model)
            inp = torch.tensor([safe_prefix], dtype=torch.long)
            trace = capture_position_trace(model, inp, target_pos=len(safe_prefix) - 1, accessor=acc)
            if first_side == "a":
                tok_a, tok_b = _choose_comparison_tokens(first_final_logits, trace.final_logits)
            else:
                tok_a, tok_b = _choose_comparison_tokens(trace.final_logits, first_final_logits)
            data_second = _project_trace_data(acc, trace, tok_a, tok_b)
            return data_second, oov, tok_a, tok_b

    def _single_side_trace(self, side: Literal["a", "b"], prefix: list[int]) -> tuple[PositionTrace, int]:
        h = self.handle
        with h.use_model(side) as model:
            safe_prefix, oov = clamp_token_ids(model, h.get_tokenizer(side), prefix)
            inp = torch.tensor([safe_prefix], dtype=torch.long)
            trace = capture_position_trace(
                model, inp, target_pos=len(safe_prefix) - 1, accessor=ModelAccessor(model)
            )
            return trace, oov

    def compute_internals_for_prompt(
        self,
        prompt_result: PromptDiffResult,
        token_pos: int,
        side: Literal["a", "b"] = "b",
    ) -> TokenInternals:
        """Compute click-to-X-ray internals (Delta Logit Lens, residual shift, Block DLA).

        Raises `ValueError("CHECKPOINT_CHANGED: ...")` if a local checkpoint is not the one that
        produced `prompt_result`. Any other failure of the forward pass unloads the models.
        """
        with self._unload_on_failure(keep_loaded=(IndexError, ValueError)):
            self._check_fingerprints(
                prompt_result.checkpoint_fingerprint_a, prompt_result.checkpoint_fingerprint_b
            )
            return self._compute_internals(prompt_result, token_pos, side)

    def _compute_internals(
        self,
        prompt_result: PromptDiffResult,
        token_pos: int,
        side: Literal["a", "b"],
    ) -> TokenInternals:
        h = self.handle
        prefix = self._build_prefix_for_internals(prompt_result, token_pos, side)

        # Resolve comparison tokens from lockstep data if available for the same side
        token_a_id: int | None = None
        token_b_id: int | None = None
        if side == prompt_result.lockstep_source and 0 <= token_pos < len(prompt_result.lockstep_tokens):
            td = prompt_result.lockstep_tokens[token_pos]
            if td.top1_id_a != td.top1_id_b:
                token_a_id, token_b_id = td.top1_id_a, td.top1_id_b
            elif len(td.top_k_b) >= 2:
                token_a_id, token_b_id = td.top1_id_a, td.top_k_b[1].token_id

        if h.strategy == "sequential":
            # Start with whichever side is already loaded so every X-ray click needs at most 1 reload.
            # Each helper exits its scope before the other side loads (zero leaked model refs!).
            first_side: Literal["a", "b"] = h._sequential_side or "a"
            second_side: Literal["a", "b"] = "b" if first_side == "a" else "a"

            if token_a_id is None or token_b_id is None:
                full_first, oov_first = self._single_side_full_vocab_internals(first_side, prefix)
                data_second, oov_second, token_a_id, token_b_id = self._single_side_resolve_and_internals(
                    second_side, prefix, first_side, full_first.final_logits
                )
                data_first = full_first.select_tokens(token_a_id, token_b_id)
            else:
                data_first, oov_first = self._single_side_internals(first_side, prefix, token_a_id, token_b_id)
                data_second, oov_second = self._single_side_internals(second_side, prefix, token_a_id, token_b_id)

            if first_side == "a":
                data_a, oov_a, data_b, oov_b = data_first, oov_first, data_second, oov_second
            else:
                data_a, oov_a, data_b, oov_b = data_second, oov_second, data_first, oov_first
        else:
            # dual or lora_hot_swap: capture traces directly
            trace_a, oov_a = self._single_side_trace("a", prefix)
            trace_b, oov_b = self._single_side_trace("b", prefix)

            if token_a_id is None or token_b_id is None:
                token_a_id, token_b_id = _choose_comparison_tokens(trace_a.final_logits, trace_b.final_logits)

            with h.use_model("a") as model_a:
                data_a = _project_trace_data(ModelAccessor(model_a), trace_a, token_a_id, token_b_id)
            with h.use_model("b") as model_b:
                data_b = _project_trace_data(ModelAccessor(model_b), trace_b, token_a_id, token_b_id)

        return _assemble_token_internals(
            prompt_id=prompt_result.prompt_id,
            side=side,
            token_pos=token_pos,
            token_a_id=token_a_id,
            token_b_id=token_b_id,
            data_a=data_a,
            data_b=data_b,
            tokenizer_a=h.tokenizer_a,
            tokenizer_b=h.tokenizer_b,
            oov_input_tokens_a=oov_a,
            oov_input_tokens_b=oov_b,
        )

    # ------------------------------------------------------------------
    # Sequential-mode isolated phase helpers (ensures Model A & B are
    # never co-resident in local variables across phase boundaries)
    # ------------------------------------------------------------------

    def _seq_phase_b_generate_and_score(
        self,
        prompts: list[PromptItem],
        rendered_list: list[tuple[str, list[int], str, list[int]]],
        sampling: SamplingConfig,
        logits_b_store: _SequentialLogitsStore,
        on_progress: ProgressCallback | None,
        prompt_errors: dict[int, str],
    ) -> tuple[list[_PromptSideGen | None], list[int]]:
        h = self.handle
        total = len(prompts)
        gens_b: list[_PromptSideGen | None] = []
        oovs_b: list[int] = []
        pass1_durations: list[float] = []
        with h.use_model("b") as model_b:
            vram_used, vram_total = get_vram_stats(h.device)
            self._emit_progress(
                on_progress,
                RunProgress(
                    stage="running",
                    message=f"Model B: 0/{total} (pass 1/2)",
                    completed_prompts=0,
                    total_prompts=total,
                    vram_used_gb=vram_used,
                    vram_total_gb=vram_total,
                    side="b",
                    pass_index=1,
                    pass_count=2,
                    pass_completed=0,
                ),
            )
            for idx, (_, _, _, ids_b) in enumerate(rendered_list):
                t_prompt0 = time.monotonic()
                gens_b.append(None)
                oovs_b.append(0)
                # Every prompt gets an entry in the store, because entries are found by position
                logits_b = torch.empty((0, 0), dtype=torch.float32)
                if idx not in prompt_errors:
                    with self._isolate_prompt_errors(idx, prompt_errors):
                        gen_b = _generate_for_prompt(model_b, h.tokenizer_b, ids_b, sampling, h.device)
                        if gen_b.primary.token_ids:
                            logits_b, oovs_b[idx] = self._score_completion(
                                model_b, "b", ids_b, gen_b.primary.token_ids
                            )
                        gens_b[idx] = gen_b
                logits_b_store.append(logits_b)
                pass1_durations.append(time.monotonic() - t_prompt0)
                pass_done = idx + 1
                eta = _estimate_eta_sec(pass1_durations, total * 2)
                vram_used, vram_total = get_vram_stats(h.device)
                self._emit_progress(
                    on_progress,
                    RunProgress(
                        stage="running",
                        message=f"Model B: {pass_done}/{total} (pass 1/2, {prompts[idx].id})",
                        completed_prompts=0,
                        total_prompts=total,
                        eta_sec=eta,
                        vram_used_gb=vram_used,
                        vram_total_gb=vram_total,
                        side="b",
                        pass_index=1,
                        pass_count=2,
                        pass_completed=pass_done,
                    ),
                )
        return gens_b, oovs_b

    def _seq_phase_a_generate_score_and_internals(
        self,
        prompts: list[PromptItem],
        rendered_list: list[tuple[str, list[int], str, list[int]]],
        sample_noise_ids: list[int],
        gens_b: list[_PromptSideGen | None],
        oovs_b: list[int],
        logits_b_store: _SequentialLogitsStore,
        deferred_a_logits_store: _SequentialLogitsStore,
        sampling: SamplingConfig,
        thresholds: ThresholdConfig,
        top_n_internals: int,
        prompt_durations: list[float],
        on_progress: ProgressCallback | None,
        prompt_errors: dict[int, str],
    ) -> tuple[float, list[PromptDiffResult], list[_SideACapture], list[_DeferredSideAPrompt]]:
        h = self.handle
        total = len(prompts)
        prompt_results: list[PromptDiffResult] = []
        side_a_cache: list[_SideACapture] = []
        deferred_a: list[_DeferredSideAPrompt] = []

        with h.use_model("a") as model_a:
            vram_used, vram_total = get_vram_stats(h.device)
            self._emit_progress(
                on_progress,
                RunProgress(
                    stage="running",
                    message=f"Model A: 0/{total} (pass 2/2)",
                    completed_prompts=0,
                    total_prompts=total,
                    vram_used_gb=vram_used,
                    vram_total_gb=vram_total,
                    side="a",
                    pass_index=2,
                    pass_count=2,
                    pass_completed=0,
                ),
            )
            noise_floor_kl = _estimate_noise_floor(model_a, sample_noise_ids, h.device)
            for idx, item in enumerate(prompts):
                t_prompt0 = time.monotonic()
                ra, ids_a, rb, ids_b = rendered_list[idx]
                logits_b, nf_mask_b = logits_b_store.pop(idx)
                pr: PromptDiffResult | None = None
                gen_b = gens_b[idx]
                if gen_b is not None and idx not in prompt_errors:
                    with self._isolate_prompt_errors(idx, prompt_errors):
                        gen_a = _generate_for_prompt(model_a, h.tokenizer_a, ids_a, sampling, h.device)
                        plan = _plan_lockstep(ids_a, ids_b, gen_a, gen_b)
                        if plan.source == "a":
                            # Rare fallback: Model B produced 0 tokens while A produced >= 1.
                            # Score A now and finish scoring B in Pass 3.
                            logits_a, oov_a = self._score_completion(
                                model_a, "a", plan.prompt_ids, plan.completion_ids
                            )
                            deferred_a_logits_store.append(logits_a)
                            deferred_a.append(
                                _DeferredSideAPrompt(idx, item, rendered_list[idx], gen_a, gen_b, plan, oov_a)
                            )
                            del logits_a, logits_b, nf_mask_b
                            continue
                        plan.oov_b = oovs_b[idx]
                        logits_a, oov_a = self._score_completion(
                            model_a, "a", plan.prompt_ids, plan.completion_ids
                        )
                        pr = self._build_prompt_result(
                            item=item,
                            rendered_a=ra,
                            rendered_b=rb,
                            prompt_ids_a=ids_a,
                            prompt_ids_b=ids_b,
                            gen_a=gen_a,
                            gen_b=gen_b,
                            logits_a=logits_a,
                            logits_b=logits_b,
                            lockstep_source=plan.source,
                            lockstep_ids=plan.completion_ids,
                            sampling=sampling,
                            thresholds=thresholds,
                            noise_floor_kl=noise_floor_kl,
                            non_finite_mask_b=nf_mask_b,
                            oov_input_tokens_a=oov_a,
                            oov_input_tokens_b=plan.oov_b,
                        )
                        del logits_a
                del logits_b, nf_mask_b
                if pr is None:
                    pr = _failed_prompt_result(item, prompt_errors[idx])
                prompt_results.append(pr)
                prompt_durations.append(time.monotonic() - t_prompt0)
                self._emit_prompt_done(
                    on_progress,
                    pr,
                    len(prompt_results),
                    total,
                    prompt_durations,
                    side="a",
                    pass_index=2,
                    pass_count=2,
                    pass_completed=idx + 1,
                )

            if not deferred_a:
                prompt_results.sort(key=lambda r: r.triage_score, reverse=True)
                candidates = _select_top_n_candidates(prompt_results, top_n_internals)
                if candidates:
                    self._emit_progress(
                        on_progress,
                        RunProgress(
                            stage="internals",
                            message=f"Capturing X-ray internals (Model A) for {len(candidates)} token(s)...",
                            completed_prompts=total,
                            total_prompts=total,
                            side="a",
                        ),
                    )
                    acc_a = ModelAccessor(model_a)
                    for pr, tok_pos, side in candidates:
                        ref_key = f"{pr.prompt_id}.{side}.t{tok_pos}"
                        try:
                            prefix = self._build_prefix_for_internals(pr, tok_pos, side)
                            td = pr.lockstep_tokens[tok_pos]
                            tok_a_id = td.top1_id_a
                            tok_b_id = (
                                td.top1_id_b
                                if td.top1_id_b != td.top1_id_a
                                else (td.top_k_b[1].token_id if len(td.top_k_b) >= 2 else td.top1_id_b)
                            )
                            safe_prefix, oov_a = clamp_token_ids(model_a, h.tokenizer_a, prefix)
                            data_a = _extract_side_internals(model_a, safe_prefix, tok_a_id, tok_b_id, accessor=acc_a)
                            side_a_cache.append(_SideACapture(pr, tok_pos, side, tok_a_id, tok_b_id, data_a, oov_a))
                        except Exception as exc:
                            pr.internals_errors[ref_key] = f"Internals capture failed on side A: {_describe_error(exc)}"

        return noise_floor_kl, prompt_results, side_a_cache, deferred_a

    def _seq_phase_b_deferred_and_internals(
        self,
        deferred_a: list[_DeferredSideAPrompt],
        deferred_a_logits_store: _SequentialLogitsStore,
        prompt_results: list[PromptDiffResult],
        sampling: SamplingConfig,
        thresholds: ThresholdConfig,
        noise_floor_kl: float,
        total: int,
        prompt_durations: list[float],
        on_progress: ProgressCallback | None,
        prompt_errors: dict[int, str],
    ) -> None:
        h = self.handle
        with h.use_model("b") as model_b:
            for d_idx, entry in enumerate(deferred_a):
                t_prompt0 = time.monotonic()
                logits_a, _ = deferred_a_logits_store.pop(d_idx)
                ra, ids_a, rb, ids_b = entry.rendered
                pr: PromptDiffResult | None = None
                with self._isolate_prompt_errors(entry.idx, prompt_errors):
                    logits_b, oov_b = self._score_completion(
                        model_b, "b", entry.plan.prompt_ids, entry.plan.completion_ids
                    )
                    pr = self._build_prompt_result(
                        item=entry.item,
                        rendered_a=ra,
                        rendered_b=rb,
                        prompt_ids_a=ids_a,
                        prompt_ids_b=ids_b,
                        gen_a=entry.gen_a,
                        gen_b=entry.gen_b,
                        logits_a=logits_a,
                        logits_b=logits_b,
                        lockstep_source=entry.plan.source,
                        lockstep_ids=entry.plan.completion_ids,
                        sampling=sampling,
                        thresholds=thresholds,
                        noise_floor_kl=noise_floor_kl,
                        oov_input_tokens_a=entry.oov_a,
                        oov_input_tokens_b=oov_b,
                    )
                    del logits_b
                del logits_a
                if pr is None:
                    pr = _failed_prompt_result(entry.item, prompt_errors[entry.idx])
                prompt_results.append(pr)
                prompt_durations.append(time.monotonic() - t_prompt0)
                self._emit_prompt_done(
                    on_progress,
                    pr,
                    len(prompt_results),
                    total,
                    prompt_durations,
                    side="b",
                    pass_index=2,
                    pass_count=2,
                    pass_completed=len(prompt_results),
                )

    def _seq_phase_b_internals(
        self,
        side_a_cache: list[_SideACapture],
        *,
        total: int,
        on_progress: ProgressCallback | None,
    ) -> None:
        h = self.handle
        with h.use_model("b") as model_b:
            self._emit_progress(
                on_progress,
                RunProgress(
                    stage="internals",
                    message=f"Capturing X-ray internals (Model B) for {len(side_a_cache)} token(s)...",
                    completed_prompts=total,
                    total_prompts=total,
                    side="b",
                ),
            )
            acc_b = ModelAccessor(model_b)
            for cap in side_a_cache:
                pr = cap.prompt_result
                ref_key = f"{pr.prompt_id}.{cap.side}.t{cap.token_pos}"
                try:
                    prefix = self._build_prefix_for_internals(pr, cap.token_pos, cap.side)
                    safe_prefix, oov_b = clamp_token_ids(model_b, h.tokenizer_b, prefix)
                    data_b = _extract_side_internals(
                        model_b, safe_prefix, cap.token_a_id, cap.token_b_id, accessor=acc_b
                    )
                    internals = _assemble_token_internals(
                        prompt_id=pr.prompt_id,
                        side=cap.side,
                        token_pos=cap.token_pos,
                        token_a_id=cap.token_a_id,
                        token_b_id=cap.token_b_id,
                        data_a=cap.data_a,
                        data_b=data_b,
                        tokenizer_a=h.tokenizer_a,
                        tokenizer_b=h.tokenizer_b,
                        oov_input_tokens_a=cap.oov_a,
                        oov_input_tokens_b=oov_b,
                    )
                    pr.internals[internals.token_ref] = internals
                except Exception as exc:
                    pr.internals_errors[ref_key] = f"Internals capture failed on side B: {_describe_error(exc)}"

    @contextmanager
    def _isolate_prompt_errors(self, idx: int, prompt_errors: dict[int, str]) -> Iterator[None]:
        """Record a failure of prompt `idx` and go on, unless it would also stop every later prompt.

        Only per-prompt work belongs in the body. A failed model load must stop the run.
        """
        try:
            yield
        except Exception as exc:
            if _is_fatal_engine_error(exc):
                raise
            prompt_errors[idx] = _describe_error(exc)

    def _emit_prompt_done(
        self,
        on_progress: ProgressCallback | None,
        pr: PromptDiffResult,
        completed: int,
        total: int,
        prompt_durations: list[float],
        *,
        side: Literal["a", "b"] | None = None,
        pass_index: int | None = None,
        pass_count: int | None = None,
        pass_completed: int | None = None,
    ) -> None:
        eta = _estimate_eta_sec(prompt_durations, total)
        vram_used, vram_total = get_vram_stats(self.handle.device)
        verb = "Completed" if pr.error is None else "Could not run"
        self._emit_progress(
            on_progress,
            RunProgress(
                stage="running",
                message=f"{verb} prompt {completed}/{total} ({pr.prompt_id})",
                completed_prompts=completed,
                total_prompts=total,
                eta_sec=eta,
                vram_used_gb=vram_used,
                vram_total_gb=vram_total,
                side=side,
                pass_index=pass_index,
                pass_count=pass_count,
                pass_completed=pass_completed,
            ),
            pr,
        )

    def _diff_prompt_coresident(
        self,
        item: PromptItem,
        rendered: tuple[str, list[int], str, list[int]],
        sampling: SamplingConfig,
        thresholds: ThresholdConfig,
        noise_floor_kl: float,
    ) -> PromptDiffResult:
        """Generate and score one prompt while both models are loaded (dual or lora_hot_swap)."""
        h = self.handle
        ra, ids_a, rb, ids_b = rendered
        with h.use_model("a") as model_a:
            gen_a = _generate_for_prompt(model_a, h.tokenizer_a, ids_a, sampling, h.device)
        with h.use_model("b") as model_b:
            gen_b = _generate_for_prompt(model_b, h.tokenizer_b, ids_b, sampling, h.device)

        plan = _plan_lockstep(ids_a, ids_b, gen_a, gen_b)
        with h.use_model("a") as model_a:
            logits_a, oov_a = self._score_completion(model_a, "a", plan.prompt_ids, plan.completion_ids)
        with h.use_model("b") as model_b:
            logits_b, oov_b = self._score_completion(model_b, "b", plan.prompt_ids, plan.completion_ids)

        return self._build_prompt_result(
            item=item,
            rendered_a=ra,
            rendered_b=rb,
            prompt_ids_a=ids_a,
            prompt_ids_b=ids_b,
            gen_a=gen_a,
            gen_b=gen_b,
            logits_a=logits_a,
            logits_b=logits_b,
            lockstep_source=plan.source,
            lockstep_ids=plan.completion_ids,
            sampling=sampling,
            thresholds=thresholds,
            noise_floor_kl=noise_floor_kl,
            oov_input_tokens_a=oov_a,
            oov_input_tokens_b=oov_b,
        )

    def run_diff(
        self,
        prompts: list[PromptItem],
        *,
        sampling: SamplingConfig | None = None,
        thresholds: ThresholdConfig | None = None,
        preflight: PreflightReport | None = None,
        suite_source: str = "smoke_pack",
        top_n_internals: int = 5,
        run_id: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> RunBundle:
        """Execute full free-run + exact lockstep + top-N internals diff across all prompts.

        A prompt that cannot run gets an `error` in its result, and the other prompts go on. The run
        fails only when every prompt fails, or on an error that also stops later prompts (for example
        out of memory). A failed run unloads the models.
        """
        with self._unload_on_failure():
            return self._run_diff(
                prompts,
                sampling=sampling,
                thresholds=thresholds,
                preflight=preflight,
                suite_source=suite_source,
                top_n_internals=top_n_internals,
                run_id=run_id,
                on_progress=on_progress,
            )

    def _run_diff(
        self,
        prompts: list[PromptItem],
        *,
        sampling: SamplingConfig | None,
        thresholds: ThresholdConfig | None,
        preflight: PreflightReport | None,
        suite_source: str,
        top_n_internals: int,
        run_id: str | None,
        on_progress: ProgressCallback | None,
    ) -> RunBundle:
        sampling = sampling or SamplingConfig()
        thresholds = thresholds or ThresholdConfig()
        rid = run_id or uuid.uuid4().hex[:12]
        total = len(prompts)
        t_start = time.monotonic()
        started_at = utcnow_iso()

        prompt_results: list[PromptDiffResult] = []
        prompt_durations: list[float] = []

        def _notify_loading_side(side: Literal["a", "b"]) -> None:
            if on_progress is None:
                return
            label = "Model A" if side == "a" else "Model B"
            self._emit_progress(
                on_progress,
                RunProgress(
                    stage="loading",
                    message=f"Loading {label}...",
                    completed_prompts=len(prompt_results),
                    total_prompts=total,
                    side=side,
                ),
            )

        def _notify_download_progress(
            side: Literal["a", "b"], downloaded_bytes: int, download_bytes: int | None
        ) -> None:
            if on_progress is None:
                return
            label = "Model A" if side == "a" else "Model B"
            self._emit_progress(
                on_progress,
                RunProgress(
                    stage="loading",
                    message=f"Downloading {label}...",
                    completed_prompts=len(prompt_results),
                    total_prompts=total,
                    side=side,
                    downloaded_bytes=downloaded_bytes,
                    download_bytes=download_bytes,
                ),
            )

        self._emit_progress(
            on_progress,
            RunProgress(
                stage="loading",
                message="Loading models and tokenizers...",
                completed_prompts=0,
                total_prompts=total,
            ),
        )
        prev_on_load_side = self._on_load_side
        prev_on_download_progress = self._on_download_progress
        self._on_load_side = _notify_loading_side
        self._on_download_progress = _notify_download_progress if on_progress is not None else None
        if self._handle is not None:
            self._handle.set_on_load_side(_notify_loading_side)
        try:
            h = self.handle
            h.set_on_load_side(_notify_loading_side)
            if preflight is not None:
                self._check_fingerprints(preflight.model_a.fingerprint, preflight.model_b.fingerprint)

            prompt_errors: dict[int, str] = {}
            rendered_list: list[tuple[str, list[int], str, list[int]]] = []
            for idx, item in enumerate(prompts):
                rendered: tuple[str, list[int], str, list[int]] = ("", [], "", [])
                # For example, a chat template that rejects the system role
                with self._isolate_prompt_errors(idx, prompt_errors):
                    ra, ids_a = render_prompt(h.tokenizer_a, item)
                    rb, ids_b = render_prompt(h.tokenizer_b, item)
                    rendered = (
                        ra,
                        _ensure_nonempty_prompt_ids(ids_a, h.tokenizer_a),
                        rb,
                        _ensure_nonempty_prompt_ids(ids_b, h.tokenizer_b),
                    )
                rendered_list.append(rendered)

            sample_noise_ids = next((r[1] for r in rendered_list if r[1]), [])

            if h.strategy == "sequential":
                logits_b_store = _SequentialLogitsStore()
                deferred_a_logits_store = _SequentialLogitsStore()
                try:
                    # Phase 1 (Model B): load B, generate B and immediately score B's completion logits
                    gens_b, oovs_b = self._seq_phase_b_generate_and_score(
                        prompts, rendered_list, sampling, logits_b_store, on_progress, prompt_errors
                    )

                    # Phase 2 (Model A): unload B, load A -> noise floor + generate A + score A + A internals
                    noise_floor_kl, prompt_results, side_a_cache, deferred_a = (
                        self._seq_phase_a_generate_score_and_internals(
                            prompts=prompts,
                            rendered_list=rendered_list,
                            sample_noise_ids=sample_noise_ids,
                            gens_b=gens_b,
                            oovs_b=oovs_b,
                            logits_b_store=logits_b_store,
                            deferred_a_logits_store=deferred_a_logits_store,
                            sampling=sampling,
                            thresholds=thresholds,
                            top_n_internals=top_n_internals,
                            prompt_durations=prompt_durations,
                            on_progress=on_progress,
                            prompt_errors=prompt_errors,
                        )
                    )

                    # Phase 3 (Model B): finish any empty-B fallback prompts and/or top-N internals
                    if deferred_a:
                        self._seq_phase_b_deferred_and_internals(
                            deferred_a=deferred_a,
                            deferred_a_logits_store=deferred_a_logits_store,
                            prompt_results=prompt_results,
                            sampling=sampling,
                            thresholds=thresholds,
                            noise_floor_kl=noise_floor_kl,
                            total=total,
                            prompt_durations=prompt_durations,
                            on_progress=on_progress,
                            prompt_errors=prompt_errors,
                        )
                        prompt_results.sort(key=lambda r: r.triage_score, reverse=True)
                        candidates = _select_top_n_candidates(prompt_results, top_n_internals)
                        if candidates:
                            self._emit_progress(
                                on_progress,
                                RunProgress(
                                    stage="internals",
                                    message=f"Precomputing X-ray internals for top {len(candidates)} diverged token(s)...",
                                    completed_prompts=total,
                                    total_prompts=total,
                                ),
                            )
                            for pr, tok_pos, side in candidates:
                                ref_key = f"{pr.prompt_id}.{side}.t{tok_pos}"
                                try:
                                    internals = self._compute_internals(pr, tok_pos, side)
                                    pr.internals[internals.token_ref] = internals
                                except Exception as exc:
                                    pr.internals_errors[ref_key] = f"Internals capture failed: {_describe_error(exc)}"
                    elif side_a_cache:
                        self._seq_phase_b_internals(side_a_cache, total=total, on_progress=on_progress)
                finally:
                    logits_b_store.close()
                    deferred_a_logits_store.close()
                # Each pass read the weights from disk again, so make sure that all passes used the same ones
                self._check_fingerprints(self._loaded_fingerprints["a"], self._loaded_fingerprints["b"])

            else:
                # dual or lora_hot_swap: process each prompt end-to-end
                with h.use_model("a") as model_a:
                    noise_floor_kl = _estimate_noise_floor(model_a, sample_noise_ids, h.device)

                for idx, item in enumerate(prompts):
                    t_prompt0 = time.monotonic()
                    pr: PromptDiffResult | None = None
                    if idx not in prompt_errors:
                        with self._isolate_prompt_errors(idx, prompt_errors):
                            pr = self._diff_prompt_coresident(
                                item, rendered_list[idx], sampling, thresholds, noise_floor_kl
                            )
                    if pr is None:
                        pr = _failed_prompt_result(item, prompt_errors[idx])
                    prompt_results.append(pr)
                    prompt_durations.append(time.monotonic() - t_prompt0)
                    self._emit_prompt_done(on_progress, pr, len(prompt_results), total, prompt_durations)

                prompt_results.sort(key=lambda r: r.triage_score, reverse=True)
                candidates = _select_top_n_candidates(prompt_results, top_n_internals)
                if candidates:
                    self._emit_progress(
                        on_progress,
                        RunProgress(
                            stage="internals",
                            message=f"Precomputing X-ray internals for top {len(candidates)} diverged token(s)...",
                            completed_prompts=total,
                            total_prompts=total,
                        ),
                    )
                    for pr, tok_pos, side in candidates:
                        ref_key = f"{pr.prompt_id}.{side}.t{tok_pos}"
                        try:
                            internals = self._compute_internals(pr, tok_pos, side)
                            pr.internals[internals.token_ref] = internals
                        except Exception as exc:
                            pr.internals_errors[ref_key] = f"Internals capture failed: {_describe_error(exc)}"
        finally:
            self._on_load_side = prev_on_load_side
            self._on_download_progress = prev_on_download_progress
            if self._handle is not None:
                self._handle.set_on_load_side(prev_on_load_side)

        if prompts and len(prompt_errors) == total:
            raise RuntimeError(f"All {total} prompt(s) failed. First error: {prompt_errors[0]}")

        effective_noise_floor = max(float(noise_floor_kl), _NOISE_FLOOR_MIN)
        coverage, verdict = summarize_coverage_and_verdict(prompt_results, suite_source=suite_source)
        fp_a = (preflight.model_a.fingerprint if preflight else None) or fingerprint_model_ref(self.ref_a)
        fp_b = (preflight.model_b.fingerprint if preflight else None) or fingerprint_model_ref(self.ref_b)
        run_fp = compute_run_fingerprint(
            fp_a=fp_a,
            fp_b=fp_b,
            prompts_payload=[p.model_dump() for p in prompts],
            sampling=sampling.model_dump(),
            dtype=self.dtype,
            extra={"strategy": h.strategy},
        )

        vram_used, vram_total = get_vram_stats(h.device)
        done_progress = RunProgress(
            stage="completed",
            message=verdict,
            completed_prompts=total,
            total_prompts=total,
            eta_sec=0.0,
            vram_used_gb=vram_used,
            vram_total_gb=vram_total,
        )
        self._emit_progress(on_progress, done_progress)

        now = utcnow_iso()
        return RunBundle(
            run_id=rid,
            mode="gpu_diff",
            fingerprint=run_fp,
            created_at=now,
            started_at=started_at,
            updated_at=now,
            duration_sec=round(max(0.0, time.monotonic() - t_start), 2),
            status="completed",
            progress=done_progress,
            model_a=self.ref_a,
            model_b=self.ref_b,
            sampling=sampling,
            thresholds=thresholds,
            preflight=preflight,
            verdict=verdict,
            coverage=coverage,
            noise_floor_kl=round(effective_noise_floor, 6),
            prompts=prompt_results,
            metadata={
                "strategy": h.strategy,
                "device": str(h.device),
                "dtype": str(h.dtype),
                "gpu_index": self.gpu_index,
                "sequential": h.strategy == "sequential",
                "trust_remote_code": self.trust_remote_code,
            },
        )

    def _rebranch_side(
        self,
        side: Literal["a", "b"],
        prefix: list[int],
        forced_token_id: int,
        greedy_cfg: SamplingConfig,
    ) -> tuple[_GenOutput, int]:
        h = self.handle
        tok = h.get_tokenizer(side)
        with h.use_model(side) as model:
            vocab_size = _token_id_limit(model)
            if forced_token_id < 0 or forced_token_id >= vocab_size:
                raise ValueError(
                    f"forced_token_id={forced_token_id} out of range for side '{side}' vocab_size={vocab_size}"
                )
            safe_prefix, oov = clamp_token_ids(model, tok, prefix)
            return _generate_one(model, tok, safe_prefix, greedy_cfg, h.device), oov

    def rebranch(
        self,
        prompt_result: PromptDiffResult,
        token_pos: int,
        forced_token_id: int,
        max_new_tokens: int = 64,
        side: Literal["a", "b"] = "b",
    ) -> RebranchResult:
        """Force `forced_token_id` at `token_pos` on `side` and run greedy continuation on both A and B.

        Raises `ValueError("CHECKPOINT_CHANGED: ...")` if a local checkpoint is not the one that
        produced `prompt_result`. Any other failure of the generation unloads the models.
        """
        with self._unload_on_failure(keep_loaded=(IndexError, ValueError)):
            return self._rebranch(prompt_result, token_pos, forced_token_id, max_new_tokens, side)

    def _rebranch(
        self,
        prompt_result: PromptDiffResult,
        token_pos: int,
        forced_token_id: int,
        max_new_tokens: int,
        side: Literal["a", "b"],
    ) -> RebranchResult:
        if side not in ("a", "b"):
            raise ValueError(f"side must be 'a' or 'b', got {side!r}")

        comp_ids = (
            prompt_result.completion_token_ids_a
            if side == "a"
            else prompt_result.completion_token_ids_b
        )
        if token_pos < 0 or token_pos > len(comp_ids):
            raise ValueError(
                f"token_pos={token_pos} out of range for side '{side}' completion length {len(comp_ids)}"
            )

        forced_id = int(forced_token_id)
        if forced_id < 0:
            raise ValueError(f"forced_token_id={forced_id} must be non-negative")

        self._check_fingerprints(prompt_result.checkpoint_fingerprint_a, prompt_result.checkpoint_fingerprint_b)
        h = self.handle
        # Fast pre-validation against min(vocab_a, vocab_b) when models are co-resident
        if h.strategy != "sequential":
            with h.use_model("a") as ma:
                vocab_a = _token_id_limit(ma)
            with h.use_model("b") as mb:
                vocab_b = _token_id_limit(mb)
            min_vocab = min(vocab_a, vocab_b)
            if forced_id >= min_vocab:
                raise ValueError(
                    f"forced_token_id={forced_id} out of range for min(vocab_a={vocab_a}, vocab_b={vocab_b})={min_vocab}"
                )

        prefix = self._prompt_ids_for_side(prompt_result, side) + comp_ids[:token_pos] + [forced_id]
        greedy_cfg = SamplingConfig(mode="greedy", k=1, max_new_tokens=int(max_new_tokens))

        if h.strategy == "sequential" and h._sequential_side == "b":
            out_b, oov_b = self._rebranch_side("b", prefix, forced_id, greedy_cfg)
            out_a, oov_a = self._rebranch_side("a", prefix, forced_id, greedy_cfg)
        else:
            out_a, oov_a = self._rebranch_side("a", prefix, forced_id, greedy_cfg)
            out_b, oov_b = self._rebranch_side("b", prefix, forced_id, greedy_cfg)

        forced_text = _decode_single_token(h.get_tokenizer(side), forced_id)
        return RebranchResult(
            token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}",
            forced_token_id=forced_id,
            forced_token_text=forced_text,
            continuation_a=out_a.text,
            continuation_b=out_b.text,
            stop_reason_a=out_a.stop_reason,
            stop_reason_b=out_b.stop_reason,
            tokens_generated_a=len(out_a.token_ids),
            tokens_generated_b=len(out_b.token_ids),
            oov_input_tokens_a=oov_a,
            oov_input_tokens_b=oov_b,
        )

    def unload(self) -> None:
        """Free loaded models and clear GPU/MPS cache."""
        if self._handle is not None:
            self._handle.unload()
            self._handle = None
