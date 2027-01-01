"""Core PyTorch / HuggingFace / PEFT diff and interpretability engine."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from difflens.checks import (
    build_prompt_index_row,
    compute_check_delta,
    compute_triage_score,
    evaluate_checks,
    segment_completion,
    summarize_coverage_and_verdict,
)
from difflens.engine.generation import (
    _decode_single_token,
    _ensure_nonempty_prompt_ids,
    _generate_for_prompt,
    _generate_one,
    _GenOutput,
    _PromptSideGen,
    _token_id_limit,
)
from difflens.engine.hooks import (
    ModelAccessor,
    PositionTrace,
    capture_position_trace,
    clamp_token_ids,
)
from difflens.engine.internals import (
    _assemble_token_internals,
    _choose_comparison_tokens,
    _extract_side_internals,
    _FullVocabSideInternals,
    _project_trace_data,
    _project_trace_full_vocab_dla,
    _SideInternalsData,
)
from difflens.engine.loader import (
    ModelHandle,
    get_vram_stats,
    load_model_pair,
    release_exception_frames,
    render_prompt,
)
from difflens.engine.lockstep import (
    _NOISE_FLOOR_MIN,
    _compute_lockstep_token_diffs_with_health,
    _estimate_noise_floor,
    _forward_completion_logits,
    _LockstepPlan,
    _map_tokens_to_segments,
    _plan_lockstep,
)
from difflens.engine.logits_store import _SequentialLogitsStore
from difflens.errors import is_out_of_memory
from difflens.forensics import compute_run_summary
from difflens.schemas import (
    EstimationMeta,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RebranchResult,
    RolloutSample,
    RunBundle,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
    TokenDiff,
    TokenInternals,
    utcnow_iso,
)
from difflens.specs import checkpoint_changed_error, compute_run_fingerprint, fingerprint_model_ref

ProgressCallback = Callable[[RunProgress, PromptDiffResult | None], None]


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
    if is_out_of_memory(exc):
        return True
    text = str(exc).lower()
    return "device-side assert" in text or "cuda error" in text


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
        secondary_lockstep_a: list[TokenDiff] | None = None,
        raw_noise_floor_kl: float | None = None,
    ) -> PromptDiffResult:
        import math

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
        rollouts_a: list[RolloutSample] = []
        rollouts_b: list[RolloutSample] = []

        if k_samples > 1:
            for s_idx, o in enumerate(gen_a.all_outputs):
                s_checks, s_ok = evaluate_checks(item.checks, o.text, o.stop_reason)
                rollouts_a.append(
                    RolloutSample(
                        sample_idx=s_idx,
                        text=o.text,
                        stop_reason=o.stop_reason,
                        token_count=len(o.token_ids),
                        passed=s_ok,
                        checks=s_checks,
                    )
                )
            for s_idx, o in enumerate(gen_b.all_outputs):
                s_checks, s_ok = evaluate_checks(item.checks, o.text, o.stop_reason)
                rollouts_b.append(
                    RolloutSample(
                        sample_idx=s_idx,
                        text=o.text,
                        stop_reason=o.stop_reason,
                        token_count=len(o.token_ids),
                        passed=s_ok,
                        checks=s_checks,
                    )
                )
            if item.checks:
                pass_count_a = sum(1 for r in rollouts_a if r.passed is True)
                pass_count_b = sum(1 for r in rollouts_b if r.passed is True)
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
                    f"Small sample size (k={k_samples}): stochastic sampling variance may account for surface differences."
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

        # Store side A separately when primary lockstep is side B (never duplicate lockstep_tokens into lockstep_b!)
        lockstep_b: list[TokenDiff] = []
        lockstep_a = list(secondary_lockstep_a) if (lockstep_source == "b" and secondary_lockstep_a is not None) else []
        if lockstep_a and segments_a:
            _map_tokens_to_segments(prim_a.token_ids, lockstep_a, segments_a, h.tokenizer_a)

        # Exclude non-finite sentinel tokens from v2 finite averages (never contaminate means with 100.0!)
        finite_toks = [t for t in lockstep_tokens if not t.is_non_finite]
        stat_toks = finite_toks if finite_toks else lockstep_tokens

        confident_flips = sum(1 for t in lockstep_tokens if t.is_confident_flip)
        top1_flips = sum(1 for t in lockstep_tokens if (t.is_top1_flip if t.is_top1_flip is not None else t.is_rank1_flip))

        mean_kl_ab = (
            sum(float(t.kl_ab if t.kl_ab is not None else t.kl) for t in finite_toks) / len(finite_toks) if finite_toks else 0.0
        )
        mean_kl_ba = sum(float(t.kl_ba) for t in finite_toks) / len(finite_toks) if finite_toks else 0.0
        mean_js = sum(float(t.js) for t in finite_toks) / len(finite_toks) if finite_toks else 0.0
        mean_tv = sum(float(t.tv) for t in finite_toks) / len(finite_toks) if finite_toks else 0.0
        mean_delta_h = sum(float(t.entropy_b - t.entropy_a) for t in finite_toks) / len(finite_toks) if finite_toks else 0.0
        # Keep legacy mean_kl non-zero if all tokens are non-finite (matches test_nan_logit_injection)
        mean_kl = mean_kl_ab if finite_toks else (sum(t.kl for t in stat_toks) / len(stat_toks) if stat_toks else 0.0)
        max_kl = max((t.kl for t in lockstep_tokens), default=0.0)

        answer_kls = [float(t.kl_ab if t.kl_ab is not None else t.kl) for t in finite_toks if t.segment == "answer"]
        think_kls = [float(t.kl_ab if t.kl_ab is not None else t.kl) for t in finite_toks if t.segment == "think"]
        answer_mean_kl = (sum(answer_kls) / len(answer_kls)) if answer_kls else mean_kl
        think_mean_kl = round(sum(think_kls) / len(think_kls), 6) if think_kls else None

        # Pre-divergence (strictly on-policy) vs post-divergence partitioning at first token split t*
        first_div_pos: int | None = None
        min_len = min(len(prim_a.token_ids), len(prim_b.token_ids))
        for p_idx in range(min_len):
            if prim_a.token_ids[p_idx] != prim_b.token_ids[p_idx]:
                first_div_pos = p_idx
                break
        if first_div_pos is None and len(prim_a.token_ids) != len(prim_b.token_ids):
            first_div_pos = min_len

        pre_div_mean_js: float | None = None
        post_div_mean_js: float | None = None
        if finite_toks:
            if first_div_pos is None:
                pre_div_mean_js = round(mean_js, 6)
            else:
                pre_js = [float(t.js) for t in finite_toks if t.pos <= first_div_pos]
                post_js = [float(t.js) for t in finite_toks if t.pos > first_div_pos]
                if pre_js:
                    pre_div_mean_js = round(sum(pre_js) / len(pre_js), 6)
                if post_js:
                    post_div_mean_js = round(sum(post_js) / len(post_js), 6)

        # Cross-NLL, Implicit Token Reward R(t) = sum_t (logp_b - logp_a), and chi^2 tail on finite tokens
        dlogps_b = [float(t.delta_logp) for t in (lockstep_b or finite_toks) if not t.is_non_finite and t.delta_logp is not None]
        delta_nll_a_on_b = round(-sum(dlogps_b) / len(dlogps_b), 6) if dlogps_b else None
        implicit_reward_total = round(sum(dlogps_b), 4) if dlogps_b else None

        dlogps_a = [float(t.delta_logp) for t in lockstep_a if not t.is_non_finite and t.delta_logp is not None]
        delta_nll_b_on_a = round(-sum(dlogps_a) / len(dlogps_a), 6) if dlogps_a else None

        chi2_terms: list[float] = []
        for t in finite_toks:
            if t.delta_logp is not None and math.isfinite(t.delta_logp):
                r_clamped = math.exp(min(6.0, max(-6.0, float(t.delta_logp))))
                chi2_terms.append((r_clamped - 1.0) ** 2)
        chi2_mean = round(sum(chi2_terms) / len(chi2_terms), 4) if chi2_terms else None

        early_toks = [t for t in finite_toks if t.pos < 16]
        early_flips = sum(1 for t in early_toks if (t.is_top1_flip if t.is_top1_flip is not None else t.is_rank1_flip))
        early_prefix_flip_rate = round(early_flips / len(early_toks), 4) if early_toks else 0.0

        think_tokens_a = sum(
            (s.token_end - s.token_start)
            for s in segments_a
            if s.kind == "think" and s.token_start is not None and s.token_end is not None
        )
        think_tokens_b = sum(
            (s.token_end - s.token_start)
            for s in segments_b
            if s.kind == "think" and s.token_start is not None and s.token_end is not None
        )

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
            think_tokens_a=think_tokens_a,
            think_tokens_b=think_tokens_b,
            segments_a=segments_a,
            segments_b=segments_b,
            k_samples=k_samples,
            pass_count_a=pass_count_a,
            pass_count_b=pass_count_b,
            sample_caution=sample_caution,
            rollouts_a=rollouts_a,
            rollouts_b=rollouts_b,
            checks_a=checks_a,
            checks_b=checks_b,
            passed_a=passed_a,
            passed_b=passed_b,
            check_delta=check_delta,  # type: ignore[arg-type]
            lockstep_source=lockstep_source,
            lockstep_tokens=lockstep_tokens,
            lockstep_a=lockstep_a,
            lockstep_b=lockstep_b,
            confident_flips=confident_flips,
            rank1_flips=top1_flips,
            top1_flips=top1_flips,
            mean_kl=round(mean_kl, 6),
            mean_kl_ab=round(mean_kl_ab, 6),
            mean_kl_ba=round(mean_kl_ba, 6),
            mean_js=round(mean_js, 6),
            mean_tv=round(mean_tv, 6),
            mean_delta_h=round(mean_delta_h, 6),
            max_kl=round(max_kl, 6),
            answer_mean_kl=round(answer_mean_kl, 6),
            think_mean_kl=think_mean_kl,
            first_div_pos=first_div_pos,
            pre_div_mean_js=pre_div_mean_js,
            post_div_mean_js=post_div_mean_js,
            delta_nll_a_on_b=delta_nll_a_on_b,
            delta_nll_b_on_a=delta_nll_b_on_a,
            implicit_reward_total=implicit_reward_total,
            chi2_mean=chi2_mean,
            early_prefix_flip_rate=early_prefix_flip_rate,
            calibrated_divergence=round(calibrated_div, 4),
            noise_floor_kl=round(effective_floor, 6),
            raw_noise_floor_kl=round(raw_noise_floor_kl, 8) if raw_noise_floor_kl is not None else None,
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
            raise IndexError(f"token_pos={token_pos} out of range for completion length {len(completion_ids)}")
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
            trace = capture_position_trace(model, inp, target_pos=len(safe_prefix) - 1, accessor=ModelAccessor(model))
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
            self._check_fingerprints(prompt_result.checkpoint_fingerprint_a, prompt_result.checkpoint_fingerprint_b)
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
                            logits_b, oovs_b[idx] = self._score_completion(model_b, "b", ids_b, gen_b.primary.token_ids)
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
                            logits_a, oov_a = self._score_completion(model_a, "a", plan.prompt_ids, plan.completion_ids)
                            deferred_a_logits_store.append(logits_a)
                            deferred_a.append(_DeferredSideAPrompt(idx, item, rendered_list[idx], gen_a, gen_b, plan, oov_a))
                            del logits_a, logits_b, nf_mask_b
                            continue
                        plan.oov_b = oovs_b[idx]
                        logits_a, oov_a = self._score_completion(model_a, "a", plan.prompt_ids, plan.completion_ids)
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
                    logits_b, oov_b = self._score_completion(model_b, "b", entry.plan.prompt_ids, entry.plan.completion_ids)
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
                    data_b = _extract_side_internals(model_b, safe_prefix, cap.token_a_id, cap.token_b_id, accessor=acc_b)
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
        *,
        bidirectional: bool = True,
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

        secondary_lockstep_a: list[TokenDiff] | None = None
        if bidirectional and plan.source == "b" and gen_a.primary.token_ids:
            if gen_a.primary.token_ids == gen_b.primary.token_ids and ids_a == ids_b:
                # Identical completion & prompt: reuse primary lockstep_b without extra forward pass
                secondary_lockstep_a = None
            else:
                with h.use_model("a") as model_a:
                    la_on_a, _ = self._score_completion(model_a, "a", ids_a, gen_a.primary.token_ids)
                with h.use_model("b") as model_b:
                    lb_on_a, _ = self._score_completion(model_b, "b", ids_a, gen_a.primary.token_ids)
                secondary_lockstep_a, _, _ = _compute_lockstep_token_diffs_with_health(
                    lockstep_ids=gen_a.primary.token_ids,
                    logits_a=la_on_a,
                    logits_b=lb_on_a,
                    tokenizer_a=h.tokenizer_a,
                    tokenizer_b=h.tokenizer_b,
                    lockstep_source="a",
                    thresholds=thresholds,
                )

        res = self._build_prompt_result(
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
            secondary_lockstep_a=secondary_lockstep_a,
        )
        if bidirectional and plan.source == "b" and not res.lockstep_a and gen_a.primary.token_ids == gen_b.primary.token_ids:
            res.lockstep_a = list(res.lockstep_tokens)
            res.delta_nll_b_on_a = res.delta_nll_a_on_b
        return res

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
        bidirectional: bool = True,
        parity_mode: bool = False,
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
                bidirectional=bidirectional,
                parity_mode=parity_mode,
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
        bidirectional: bool = True,
        parity_mode: bool = False,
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

        def _notify_download_progress(side: Literal["a", "b"], downloaded_bytes: int, download_bytes: int | None) -> None:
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
                    noise_floor_kl, prompt_results, side_a_cache, deferred_a = self._seq_phase_a_generate_score_and_internals(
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
                                item,
                                rendered_list[idx],
                                sampling,
                                thresholds,
                                noise_floor_kl,
                                bidirectional=bidirectional,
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
        vocab_a = getattr(h.tokenizer_a, "vocab_size", None)
        vocab_b = getattr(h.tokenizer_b, "vocab_size", None)
        bundle = RunBundle(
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
            estimation=EstimationMeta(
                mode="exact",
                vocab_size_a=int(vocab_a) if isinstance(vocab_a, int) else None,
                vocab_size_b=int(vocab_b) if isinstance(vocab_b, int) else None,
                vocab_mismatch=bool(vocab_a and vocab_b and int(vocab_a) != int(vocab_b)),
            ),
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
                "bidirectional": bidirectional and h.strategy != "sequential",
                "parity_mode": parity_mode,
            },
        )
        bundle.summary = compute_run_summary(bundle, is_parity_mode=parity_mode)
        bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
        return bundle

    def _prefill_score_single_side(
        self,
        side: Literal["a", "b"],
        prompt_ids: list[int],
        completion_ids: list[int],
    ) -> tuple[torch.Tensor, int]:
        """Score one side in an isolated scope so sequential mode never keeps both models alive."""
        with self.handle.use_model(side) as model:
            return self._score_completion(model, side, prompt_ids, completion_ids)

    def _prefill_seq_phase_b(
        self,
        prepared: list[tuple[PromptItem, str, list[int], str, list[int], _PromptSideGen, _PromptSideGen, _LockstepPlan]],
        store_b: _SequentialLogitsStore,
    ) -> list[int]:
        oovs_b: list[int] = []
        with self.handle.use_model("b") as model_b:
            for _, _, _, _, _, _, _, plan in prepared:
                if plan.completion_ids:
                    lb, oov = self._score_completion(model_b, "b", plan.prompt_ids, plan.completion_ids)
                else:
                    lb, oov = torch.empty((0, 0), dtype=torch.float32), 0
                store_b.append(lb)
                oovs_b.append(oov)
        return oovs_b

    def run_prefill_diff(
        self,
        corpus: list[tuple[PromptItem, str, str | None]],
        *,
        thresholds: ThresholdConfig | None = None,
        preflight: PreflightReport | None = None,
        suite_source: str = "external_corpus",
        run_id: str | None = None,
        parity_mode: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RunBundle:
        """Zero-decode prefill-only lockstep diff on imported rollouts or human gold completions.

        Each tuple is `(PromptItem, completion_b_or_ref, optional_completion_a)`. Both models score
        each reference completion in a single teacher-forced prefill pass (no autoregressive decode).
        Honors sequential mode cleanly without keeping both models co-resident.
        """
        with self._unload_on_failure():
            thresholds = thresholds or ThresholdConfig()
            rid = run_id or uuid.uuid4().hex[:12]
            t_start = time.monotonic()
            started_at = utcnow_iso()
            h = self.handle
            total = len(corpus)
            prompt_results: list[PromptDiffResult] = []
            prompt_durations: list[float] = []

            prepared: list[tuple[PromptItem, str, list[int], str, list[int], _PromptSideGen, _PromptSideGen, _LockstepPlan]] = []
            for item, text_b, text_a_opt in corpus:
                text_a = text_a_opt if text_a_opt is not None else text_b
                ra, ids_a = render_prompt(h.tokenizer_a, item)
                rb, ids_b = render_prompt(h.tokenizer_b, item)
                ids_a = _ensure_nonempty_prompt_ids(ids_a, h.tokenizer_a)
                ids_b = _ensure_nonempty_prompt_ids(ids_b, h.tokenizer_b)
                comp_ids_b = [int(t) for t in h.tokenizer_b.encode(text_b, add_special_tokens=False)]
                comp_ids_a = [int(t) for t in h.tokenizer_a.encode(text_a, add_special_tokens=False)]
                gen_a = _PromptSideGen(
                    primary=_GenOutput(text=text_a, token_ids=comp_ids_a, stop_reason="eos"),
                    all_outputs=[_GenOutput(text=text_a, token_ids=comp_ids_a, stop_reason="eos")],
                )
                gen_b = _PromptSideGen(
                    primary=_GenOutput(text=text_b, token_ids=comp_ids_b, stop_reason="eos"),
                    all_outputs=[_GenOutput(text=text_b, token_ids=comp_ids_b, stop_reason="eos")],
                )
                plan = _plan_lockstep(ids_a, ids_b, gen_a, gen_b)
                prepared.append((item, ra, ids_a, rb, ids_b, gen_a, gen_b, plan))

            first_ids = prepared[0][2] if prepared else []
            if h.strategy == "sequential":
                # Strict 2-pass sequential execution: B pass first (logits to disk), then A pass (zero co-residency!)
                store_b = _SequentialLogitsStore()
                try:
                    oovs_b = self._prefill_seq_phase_b(prepared, store_b)
                    with h.use_model("a") as model_a:
                        noise_floor_kl = _estimate_noise_floor(model_a, first_ids, h.device)
                        for idx, (item, ra, ids_a, rb, ids_b, gen_a, gen_b, plan) in enumerate(prepared):
                            t0 = time.monotonic()
                            logits_b, nf_mask_b = store_b.pop(idx)
                            logits_a, oov_a = self._score_completion(model_a, "a", plan.prompt_ids, plan.completion_ids)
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
                                sampling=SamplingConfig(mode="greedy", k=1, max_new_tokens=max(1, len(gen_b.primary.token_ids))),
                                thresholds=thresholds,
                                noise_floor_kl=noise_floor_kl,
                                non_finite_mask_b=nf_mask_b,
                                oov_input_tokens_a=oov_a,
                                oov_input_tokens_b=oovs_b[idx],
                            )
                            del logits_a, logits_b, nf_mask_b
                            prompt_results.append(pr)
                            prompt_durations.append(time.monotonic() - t0)
                            self._emit_prompt_done(on_progress, pr, idx + 1, total, prompt_durations)
                finally:
                    store_b.close()
            else:
                with h.use_model("a") as model_a:
                    noise_floor_kl = _estimate_noise_floor(model_a, first_ids, h.device)
                for idx, (item, ra, ids_a, rb, ids_b, gen_a, gen_b, plan) in enumerate(prepared):
                    t0 = time.monotonic()
                    logits_a, oov_a = self._prefill_score_single_side("a", plan.prompt_ids, plan.completion_ids)
                    logits_b, oov_b = self._prefill_score_single_side("b", plan.prompt_ids, plan.completion_ids)
                    secondary_a: list[TokenDiff] | None = None
                    comp_ids_a = gen_a.primary.token_ids
                    comp_ids_b = gen_b.primary.token_ids
                    if plan.source == "b" and comp_ids_a and (comp_ids_a != comp_ids_b or ids_a != ids_b):
                        la_on_a, _ = self._prefill_score_single_side("a", ids_a, comp_ids_a)
                        lb_on_a, _ = self._prefill_score_single_side("b", ids_a, comp_ids_a)
                        secondary_a, _, _ = _compute_lockstep_token_diffs_with_health(
                            lockstep_ids=comp_ids_a,
                            logits_a=la_on_a,
                            logits_b=lb_on_a,
                            tokenizer_a=h.tokenizer_a,
                            tokenizer_b=h.tokenizer_b,
                            lockstep_source="a",
                            thresholds=thresholds,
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
                        sampling=SamplingConfig(mode="greedy", k=1, max_new_tokens=max(1, len(comp_ids_b))),
                        thresholds=thresholds,
                        noise_floor_kl=noise_floor_kl,
                        oov_input_tokens_a=oov_a,
                        oov_input_tokens_b=oov_b,
                        secondary_lockstep_a=secondary_a,
                    )
                    if plan.source == "b" and not pr.lockstep_a and comp_ids_a == comp_ids_b:
                        pr.lockstep_a = list(pr.lockstep_tokens)
                        pr.delta_nll_b_on_a = pr.delta_nll_a_on_b
                    prompt_results.append(pr)
                    prompt_durations.append(time.monotonic() - t0)
                    self._emit_prompt_done(on_progress, pr, idx + 1, total, prompt_durations)

            prompt_results.sort(key=lambda r: r.triage_score, reverse=True)
            coverage, verdict = summarize_coverage_and_verdict(prompt_results, suite_source=suite_source)
            fp_a = (preflight.model_a.fingerprint if preflight else None) or fingerprint_model_ref(self.ref_a)
            fp_b = (preflight.model_b.fingerprint if preflight else None) or fingerprint_model_ref(self.ref_b)
            run_fp = compute_run_fingerprint(
                fp_a=fp_a,
                fp_b=fp_b,
                prompts_payload=[item.model_dump() for item, _, _ in corpus],
                sampling=SamplingConfig().model_dump(),
                dtype=self.dtype,
                extra={"mode": "prefill_diff", "suite_source": suite_source},
            )
            now = utcnow_iso()
            bundle = RunBundle(
                run_id=rid,
                mode="prefill_diff",
                fingerprint=run_fp,
                created_at=now,
                started_at=started_at,
                updated_at=now,
                duration_sec=round(max(0.0, time.monotonic() - t_start), 2),
                status="completed",
                progress=RunProgress(
                    stage="completed",
                    message=verdict,
                    completed_prompts=total,
                    total_prompts=total,
                ),
                model_a=self.ref_a,
                model_b=self.ref_b,
                thresholds=thresholds,
                preflight=preflight,
                estimation=EstimationMeta(mode="exact"),
                verdict=verdict,
                coverage=coverage,
                noise_floor_kl=round(max(float(noise_floor_kl), _NOISE_FLOOR_MIN), 6),
                prompts=prompt_results,
                metadata={
                    "strategy": h.strategy,
                    "device": str(h.device),
                    "dtype": str(h.dtype),
                    "prefill_only": True,
                    "parity_mode": parity_mode,
                },
            )
            bundle.summary = compute_run_summary(bundle, is_parity_mode=parity_mode)
            bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
            return bundle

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
                raise ValueError(f"forced_token_id={forced_token_id} out of range for side '{side}' vocab_size={vocab_size}")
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

        comp_ids = prompt_result.completion_token_ids_a if side == "a" else prompt_result.completion_token_ids_b
        if token_pos < 0 or token_pos > len(comp_ids):
            raise ValueError(f"token_pos={token_pos} out of range for side '{side}' completion length {len(comp_ids)}")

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
