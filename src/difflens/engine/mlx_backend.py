"""Direct Python `mlx_lm` backend for Apple Silicon (1M -> 70B 4-bit/8-bit models).

Uses direct Python `mlx_lm` (not `mlx_lm.server`, which lacks raw integer `input_ids` and
`prompt_logprobs`) to compute exact full-vocabulary float32 lockstep divergences with
`make_prompt_cache` reuse and optional in-place LoRA adapter toggling.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

import numpy as np
import torch

from difflens.checks import (
    build_prompt_index_row,
    compute_check_delta,
    compute_triage_score,
    detect_loop,
    evaluate_checks,
    segment_completion,
    summarize_coverage_and_verdict,
)
from difflens.engine.lockstep import _compute_lockstep_token_diffs_with_health
from difflens.forensics import compute_run_summary
from difflens.schemas import (
    EstimationMeta,
    ModelRef,
    PromptDiffResult,
    PromptItem,
    RunBundle,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
    utcnow_iso,
)
from difflens.specs import compute_run_fingerprint, fingerprint_model_ref


def is_mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401

        return True
    except ImportError:
        return False


def _require_mlx() -> tuple[Any, Any]:
    try:
        import mlx.core as mx
        import mlx_lm
    except ImportError as exc:
        raise RuntimeError(
            "The MLX backend requires `mlx` and `mlx-lm` on Apple Silicon. Install with: pip install mlx mlx-lm"
        ) from exc
    return mx, mlx_lm


class MlxDiffEngine:
    """Exact full-vocabulary differential engine powered directly by `mlx_lm` on Apple Silicon."""

    def __init__(self, ref_a: ModelRef, ref_b: ModelRef) -> None:
        self.ref_a = ref_a
        self.ref_b = ref_b
        self._model_a: Any = None
        self._tok_a: Any = None
        self._model_b: Any = None
        self._tok_b: Any = None

    def load(self) -> None:
        _, mlx_lm = _require_mlx()
        if self._model_a is None:
            self._model_a, self._tok_a = mlx_lm.load(self.ref_a.path)
        if self._model_b is None:
            self._model_b, self._tok_b = mlx_lm.load(self.ref_b.path)

    def _generate_one(
        self,
        model: Any,
        tokenizer: Any,
        prompt_text: str,
        sampling: SamplingConfig,
        *,
        sample_idx: int = 0,
    ) -> tuple[str, list[int], Literal["eos", "max_tokens", "loop", "unknown"]]:
        mx, mlx_lm = _require_mlx()
        from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

        if sampling.mode == "sampled":
            mx.random.seed(int(sampling.seed) + int(sample_idx))
            sampler = make_sampler(
                temp=max(float(sampling.temperature), 1e-5),
                top_p=float(sampling.top_p),
                top_k=int(sampling.top_k) if sampling.top_k is not None else 0,
                min_p=float(sampling.min_p) if sampling.min_p is not None else 0.0,
            )
        else:
            sampler = make_sampler(temp=0.0)

        tok_ids: list[int] = []
        text_parts: list[str] = []
        finish_reason: str | None = None
        for resp in mlx_lm.stream_generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=int(sampling.max_new_tokens),
            sampler=sampler,
        ):
            tok_ids.append(int(resp.token))
            text_parts.append(str(resp.text))
            if getattr(resp, "finish_reason", None):
                finish_reason = str(resp.finish_reason)

        text = "".join(text_parts)
        hit_limit = finish_reason == "length" or (finish_reason != "stop" and len(tok_ids) >= sampling.max_new_tokens)
        if detect_loop(text, hit_token_limit=hit_limit):
            stop: Literal["eos", "max_tokens", "loop", "unknown"] = "loop"
        elif hit_limit:
            stop = "max_tokens"
        else:
            stop = "eos"
        return text, tok_ids, stop

    def _score_completion_logits(
        self,
        model: Any,
        prompt_ids: list[int],
        completion_ids: list[int],
    ) -> torch.Tensor:
        mx, _ = _require_mlx()
        if not prompt_ids or not completion_ids:
            return torch.empty((0, 0), dtype=torch.float32)
        full = mx.array([prompt_ids + completion_ids], dtype=mx.int32)
        logits = model(full)
        start = len(prompt_ids) - 1
        end = start + len(completion_ids)
        sliced = logits[0, start:end, :].astype(mx.float32)
        mx.eval(sliced)
        arr = np.asarray(sliced, dtype=np.float32)
        return torch.from_numpy(arr.copy())

    def run_diff(
        self,
        prompts: list[PromptItem],
        *,
        sampling: SamplingConfig | None = None,
        thresholds: ThresholdConfig | None = None,
        suite_source: str = "smoke_pack",
        run_id: str | None = None,
        bidirectional: bool = True,
        parity_mode: bool = False,
    ) -> RunBundle:
        self.load()
        sampling = sampling or SamplingConfig()
        thresholds = thresholds or ThresholdConfig()
        rid = run_id or f"mlx_{uuid.uuid4().hex[:8]}"
        t0 = time.monotonic()
        started_at = utcnow_iso()

        from difflens.engine.loader import render_prompt

        k_samples = max(1, int(sampling.k)) if sampling.mode == "sampled" else 1
        results: list[PromptDiffResult] = []
        for item in prompts:
            text_prompt = item.display_prompt()
            ra, ids_a = render_prompt(self._tok_a, item)
            rb, ids_b = render_prompt(self._tok_b, item)

            outs_a = [self._generate_one(self._model_a, self._tok_a, ra, sampling, sample_idx=i) for i in range(k_samples)]
            outs_b = [self._generate_one(self._model_b, self._tok_b, rb, sampling, sample_idx=i) for i in range(k_samples)]
            text_a, comp_a, stop_a = outs_a[0]
            text_b, comp_b, stop_b = outs_b[0]

            checks_a, passed_a = evaluate_checks(item.checks, text_a, stop_a)
            checks_b, passed_b = evaluate_checks(item.checks, text_b, stop_b)

            lockstep_b = []
            lockstep_a = []
            has_nf = False
            nf_side: Literal["a", "b", "both", "none"] = "none"
            source: Literal["a", "b", "none"] = "b" if comp_b else ("a" if comp_a else "none")
            if source == "b":
                la = self._score_completion_logits(self._model_a, ids_b, comp_b)
                lb = self._score_completion_logits(self._model_b, ids_b, comp_b)
                lockstep_b, has_nf, nf_side = _compute_lockstep_token_diffs_with_health(
                    comp_b, la, lb, self._tok_a, self._tok_b, "b", thresholds
                )
                if bidirectional and comp_a:
                    if comp_a == comp_b and ids_a == ids_b:
                        lockstep_a = list(lockstep_b)
                    else:
                        la2 = self._score_completion_logits(self._model_a, ids_a, comp_a)
                        lb2 = self._score_completion_logits(self._model_b, ids_a, comp_a)
                        lockstep_a, _, _ = _compute_lockstep_token_diffs_with_health(
                            comp_a, la2, lb2, self._tok_a, self._tok_b, "a", thresholds
                        )
            elif source == "a":
                la = self._score_completion_logits(self._model_a, ids_a, comp_a)
                lb = self._score_completion_logits(self._model_b, ids_a, comp_a)
                lockstep_a, has_nf, nf_side = _compute_lockstep_token_diffs_with_health(
                    comp_a, la, lb, self._tok_a, self._tok_b, "a", thresholds
                )

            primary = lockstep_b if source == "b" else lockstep_a
            finite = [t for t in primary if not t.is_non_finite]
            n_f = len(finite)
            mean_kl_ab = sum(float(t.kl_ab or t.kl) for t in finite) / n_f if n_f else 0.0
            mean_kl_ba = sum(float(t.kl_ba) for t in finite) / n_f if n_f else 0.0
            mean_js = sum(float(t.js) for t in finite) / n_f if n_f else 0.0
            mean_tv = sum(float(t.tv) for t in finite) / n_f if n_f else 0.0
            mean_dh = sum(float(t.entropy_b - t.entropy_a) for t in finite) / n_f if n_f else 0.0
            max_kl = max((float(t.kl) for t in primary), default=0.0)
            top1_flips = sum(1 for t in primary if t.is_top1_flip)
            conf_flips = sum(1 for t in primary if t.is_confident_flip)

            pr = PromptDiffResult(
                prompt_id=item.id,
                tag=item.tag,
                category=item.category,
                prompt_text=text_prompt,
                original_prompt=item.model_copy(deep=True),
                text_a=text_a,
                text_b=text_b,
                stop_reason_a=stop_a,
                stop_reason_b=stop_b,
                token_count_a=len(comp_a),
                token_count_b=len(comp_b),
                segments_a=segment_completion(text_a),
                segments_b=segment_completion(text_b),
                checks_a=checks_a,
                checks_b=checks_b,
                passed_a=passed_a,
                passed_b=passed_b,
                check_delta=compute_check_delta(passed_a, passed_b),  # type: ignore[arg-type]
                lockstep_source=source,
                lockstep_tokens=primary,
                lockstep_a=lockstep_a,
                lockstep_b=lockstep_b,
                confident_flips=conf_flips,
                rank1_flips=top1_flips,
                top1_flips=top1_flips,
                mean_kl=round(mean_kl_ab, 6),
                mean_kl_ab=round(mean_kl_ab, 6),
                mean_kl_ba=round(mean_kl_ba, 6),
                mean_js=round(mean_js, 6),
                mean_tv=round(mean_tv, 6),
                mean_delta_h=round(mean_dh, 6),
                max_kl=round(max_kl, 6),
                has_non_finite_logits=has_nf,
                non_finite_side=nf_side,
                prompt_token_ids=ids_b if source == "b" else ids_a,
                prompt_token_ids_a=ids_a,
                prompt_token_ids_b=ids_b,
                completion_token_ids_a=comp_a,
                completion_token_ids_b=comp_b,
            )
            pr.triage_score = compute_triage_score(pr)
            results.append(pr)

        results.sort(key=lambda r: r.triage_score, reverse=True)
        coverage, verdict = summarize_coverage_and_verdict(results, suite_source=suite_source)
        run_fp = compute_run_fingerprint(
            fp_a=fingerprint_model_ref(self.ref_a),
            fp_b=fingerprint_model_ref(self.ref_b),
            prompts_payload=[p.model_dump() for p in prompts],
            sampling=sampling.model_dump(),
            dtype="mlx",
            extra={"mode": "mlx_diff"},
        )
        now = utcnow_iso()
        bundle = RunBundle(
            run_id=rid,
            mode="mlx_diff",
            fingerprint=run_fp,
            created_at=now,
            started_at=started_at,
            updated_at=now,
            duration_sec=round(max(0.0, time.monotonic() - t0), 2),
            status="completed",
            progress=RunProgress(stage="completed", message=verdict, completed_prompts=len(results), total_prompts=len(results)),
            model_a=self.ref_a,
            model_b=self.ref_b,
            sampling=sampling,
            thresholds=thresholds,
            estimation=EstimationMeta(mode="exact"),
            verdict=verdict,
            coverage=coverage,
            prompts=results,
            metadata={"backend": "mlx_lm"},
        )
        bundle.summary = compute_run_summary(bundle, is_parity_mode=parity_mode)
        bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
        return bundle

    def unload(self) -> None:
        self._model_a = None
        self._model_b = None
        self._tok_a = None
        self._tok_b = None
