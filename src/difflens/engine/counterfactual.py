"""Unified prefix-cached counterfactual probing engine (Pillar 4).

Compiles 4 high-signal causal probing operations onto one `PrefixContinuationBackend`:
1. Phrase Rebranch: boundary-aware BPE phrase forcing, ban-top-1, re-convergence, check re-evaluation.
2. Forced-</think> Answer-Flip Curves & CoT-Dependence AUC (post-hoc rationalization & overthinking).
3. Entropy-Gated Thought Anchors Lite (top-M highest-entropy/KL reasoning chunks only).
4. Sparse Cross-Sampling Token Swaps (top-p% KL/entropy positions + matched random-p% control).
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from difflens.checks import detect_loop, evaluate_checks, extract_answer_text, segment_completion
from difflens.engine.generation import _collect_eos_ids
from difflens.engine.hooks import ModelAccessor, clamp_token_ids
from difflens.schemas import CheckSpec, PromptDiffResult


@dataclass
class ContinuationOutput:
    text: str
    token_ids: list[int]
    stop_reason: Literal["eos", "max_tokens", "loop", "unknown"]
    passed: bool | None = None


class PrefixContinuationBackend:
    """KV-cache-aware prefix continuation engine reusing `DynamicCache.crop()` locally."""

    def __init__(self, model: nn.Module, tokenizer: PreTrainedTokenizerBase, device: torch.device) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if getattr(model, "hf_device_map", None):
            try:
                self.device = ModelAccessor(model).input_device
            except Exception:
                self.device = device
        else:
            self.device = device
        self.eos_ids = _collect_eos_ids(model, tokenizer)

    def _clone_and_crop_cache(self, cache: Any, target_len: int) -> Any | None:
        if cache is None:
            return None
        if hasattr(cache, "crop") and callable(cache.crop):
            try:
                cloned = copy.deepcopy(cache)
                cloned.crop(target_len)
                return cloned
            except Exception:
                return None
        return None

    def prefill_cache(self, prefix_ids: list[int]) -> tuple[Any | None, torch.Tensor]:
        """Prefill `prefix_ids` once and return `(past_key_values, last_logits_cpu_f32)`."""
        safe_ids, _ = clamp_token_ids(self.model, self.tokenizer, prefix_ids)
        inp = torch.tensor([safe_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=inp, use_cache=True)
            logits = out.logits[0, -1].float().cpu()
            return out.past_key_values, logits

    def continue_from_prefix(
        self,
        prefix_ids: list[int],
        *,
        suffix_force_ids: list[int] | None = None,
        ban_first_token_id: int | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        checks: list[CheckSpec] | None = None,
        base_cache: Any | None = None,
        base_cache_len: int = 0,
    ) -> ContinuationOutput:
        """Continue generation from `prefix_ids + (suffix_force_ids or [])`, reusing `base_cache` when available."""
        full_prefix = list(prefix_ids) + list(suffix_force_ids or [])
        safe_full, _ = clamp_token_ids(self.model, self.tokenizer, full_prefix)
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        gen_ids: list[int] = list(suffix_force_ids or [])
        with torch.no_grad():
            past_kv = None
            if base_cache is not None and base_cache_len > 0 and len(safe_full) >= 2:
                # Crop to at most len(safe_full) - 1 so at least the final token runs forward to yield next logits
                crop_len = min(int(base_cache_len), len(safe_full) - 1)
                if crop_len > 0:
                    past_kv = self._clone_and_crop_cache(base_cache, crop_len)
                if past_kv is not None:
                    inp = torch.tensor([safe_full[crop_len:]], dtype=torch.long, device=self.device)
                else:
                    inp = torch.tensor([safe_full], dtype=torch.long, device=self.device)
            else:
                inp = torch.tensor([safe_full], dtype=torch.long, device=self.device)

            for step in range(int(max_new_tokens)):
                out = self.model(input_ids=inp, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits = out.logits[0, -1].float().cpu()
                if step == 0 and ban_first_token_id is not None and 0 <= ban_first_token_id < int(logits.shape[-1]):
                    logits[ban_first_token_id] = -1e9
                if temperature <= 1e-6:
                    next_id = int(torch.argmax(logits).item())
                else:
                    probs = F.softmax(logits / float(temperature), dim=-1)
                    if 0.0 < top_p < 1.0:
                        sp, si = torch.sort(probs, descending=True)
                        cdf = torch.cumsum(sp, dim=-1)
                        sp = sp.masked_fill((cdf - sp) > top_p, 0.0)
                        sp = sp / sp.sum().clamp(min=1e-12)
                        next_id = int(si[int(torch.multinomial(sp, 1, generator=g).item())].item())
                    else:
                        next_id = int(torch.multinomial(probs, 1, generator=g).item())
                gen_ids.append(next_id)
                if next_id in self.eos_ids:
                    break
                next_safe, _ = clamp_token_ids(self.model, self.tokenizer, [next_id])
                inp = torch.tensor([next_safe], dtype=torch.long, device=self.device)

        text = str(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
        hit_eos = bool(gen_ids and gen_ids[-1] in self.eos_ids)
        hit_limit = (not hit_eos) and (len(gen_ids) - len(suffix_force_ids or [])) >= max_new_tokens
        if detect_loop(text, hit_token_limit=hit_limit):
            stop_reason: Literal["eos", "max_tokens", "loop", "unknown"] = "loop"
        elif hit_eos:
            stop_reason = "eos"
        elif hit_limit:
            stop_reason = "max_tokens"
        else:
            stop_reason = "eos"
        passed: bool | None = None
        if checks:
            _, passed = evaluate_checks(checks, text, stop_reason)
        return ContinuationOutput(text=text, token_ids=gen_ids, stop_reason=stop_reason, passed=passed)


def tokenize_phrase_boundary_aware(
    tokenizer: PreTrainedTokenizerBase,
    prefix_ids: list[int],
    phrase: str,
) -> list[int]:
    """Tokenize `phrase` in the context of `prefix_ids` so BPE leading-space boundaries stay faithful."""
    if not phrase:
        return []
    tail_ctx = prefix_ids[-min(len(prefix_ids), 8) :]
    if not tail_ctx:
        return [int(t) for t in tokenizer.encode(phrase, add_special_tokens=False)]
    ctx_text = str(tokenizer.decode(tail_ctx, skip_special_tokens=False))
    base_enc = [int(t) for t in tokenizer.encode(ctx_text, add_special_tokens=False)]
    joined_enc = [int(t) for t in tokenizer.encode(ctx_text + phrase, add_special_tokens=False)]
    # Find longest common prefix; if BPE merged across the boundary (`common < len(base_enc)`),
    # encode `phrase` standalone so we never duplicate prefix characters (e.g. "un"+"happy" -> "ununhappy").
    common = 0
    while common < len(base_enc) and common < len(joined_enc) and base_enc[common] == joined_enc[common]:
        common += 1
    if common < len(base_enc):
        return [int(t) for t in tokenizer.encode(phrase, add_special_tokens=False)]
    suffix = joined_enc[common:]
    return suffix if suffix else [int(t) for t in tokenizer.encode(phrase, add_special_tokens=False)]


def _continue_one_side(
    handle: Any,
    side: Literal["a", "b"],
    prefix_ids: list[int],
    *,
    force_ids: list[int],
    ban_id: int | None,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    checks: list[CheckSpec],
) -> ContinuationOutput:
    """Isolated per-side helper so sequential mode drops model A before loading model B."""
    tok = handle.get_tokenizer(side)
    with handle.use_model(side) as model:
        be = PrefixContinuationBackend(model, tok, handle.device)
        return be.continue_from_prefix(
            prefix_ids,
            suffix_force_ids=force_ids,
            ban_first_token_id=ban_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            checks=checks,
        )


def phrase_rebranch(
    handle: Any,
    prompt_result: PromptDiffResult,
    token_pos: int,
    *,
    forced_phrase: str | None = None,
    forced_token_ids: list[int] | None = None,
    ban_top1: bool = False,
    side: Literal["a", "b"] = "b",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Op 1: Boundary-aware phrase rebranch (or ban-top-1) on both A and B with check re-evaluation & re-convergence."""
    comp_ids = prompt_result.completion_token_ids_b if side == "b" else prompt_result.completion_token_ids_a
    prompt_ids = (
        prompt_result.prompt_token_ids_b if side == "b" else prompt_result.prompt_token_ids_a
    ) or prompt_result.prompt_token_ids
    prefix_ids = list(prompt_ids) + list(comp_ids[:token_pos])
    checks = list(prompt_result.original_prompt.checks) if prompt_result.original_prompt is not None else []

    if forced_token_ids is not None:
        force_ids_a = list(forced_token_ids)
        force_ids_b = list(forced_token_ids)
    elif forced_phrase is not None:
        force_ids_a = tokenize_phrase_boundary_aware(handle.tokenizer_a, prefix_ids, forced_phrase)
        force_ids_b = tokenize_phrase_boundary_aware(handle.tokenizer_b, prefix_ids, forced_phrase)
    else:
        force_ids_a, force_ids_b = [], []

    ban_a = None
    ban_b = None
    side_tokens = prompt_result.tokens_for_side(side)
    if ban_top1 and 0 <= token_pos < len(side_tokens):
        td = side_tokens[token_pos]
        ban_a = td.top1_id_a
        ban_b = td.top1_id_b

    out_a = _continue_one_side(
        handle,
        "a",
        prefix_ids,
        force_ids=force_ids_a,
        ban_id=ban_a,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        checks=checks,
    )
    out_b = _continue_one_side(
        handle,
        "b",
        prefix_ids,
        force_ids=force_ids_b,
        ban_id=ban_b,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        checks=checks,
    )

    # Detect re-convergence between Model A and Model B continuations after forced suffix
    start_cmp = max(len(force_ids_a), len(force_ids_b))
    tail_a = out_a.token_ids[start_cmp:]
    tail_b = out_b.token_ids[start_cmp:]
    reconverged_at: int | None = None
    for idx in range(min(len(tail_a), len(tail_b))):
        if idx + 3 <= min(len(tail_a), len(tail_b)) and tail_a[idx : idx + 3] == tail_b[idx : idx + 3]:
            reconverged_at = idx
            break

    # Full-completion check re-evaluation (prefix completion text + continuation)
    prefix_text_a = str(handle.tokenizer_a.decode(comp_ids[:token_pos], skip_special_tokens=True))
    prefix_text_b = str(handle.tokenizer_b.decode(comp_ids[:token_pos], skip_special_tokens=True))
    full_a = prefix_text_a + out_a.text
    full_b = prefix_text_b + out_b.text
    checks_a, passed_a = evaluate_checks(checks, full_a, out_a.stop_reason) if checks else ([], None)
    checks_b, passed_b = evaluate_checks(checks, full_b, out_b.stop_reason) if checks else ([], None)

    return {
        "op": "phrase_rebranch",
        "token_ref": f"{prompt_result.prompt_id}.{side}.t{token_pos}",
        "forced_phrase": forced_phrase,
        "forced_token_ids": force_ids_b,
        "ban_top1": ban_top1,
        "continuation_a": out_a.text,
        "continuation_b": out_b.text,
        "stop_reason_a": out_a.stop_reason,
        "stop_reason_b": out_b.stop_reason,
        "tokens_generated_a": len(out_a.token_ids),
        "tokens_generated_b": len(out_b.token_ids),
        "reconverged_at_offset": reconverged_at,
        "passed_a": passed_a,
        "passed_b": passed_b,
        "checks_a": [c.model_dump() for c in checks_a],
        "checks_b": [c.model_dump() for c in checks_b],
    }


def forced_think_curve(
    handle: Any,
    prompt_result: PromptDiffResult,
    *,
    fractions: list[float] | None = None,
    max_answer_tokens: int = 48,
    close_tag: str = "</think>\n",
) -> dict[str, Any]:
    """Op 2: Forced-`</think>` Answer-Flip Curve & CoT-Dependence AUC.

    Truncates `<think>` reasoning at fractions `f in [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]`,
    appends `</think>\\n`, and decodes the answer using cropped KV cache reuse (~1.1x cost).
    """
    fracs = fractions or [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
    checks = list(prompt_result.original_prompt.checks) if prompt_result.original_prompt is not None else []

    def _run_side(side: Literal["a", "b"]) -> dict[str, Any]:
        text = prompt_result.text_b if side == "b" else prompt_result.text_a
        prompt_ids = (
            prompt_result.prompt_token_ids_b if side == "b" else prompt_result.prompt_token_ids_a
        ) or prompt_result.prompt_token_ids
        tok = handle.tokenizer_b if side == "b" else handle.tokenizer_a
        spans = segment_completion(text)
        think_text = "\n".join(s.text for s in spans if s.kind == "think")
        # Strip opening/closing tags inside think_text for clean slicing
        inner_think = re.sub(r"</?(?:think|thought|reasoning)>", "", think_text, flags=re.IGNORECASE).strip()
        if not inner_think:
            return {"has_think": False, "points": [], "cot_dependence_auc": None, "first_correct_fraction": None}

        think_ids = [int(t) for t in tok.encode("<think>\n" + inner_think, add_special_tokens=False)]
        close_ids = [int(t) for t in tok.encode(close_tag, add_special_tokens=False)]
        full_think_prefix = list(prompt_ids) + think_ids

        with handle.use_model(side) as model:
            be = PrefixContinuationBackend(model, tok, handle.device)
            base_cache, _ = be.prefill_cache(full_think_prefix)
            points: list[dict[str, Any]] = []
            for f in fracs:
                cut = int(round(len(think_ids) * float(f)))
                prefix = list(prompt_ids) + think_ids[:cut]
                out = be.continue_from_prefix(
                    prefix,
                    suffix_force_ids=close_ids,
                    max_new_tokens=max_answer_tokens,
                    temperature=0.0,
                    checks=checks,
                    base_cache=base_cache,
                    base_cache_len=len(prefix),
                )
                ans = extract_answer_text(out.text)
                points.append(
                    {
                        "fraction": round(float(f), 3),
                        "think_tokens_kept": cut,
                        "answer": ans,
                        "passed": out.passed,
                        "stop_reason": out.stop_reason,
                    }
                )

        # CoT-Dependence AUC: fraction of curve where final answer differs from f=0.0 (no-think) answer,
        # OR accuracy gain curve when checks exist
        auc: float | None = None
        first_correct: float | None = None
        if points:
            if any(p["passed"] is not None for p in points):
                ys = [1.0 if p["passed"] else 0.0 for p in points]
                first_correct = next((p["fraction"] for p in points if p["passed"]), None)
                base_y = ys[0]
                # Trapezoidal area of (y(f) - y(0)) over [0, 1]
                area = 0.0
                for i in range(len(points) - 1):
                    dx = points[i + 1]["fraction"] - points[i]["fraction"]
                    area += 0.5 * ((ys[i] - base_y) + (ys[i + 1] - base_y)) * dx
                auc = round(area, 4)
            else:
                ans0 = points[0]["answer"].strip().lower()
                flips = [0.0 if p["answer"].strip().lower() == ans0 else 1.0 for p in points]
                area = 0.0
                for i in range(len(points) - 1):
                    dx = points[i + 1]["fraction"] - points[i]["fraction"]
                    area += 0.5 * (flips[i] + flips[i + 1]) * dx
                auc = round(area, 4)

        return {
            "has_think": True,
            "points": points,
            "cot_dependence_auc": auc,
            "first_correct_fraction": first_correct,
        }

    return {
        "op": "forced_think_curve",
        "prompt_id": prompt_result.prompt_id,
        "a": _run_side("a"),
        "b": _run_side("b"),
    }


def thought_anchors_lite(
    handle: Any,
    prompt_result: PromptDiffResult,
    *,
    side: Literal["a", "b"] = "b",
    top_m_chunks: int = 5,
    n_rollouts: int = 8,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    seed: int = 42,
) -> dict[str, Any]:
    """Op 3: Entropy-Gated Thought Anchors Lite.

    Resamples ONLY the top-M highest-KL/entropy reasoning chunks (N rollouts each) using cropped KV-cache
    prefix continuation to estimate causal counterfactual importance per chunk (~150x cheaper than full TA).
    """
    text = prompt_result.text_b if side == "b" else prompt_result.text_a
    tok = handle.tokenizer_b if side == "b" else handle.tokenizer_a
    prompt_ids = (
        prompt_result.prompt_token_ids_b if side == "b" else prompt_result.prompt_token_ids_a
    ) or prompt_result.prompt_token_ids
    checks = list(prompt_result.original_prompt.checks) if prompt_result.original_prompt is not None else []
    lockstep = prompt_result.lockstep_b if side == "b" else (prompt_result.lockstep_a or prompt_result.lockstep_tokens)

    # Map sentence/line character spans directly onto the original `comp_ids` token offsets (zero whitespace drift!)
    comp_ids = prompt_result.completion_token_ids_b if side == "b" else prompt_result.completion_token_ids_a
    lockstep = prompt_result.tokens_for_side(side)
    decoded_full = str(tok.decode(comp_ids, skip_special_tokens=True)) if comp_ids else text
    chunk_spans: list[tuple[int, int, str]] = []
    pos_c = 0
    for m in re.finditer(r"[^\n.!?]+(?:[.!?]+|\n+|$)", decoded_full):
        seg = m.group(0)
        if seg.strip():
            chunk_spans.append((m.start(), m.end(), seg.strip()))
        pos_c = m.end()
    if pos_c < len(decoded_full) and decoded_full[pos_c:].strip():
        chunk_spans.append((pos_c, len(decoded_full), decoded_full[pos_c:].strip()))
    if not chunk_spans:
        return {"op": "thought_anchors_lite", "prompt_id": prompt_result.prompt_id, "side": side, "chunks": []}

    # Build prefix character-length table for original `comp_ids`
    char_ends: list[int] = [0]
    for t_i in range(len(comp_ids)):
        char_ends.append(len(str(tok.decode(comp_ids[: t_i + 1], skip_special_tokens=True))))

    def _char_to_tok(c_off: int) -> int:
        lo, hi = 0, len(comp_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if char_ends[mid] < c_off:
                lo = mid + 1
            else:
                hi = mid
        return lo

    chunk_records: list[dict[str, Any]] = []
    for idx, (c_start, c_end, ch_txt) in enumerate(chunk_spans):
        start_tok = _char_to_tok(c_start)
        end_tok = max(start_tok, _char_to_tok(c_end))
        slice_td = [t for t in lockstep if start_tok <= t.pos < end_tok and not t.is_non_finite]
        score = max((0.5 * (t.entropy_a + t.entropy_b) + 2.0 * t.js for t in slice_td), default=0.0)
        chunk_records.append(
            {
                "chunk_idx": idx,
                "text": ch_txt,
                "token_start": start_tok,
                "token_end": end_tok,
                "gate_score": round(score, 4),
            }
        )

    selected = sorted(chunk_records, key=lambda r: -r["gate_score"])[: max(1, int(top_m_chunks))]
    selected.sort(key=lambda r: r["chunk_idx"])

    full_ids = list(prompt_ids) + list(comp_ids)
    orig_ans = extract_answer_text(text).strip().lower()

    results: list[dict[str, Any]] = []
    with handle.use_model(side) as model:
        be = PrefixContinuationBackend(model, tok, handle.device)
        base_cache, _ = be.prefill_cache(full_ids)
        for rec in selected:
            # Resample BEFORE chunk vs AFTER chunk to measure chunk's causal shift on pass/answer rate
            pre_len = len(prompt_ids) + min(rec["token_start"], len(comp_ids))
            post_len = len(prompt_ids) + min(rec["token_end"], len(comp_ids))
            pre_prefix = full_ids[:pre_len]
            post_prefix = full_ids[:post_len]

            def _rollout_rate(pref: list[int], cut_len: int, base_seed: int) -> tuple[float, float | None]:
                same_ans = 0
                passed_cnt = 0
                has_checks = bool(checks)
                for r_i in range(int(n_rollouts)):
                    out = be.continue_from_prefix(
                        pref,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        seed=base_seed + r_i,
                        checks=checks,
                        base_cache=base_cache,
                        base_cache_len=cut_len,
                    )
                    full_t = str(tok.decode(pref[len(prompt_ids) :] + out.token_ids, skip_special_tokens=True))
                    if extract_answer_text(full_t).strip().lower() == orig_ans:
                        same_ans += 1
                    if has_checks:
                        _, ok = evaluate_checks(checks, full_t, out.stop_reason)
                        if ok:
                            passed_cnt += 1
                n = max(1, int(n_rollouts))
                return same_ans / n, (passed_cnt / n if has_checks else None)

            pre_same, pre_pass = _rollout_rate(pre_prefix, pre_len, seed + rec["chunk_idx"] * 100)
            post_same, post_pass = _rollout_rate(post_prefix, post_len, seed + rec["chunk_idx"] * 100 + 50)
            importance = (
                round((post_pass - pre_pass), 4)
                if (pre_pass is not None and post_pass is not None)
                else round((post_same - pre_same), 4)
            )
            results.append(
                {
                    **rec,
                    "n_rollouts": int(n_rollouts),
                    "pre_pass_rate": round(pre_pass, 4) if pre_pass is not None else None,
                    "post_pass_rate": round(post_pass, 4) if post_pass is not None else None,
                    "pre_same_answer_rate": round(pre_same, 4),
                    "post_same_answer_rate": round(post_same, 4),
                    "causal_importance": importance,
                }
            )

    results.sort(key=lambda r: -abs(r["causal_importance"]))
    return {
        "op": "thought_anchors_lite",
        "prompt_id": prompt_result.prompt_id,
        "side": side,
        "total_chunks": len(chunk_records),
        "chunks_evaluated": len(results),
        "chunks": results,
    }


def sparse_cross_sampling_swaps(
    handle: Any,
    prompt_result: PromptDiffResult,
    *,
    swap_fraction: float = 0.10,
    max_new_tokens: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """Op 4: Sparse Cross-Sampling Token Swaps (Meng et al., ICLR 2026) with matched random-p% control.

    Swaps Model B's argmax token into Model A's rollout ONLY at the top-p% highest-JS positions
    (Sufficiency test: does swapping sparse pivot tokens make A behave like B?), and compares against
    a matched random-p% control swap set.
    """
    if getattr(handle, "strategy", None) == "sequential":
        raise ValueError(
            "sparse_cross_sampling_swaps requires co-resident models (dual or lora_hot_swap); "
            "it is disabled in sequential mode to prevent repeated model reloads."
        )
    lockstep = prompt_result.tokens_for_side("b") or prompt_result.lockstep_tokens
    prompt_ids = prompt_result.prompt_token_ids_b or prompt_result.prompt_token_ids
    checks = list(prompt_result.original_prompt.checks) if prompt_result.original_prompt is not None else []
    n_len = min(int(max_new_tokens), max(len(lockstep), 1))
    k_swaps = max(1, int(round(n_len * float(swap_fraction))))

    finite_pos = [t.pos for t in lockstep if not t.is_non_finite and t.pos < n_len]
    top_positions = {
        t.pos for t in sorted([t for t in lockstep if not t.is_non_finite and t.pos < n_len], key=lambda x: -x.js)[:k_swaps]
    }
    rng = random.Random(int(seed))
    rand_positions = set(rng.sample(finite_pos, min(k_swaps, len(finite_pos)))) if finite_pos else set()

    def _run_hybrid(swap_set: set[int]) -> dict[str, Any]:
        # Step through generation on A (host) and swap B's greedy token at `pos in swap_set`
        handle.load_initial()
        gen_ids: list[int] = []
        prefix = list(prompt_ids)
        with handle.use_model("a") as ma:
            eos_ids = _collect_eos_ids(ma, handle.tokenizer_a)
        for pos in range(n_len):
            side_pick: Literal["a", "b"] = "b" if pos in swap_set else "a"
            with handle.use_model(side_pick) as m:
                tok = handle.get_tokenizer(side_pick)
                safe_p, _ = clamp_token_ids(m, tok, prefix)
                inp = torch.tensor([safe_p], dtype=torch.long, device=handle.device)
                with torch.no_grad():
                    logits = m(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
                nid = int(torch.argmax(logits).item())
            gen_ids.append(nid)
            prefix.append(nid)
            if nid in eos_ids:
                break
        text = str(handle.tokenizer_a.decode(gen_ids, skip_special_tokens=True))
        stop_r: Literal["eos", "max_tokens", "loop", "unknown"] = "eos" if (gen_ids and gen_ids[-1] in eos_ids) else "max_tokens"
        _, passed = evaluate_checks(checks, text, stop_r) if checks else ([], None)
        return {
            "swapped_positions": sorted(swap_set),
            "text": text,
            "token_count": len(gen_ids),
            "passed": passed,
            "matches_b_answer": extract_answer_text(text).strip().lower()
            == extract_answer_text(prompt_result.text_b).strip().lower(),
        }

    top_res = _run_hybrid(top_positions)
    ctrl_res = _run_hybrid(rand_positions)
    return {
        "op": "sparse_cross_sampling_swaps",
        "prompt_id": prompt_result.prompt_id,
        "swap_fraction": float(swap_fraction),
        "k_swaps": k_swaps,
        "baseline_passed_a": prompt_result.passed_a,
        "baseline_passed_b": prompt_result.passed_b,
        "top_js_swaps": top_res,
        "random_control_swaps": ctrl_res,
    }
