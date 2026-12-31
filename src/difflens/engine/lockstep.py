"""Lockstep teacher-forced scoring, per-token distribution diffs, and segment mapping."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from difflens.engine.generation import _decode_single_token, _PromptSideGen
from difflens.engine.hooks import _unwrap_peft_model, input_vocab_size
from difflens.schemas import SegmentSpan, ThresholdConfig, TokenCandidate, TokenDiff

_NOISE_FLOOR_MIN = 1e-3
_NON_FINITE_KL_SENTINEL = 100.0
_NON_FINITE_JS_SENTINEL = 0.693147  # ln(2)
_TOKEN_DIFF_CHUNK_ROWS = 16


@dataclass
class _LockstepPlan:
    """Which raw token IDs both models score for one prompt."""

    source: Literal["a", "b", "none"]
    prompt_ids: list[int]
    completion_ids: list[int]
    oov_b: int = 0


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
        indices = [pos for pos, mid in enumerate(token_midpoints) if sp.start_char <= mid < sp.end_char]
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
                bad_b_mask[: nf_end - chunk_start] = (
                    bad_b_mask[: nf_end - chunk_start] | non_finite_mask_b[chunk_start:nf_end].bool()
                )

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
            (0.5 * (pa_s * (log_pa_s - log_m)).sum(dim=-1) + 0.5 * (pb_s * (log_pb_s - log_m)).sum(dim=-1))
            .clamp(min=0.0)
            .tolist()
        )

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
