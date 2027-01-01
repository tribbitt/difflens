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
from difflens.engine.hooks import ModelAccessor, _unwrap_peft_model, input_vocab_size
from difflens.schemas import SegmentSpan, ThresholdConfig, TokenCandidate, TokenDiff, TopKUnionItem

_NOISE_FLOOR_MIN = 1e-3
_NON_FINITE_KL_SENTINEL = 100.0
_NON_FINITE_JS_SENTINEL = 0.693147  # ln(2)
_LN2 = math.log(2.0)
_OOV_SMOOTH_EPS = 1e-6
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
    """Use `logits_to_keep` on long prompts for backends where it avoids full-sequence `[S, V]` materialization.

    - Short prompts (< 256 tokens): negligible memory savings; use full forward.
    - MPS: Metal switches to a skinny GEMM kernel for <= 8 rows, so require `completion_len >= 16`.
    - CPU & CUDA: verified for `completion_len >= 2` (saves up to 125x logits VRAM on 152K-vocab models).
    """
    if prompt_len < _LOGITS_TO_KEEP_MIN_PROMPT_TOKENS or completion_len < 2:
        return False
    if device.type in {"cpu", "cuda"}:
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
    input_dev = device
    if getattr(model, "hf_device_map", None):
        try:
            input_dev = ModelAccessor(model).input_device
        except Exception:
            input_dev = device
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=input_dev)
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
    input_dev = device
    if getattr(model, "hf_device_map", None):
        try:
            input_dev = ModelAccessor(model).input_device
        except Exception:
            input_dev = device
    inp = torch.tensor([short_ids], dtype=torch.long, device=input_dev)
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
    """Compute v2 7-float orthogonal per-token metrics (nats, float32), top-k union, flips, and NaN/Inf health.

    Handles vocabulary mismatch (V_A != V_B) on the augmented union V_A U V_B without re-normalizing
    over the shared prefix, giving exact finite JS and smoothed KL only on disjoint support.
    """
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

        # Full-support entropies in nats: H(P) = -sum p * log p (0 * -inf -> 0 via where)
        ent_a_vec = (
            (-torch.where(pa_full > 0, pa_full * log_pa_full, torch.zeros_like(pa_full))).sum(dim=-1).clamp(min=0.0).tolist()
        )
        ent_b_vec = (
            (-torch.where(pb_full > 0, pb_full * log_pb_full, torch.zeros_like(pb_full))).sum(dim=-1).clamp(min=0.0).tolist()
        )

        new_mass_a_t = pa_full[:, shared_v:].sum(dim=-1) if v_a > shared_v else torch.zeros(c_len, dtype=torch.float32)
        new_mass_b_t = pb_full[:, shared_v:].sum(dim=-1) if v_b > shared_v else torch.zeros(c_len, dtype=torch.float32)
        new_mass_a_vec = new_mass_a_t.tolist()
        new_mass_b_vec = new_mass_b_t.tolist()

        pa_s = pa_full[:, :shared_v]
        pb_s = pb_full[:, :shared_v]
        log_pa_s = log_pa_full[:, :shared_v]
        log_pb_s = log_pb_full[:, :shared_v]

        # Exact log-space JS on shared support + exact disjoint-support term (ln2 / 2) * (m_oov_A + m_oov_B)
        log_m_s = torch.logaddexp(log_pa_s, log_pb_s) - _LN2
        js_shared = 0.5 * (
            torch.where(pa_s > 0, pa_s * (log_pa_s - log_m_s), torch.zeros_like(pa_s)).sum(dim=-1)
            + torch.where(pb_s > 0, pb_s * (log_pb_s - log_m_s), torch.zeros_like(pb_s)).sum(dim=-1)
        )
        js_vec = (js_shared + 0.5 * _LN2 * (new_mass_a_t + new_mass_b_t)).clamp(min=0.0, max=_LN2).tolist()

        # Total Variation distance on augmented union V_A U V_B: 0.5 * (sum_S |p_A - p_B| + m_oov_A + m_oov_B)
        tv_vec = (0.5 * ((pa_s - pb_s).abs().sum(dim=-1) + new_mass_a_t + new_mass_b_t)).clamp(min=0.0, max=1.0).tolist()

        # Forward KL(A||B) and Reverse KL(B||A) on augmented union (exact when OOV mass is 0, eps-smoothed on OOV)
        kl_ab_shared = torch.where(pa_s > 0, pa_s * (log_pa_s - log_pb_s), torch.zeros_like(pa_s)).sum(dim=-1)
        kl_ba_shared = torch.where(pb_s > 0, pb_s * (log_pb_s - log_pa_s), torch.zeros_like(pb_s)).sum(dim=-1)
        if v_a > shared_v:
            pa_oov = pa_full[:, shared_v:]
            log_pa_oov = log_pa_full[:, shared_v:]
            kl_ab_oov = torch.where(pa_oov > 0, pa_oov * (log_pa_oov - math.log(_OOV_SMOOTH_EPS)), torch.zeros_like(pa_oov)).sum(
                dim=-1
            )
            kl_ab_t = (kl_ab_shared + kl_ab_oov).clamp(min=0.0)
        else:
            kl_ab_t = kl_ab_shared.clamp(min=0.0)

        if v_b > shared_v:
            pb_oov = pb_full[:, shared_v:]
            log_pb_oov = log_pb_full[:, shared_v:]
            kl_ba_oov = torch.where(pb_oov > 0, pb_oov * (log_pb_oov - math.log(_OOV_SMOOTH_EPS)), torch.zeros_like(pb_oov)).sum(
                dim=-1
            )
            kl_ba_t = (kl_ba_shared + kl_ba_oov).clamp(min=0.0)
        else:
            kl_ba_t = kl_ba_shared.clamp(min=0.0)

        kl_ab_vec = kl_ab_t.tolist()
        kl_ba_vec = kl_ba_t.tolist()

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
        pa_at_top1_b_list = pa_at_top1_b.squeeze(1).tolist()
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
            row_non_finite = bool(bad_a_list[row] or bad_b_list[row])
            if row_non_finite:
                kl_ab_val = _NON_FINITE_KL_SENTINEL
                kl_ba_val = _NON_FINITE_KL_SENTINEL
                js_val = _NON_FINITE_JS_SENTINEL
                tv_val = 1.0
                ent_a_val = 0.0
                ent_b_val = 0.0
            else:
                kl_ab_val = float(kl_ab_vec[row])
                if not math.isfinite(kl_ab_val):
                    kl_ab_val = _NON_FINITE_KL_SENTINEL
                    row_non_finite = True
                kl_ba_val = float(kl_ba_vec[row])
                if not math.isfinite(kl_ba_val):
                    kl_ba_val = _NON_FINITE_KL_SENTINEL
                    row_non_finite = True
                js_val = float(js_vec[row])
                if not math.isfinite(js_val):
                    js_val = _NON_FINITE_JS_SENTINEL
                    row_non_finite = True
                tv_val = float(tv_vec[row]) if math.isfinite(tv_vec[row]) else 1.0
                ent_a_val = float(ent_a_vec[row]) if math.isfinite(ent_a_vec[row]) else 0.0
                ent_b_val = float(ent_b_vec[row]) if math.isfinite(ent_b_vec[row]) else 0.0

            tids_a = tids_a_rows[row]
            tprobs_a = tprobs_a_rows[row]
            tlogits_a = tlogits_a_rows[row]
            rank_map_a = {int(t_id): r + 1 for r, t_id in enumerate(tids_a)}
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
            rank_map_b = {int(t_id): r + 1 for r, t_id in enumerate(tids_b)}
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

            # Cross-filled Top-K union (instant Distribution drawer without extra forward pass)
            union_ids: list[int] = []
            seen_u: set[int] = set()
            for u_id in (*tids_b[:6], *tids_a[:6]):
                ui = int(u_id)
                if ui not in seen_u:
                    seen_u.add(ui)
                    union_ids.append(ui)
            top_k_union: list[TopKUnionItem] = []
            for ui in union_ids:
                pa_u = float(pa_full[row, ui].item()) if ui < v_a else 0.0
                pb_u = float(pb_full[row, ui].item()) if ui < v_b else 0.0
                lpa_u = float(log_pa_full[row, ui].item()) if (ui < v_a and not row_non_finite) else None
                lpb_u = float(log_pb_full[row, ui].item()) if (ui < v_b and not row_non_finite) else None
                la_u = float(la_c[row, ui].item()) if ui < v_a else None
                lb_u = float(lb_c[row, ui].item()) if ui < v_b else None
                if la_u is not None and not math.isfinite(la_u):
                    la_u = None
                if lb_u is not None and not math.isfinite(lb_u):
                    lb_u = None
                if lpa_u is not None and not math.isfinite(lpa_u):
                    lpa_u = None
                if lpb_u is not None and not math.isfinite(lpb_u):
                    lpb_u = None
                top_k_union.append(
                    TopKUnionItem(
                        token_id=ui,
                        token_text=_dec(tokenizer_b if ui < v_b else tokenizer_a, dec_b if ui < v_b else dec_a, ui),
                        prob_a=round(pa_u, 6),
                        prob_b=round(pb_u, 6),
                        logp_a=round(lpa_u, 6) if lpa_u is not None else None,
                        logp_b=round(lpb_u, 6) if lpb_u is not None else None,
                        delta_logp=round(lpb_u - lpa_u, 6) if (lpa_u is not None and lpb_u is not None) else None,
                        logit_a=round(la_u, 4) if la_u is not None else None,
                        logit_b=round(lb_u, 4) if lb_u is not None else None,
                        delta_logit=round(lb_u - la_u, 4) if (la_u is not None and lb_u is not None) else None,
                        rank_a=rank_map_a.get(ui),
                        rank_b=rank_map_b.get(ui),
                    )
                )
            top_k_union.sort(key=lambda item: -max(item.prob_a, item.prob_b))

            top1_id_a = top_k_a[0].token_id
            top1_text_a = top_k_a[0].token_text
            raw_top1_prob_a = float(tprobs_a[0])
            raw_top2_prob_a = float(tprobs_a[1]) if len(tprobs_a) >= 2 else 0.0
            margin_a = max(0.0, raw_top1_prob_a - raw_top2_prob_a)

            top1_id_b = top_k_b[0].token_id
            top1_text_b = top_k_b[0].token_text
            raw_top1_prob_b = float(tprobs_b[0])
            raw_top2_prob_b = float(tprobs_b[1]) if len(tprobs_b) >= 2 else 0.0
            margin_b = max(0.0, raw_top1_prob_b - raw_top2_prob_b)

            rank_a_in_b = int(rank_a_in_b_vec[row]) if valid_a_in_b_list[row] else None
            rank_b_in_a = int(rank_b_in_a_vec[row]) if valid_b_in_a_list[row] else None
            prob_b_of_top1_a = float(pb_at_top1_a_list[row]) if valid_a_in_b_list[row] else 0.0
            prob_a_of_top1_b = float(pa_at_top1_b_list[row]) if valid_b_in_a_list[row] else 0.0

            is_top1_flip = top1_id_a != top1_id_b
            # Symmetric confident flip: detects confident forgetting (A->B) AND confident emergence (B->A)
            a_conf = (
                margin_a >= thresholds.confident_flip_margin
                and (raw_top1_prob_a - prob_b_of_top1_a) >= thresholds.confident_flip_min_prob_delta
            )
            b_conf = (
                margin_b >= thresholds.confident_flip_margin
                and (raw_top1_prob_b - prob_a_of_top1_b) >= thresholds.confident_flip_min_prob_delta
            )
            is_confident_flip = is_top1_flip and (a_conf or b_conf)

            prob_a_tok = float(pa_full[row, tid].item()) if tid < v_a else 0.0
            prob_b_tok = float(pb_full[row, tid].item()) if tid < v_b else 0.0
            logp_a_tok = float(log_pa_full[row, tid].item()) if (tid < v_a and not row_non_finite) else None
            logp_b_tok = float(log_pb_full[row, tid].item()) if (tid < v_b and not row_non_finite) else None
            if logp_a_tok is not None and not math.isfinite(logp_a_tok):
                logp_a_tok = None
            if logp_b_tok is not None and not math.isfinite(logp_b_tok):
                logp_b_tok = None
            oov_side: Literal["a", "b", "both", "none"] = (
                "both" if tid >= max(v_a, v_b) else ("a" if tid >= v_a else ("b" if tid >= v_b else "none"))
            )

            diffs.append(
                TokenDiff(
                    pos=pos,
                    token_id=tid,
                    token_text=_dec(src_tok, src_cache, tid),
                    segment="answer",
                    kl=round(kl_ab_val, 6),
                    kl_ab=round(kl_ab_val, 6),
                    kl_ba=round(kl_ba_val, 6),
                    js=round(js_val, 6),
                    tv=round(tv_val, 6),
                    entropy_a=round(ent_a_val, 6),
                    entropy_b=round(ent_b_val, 6),
                    logp_a=round(logp_a_tok, 6) if logp_a_tok is not None else None,
                    logp_b=round(logp_b_tok, 6) if logp_b_tok is not None else None,
                    delta_logp=(
                        round(logp_b_tok - logp_a_tok, 6) if (logp_a_tok is not None and logp_b_tok is not None) else None
                    ),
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
                    margin_b=round(margin_b, 6),
                    is_rank1_flip=is_top1_flip,
                    is_top1_flip=is_top1_flip,
                    is_confident_flip=is_confident_flip,
                    is_non_finite=row_non_finite,
                    top_k_a=top_k_a,
                    top_k_b=top_k_b,
                    top_k_union=top_k_union,
                    new_vocab_mass_a=round(float(new_mass_a_vec[row]), 6),
                    new_vocab_mass_b=round(float(new_mass_b_vec[row]), 6),
                    oov_side=oov_side,
                )
            )

    # Mark top-20% highest-entropy tokens as forking tokens (Wang et al. 80/20 rule)
    finite_entropies = sorted(0.5 * (d.entropy_a + d.entropy_b) for d in diffs if not d.is_non_finite)
    if len(finite_entropies) >= 5:
        n_fin = len(finite_entropies)
        thresh_idx = n_fin - max(1, int(0.2 * n_fin))
        fork_thresh = finite_entropies[thresh_idx]
        if fork_thresh > 0.0:
            for d in diffs:
                if not d.is_non_finite and 0.5 * (d.entropy_a + d.entropy_b) >= fork_thresh:
                    d.is_forking = True

    has_non_finite = any_bad_a or any_bad_b
    non_finite_side: Literal["a", "b", "both", "none"] = (
        "both" if (any_bad_a and any_bad_b) else ("a" if any_bad_a else ("b" if any_bad_b else "none"))
    )
    return diffs, has_non_finite, non_finite_side


# ---------------------------------------------------------------------------
# Exact Top-K Schur/KKT Divergence & Entropy Bounds (Endpoint / API Mode)
# ---------------------------------------------------------------------------


def _valid_unseen_cap(probs: list[float], top_k: int | None) -> float:
    """Return a guaranteed upper bound on any unobserved token's probability.

    When `top_k` is known, the K-th largest observed probability is a valid upper bound even if
    extra low-probability tokens (scored token or cross-filled lookups) were appended to the dict.
    If fewer than `top_k` tokens are present, we cannot bound unseen tokens below 1.0 unless r == 0.
    """
    clean = sorted((p for p in probs if p > 0.0 and math.isfinite(p)), reverse=True)
    if not clean:
        return 1.0
    if top_k is None:
        return clean[-1]
    if len(clean) >= int(top_k) and int(top_k) >= 1:
        return clean[int(top_k) - 1]
    return 1.0


def _topk_entropy_bounds(
    probs: list[float],
    vocab_size: int,
    *,
    p_cap: float | None = None,
    top_k: int | None = None,
) -> tuple[float, float]:
    """Exact Schur-concave majorization entropy lower bound and uniform-tail upper bound (nats)."""
    clean = [p for p in probs if p > 0.0 and math.isfinite(p)]
    if not clean:
        return 0.0, math.log(max(2, vocab_size))
    s_mass = sum(clean)
    if s_mass >= 1.0 - 1e-12:
        h = -sum(p * math.log(p) for p in clean)
        return max(0.0, h), max(0.0, h)
    r = max(0.0, 1.0 - s_mass)
    h_head = -sum(p * math.log(p) for p in clean)
    cap = float(p_cap) if p_cap is not None else _valid_unseen_cap(clean, top_k)
    cap = min(1.0, max(cap, 0.0))

    # Lower bound: pack residual mass r into floor(r / cap) atoms of mass cap + 1 remainder
    if cap > 1e-15 and cap < r:
        q = int(math.floor(r / cap))
        rem = max(0.0, r - q * cap)
        h_tail_lo = -q * cap * math.log(cap) - (rem * math.log(rem) if rem > 1e-15 else 0.0)
    elif r > 1e-15:
        # All residual mass fits in a single unseen token of probability r <= cap
        h_tail_lo = -r * math.log(r)
    else:
        h_tail_lo = 0.0

    # Upper bound: spread residual mass r uniformly over remaining V - |S| tokens
    rem_vocab = max(1, int(vocab_size) - len(clean))
    h_tail_hi = r * math.log(rem_vocab) - (r * math.log(r) if r > 1e-15 else 0.0)
    lo = max(0.0, h_head + h_tail_lo)
    hi = max(lo, h_head + h_tail_hi)
    return lo, hi


def _kkt_waterfill_kl_lower(
    p_source_only: list[float],
    r_source: float,
    r_target: float,
    m_only_target: float,
    p_cap_target: float,
) -> float:
    """Exact 1D KKT water-filling lower bound for the unmatched + tail KL(P||Q) contribution.

    Minimizes:
        sum_{v in S_only} p_v * log(p_v / x_v) + r_P * log(r_P / (M - sum x_v))
    where `M = m_only_Q + r_Q` is the total Q-mass outside `shared` (including Q's known mass on
    `only_Q` tokens, which P's tail `r_P` can overlap!), subject to `0 <= x_v <= cap_Q` and
    `sum x_v <= r_Q` (because `S_only` tokens lie in Q's unobserved tail).
    """
    m_total = max(0.0, float(m_only_target) + float(r_target))
    p_pos = [p for p in p_source_only if p > 1e-15]
    if not p_pos and r_source <= 1e-15:
        return 0.0
    if m_total <= 1e-15:
        return 0.0 if (not p_pos and r_source <= 1e-15) else 100.0
    if not p_pos:
        return max(0.0, r_source * math.log(r_source / m_total))

    cap = max(1e-15, min(1.0, float(p_cap_target)))
    r_t = max(0.0, float(r_target))
    if r_t <= 1e-15:
        # Unmatched source-only tokens have zero Q mass available in Q's tail
        return 100.0

    def _solve_x_for_budget(budget: float, include_tail: bool) -> list[float]:
        # Solve sum min(lam * p, cap) + (lam * r_source if include_tail else 0) = budget
        min_p = min(p_pos)
        denom_min = min(min_p, r_source) if (include_tail and r_source > 1e-15) else min_p
        hi = max(budget / max(denom_min, 1e-15), cap / max(min_p, 1e-15)) * 2.0 + 1.0
        hi = min(hi, 1e15)
        lo = 0.0
        for _ in range(72):
            mid = 0.5 * (lo + hi)
            used = sum(min(mid * p, cap) for p in p_pos) + (mid * r_source if include_tail else 0.0)
            if used < budget:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        return [min(lam * p, cap) for p in p_pos]

    # Step 1: unconstrained sum(x) <= r_target check with total budget M = m_only_target + r_target
    if r_source > 1e-15:
        x_vals = _solve_x_for_budget(m_total, include_tail=True)
        if sum(x_vals) > r_t:
            # Cap constraint sum(x) <= r_target is active
            x_vals = _solve_x_for_budget(r_t, include_tail=False)
    else:
        x_vals = _solve_x_for_budget(r_t, include_tail=False)

    # Ensure sum(x) never exceeds r_t due to numerical rounding
    s_x = sum(x_vals)
    if s_x > r_t and s_x > 1e-15:
        scale = r_t / s_x
        x_vals = [x * scale for x in x_vals]
        s_x = r_t

    rem_q = max(1e-15, m_total - s_x)
    val = sum(p * math.log(p / max(x, 1e-15)) for p, x in zip(p_pos, x_vals))
    if r_source > 1e-15:
        val += r_source * math.log(r_source / rem_q)
    return val


def compute_topk_bounds(
    logprobs_a: dict[int, float],
    logprobs_b: dict[int, float],
    *,
    vocab_size: int = 128000,
    cross_filled: bool = False,
    top_k: int | None = None,
    cap_a: float | None = None,
    cap_b: float | None = None,
) -> dict[str, float]:
    """Compute exact guaranteed lower/upper bounds for KL(A||B), KL(B||A), JS, TV, and H(A)/H(B) from Top-K logprobs.

    `top_k` (or explicit `cap_a`/`cap_b`) MUST be passed whenever the dicts contain extra non-Top-K
    entries (such as the scored token or cross-filled lookups) so the unseen-token cap stays valid.
    Never trusts `cross_filled=True` when unmatched tokens remain (`only_a` or `only_b` non-empty).
    All quantities are returned in nats.
    """
    probs_a = {int(k): min(1.0, max(0.0, math.exp(float(v)))) for k, v in logprobs_a.items() if math.isfinite(float(v))}
    probs_b = {int(k): min(1.0, max(0.0, math.exp(float(v)))) for k, v in logprobs_b.items() if math.isfinite(float(v))}

    eff_cap_a = float(cap_a) if cap_a is not None else _valid_unseen_cap(list(probs_a.values()), top_k)
    eff_cap_b = float(cap_b) if cap_b is not None else _valid_unseen_cap(list(probs_b.values()), top_k)

    h_a_lo, h_a_hi = _topk_entropy_bounds(list(probs_a.values()), vocab_size, p_cap=eff_cap_a)
    h_b_lo, h_b_hi = _topk_entropy_bounds(list(probs_b.values()), vocab_size, p_cap=eff_cap_b)

    r_a = max(0.0, 1.0 - sum(probs_a.values()))
    r_b = max(0.0, 1.0 - sum(probs_b.values()))

    shared = set(probs_a.keys()) & set(probs_b.keys())
    only_a = set(probs_a.keys()) - shared
    only_b = set(probs_b.keys()) - shared
    m_only_a = sum(probs_a[k] for k in only_a)
    m_only_b = sum(probs_b[k] for k in only_b)

    # Only use the exact union DPI formula when both dicts genuinely cover the exact same support
    true_union = (not only_a) and (not only_b)

    kl_ab_shared = sum(probs_a[k] * math.log(probs_a[k] / max(probs_b[k], 1e-15)) for k in shared if probs_a[k] > 0.0)
    kl_ba_shared = sum(probs_b[k] * math.log(probs_b[k] / max(probs_a[k], 1e-15)) for k in shared if probs_b[k] > 0.0)

    if true_union:
        tail_ab = r_a * math.log(r_a / max(r_b, 1e-15)) if r_a > 1e-15 else 0.0
        tail_ba = r_b * math.log(r_b / max(r_a, 1e-15)) if r_b > 1e-15 else 0.0
        kl_ab_lo = max(0.0, kl_ab_shared + tail_ab)
        kl_ba_lo = max(0.0, kl_ba_shared + tail_ba)
    else:
        kl_ab_lo = max(
            0.0,
            kl_ab_shared + _kkt_waterfill_kl_lower([probs_a[k] for k in only_a], r_a, r_b, m_only_b, eff_cap_b),
        )
        kl_ba_lo = max(
            0.0,
            kl_ba_shared + _kkt_waterfill_kl_lower([probs_b[k] for k in only_b], r_b, r_a, m_only_a, eff_cap_a),
        )

    def _js_pair(pa: float, pb: float) -> float:
        m = 0.5 * (pa + pb)
        if m <= 1e-15:
            return 0.0
        t = 0.0
        if pa > 1e-15:
            t += 0.5 * pa * math.log(pa / m)
        if pb > 1e-15:
            t += 0.5 * pb * math.log(pb / m)
        return t

    js_shared = sum(_js_pair(probs_a[k], probs_b[k]) for k in shared)
    if true_union:
        js_lo = max(0.0, min(_LN2, js_shared + _js_pair(r_a, r_b)))
        js_hi = max(js_lo, min(_LN2, js_shared + 0.5 * _LN2 * (r_a + r_b)))
    else:
        # Coarsened DPI lower bound: merge (only_a + r_a) vs (only_b + r_b) into single residual bucket
        js_lo = max(0.0, min(_LN2, js_shared + _js_pair(m_only_a + r_a, m_only_b + r_b)))
        # Tighter guaranteed lower bound: any single unmatched token with p > cap_other has strictly positive JS
        js_unmatched_lo = sum(_js_pair(probs_a[k], min(probs_a[k], eff_cap_b)) for k in only_a if probs_a[k] > eff_cap_b) + sum(
            _js_pair(min(probs_b[k], eff_cap_a), probs_b[k]) for k in only_b if probs_b[k] > eff_cap_a
        )
        js_lo = max(js_lo, min(_LN2, js_shared + js_unmatched_lo))
        js_hi = max(js_lo, min(_LN2, js_shared + 0.5 * _LN2 * (m_only_a + m_only_b + r_a + r_b)))

    tv_shared = 0.5 * sum(abs(probs_a[k] - probs_b[k]) for k in shared)
    m_rem_a = m_only_a + r_a
    m_rem_b = m_only_b + r_b
    tv_lo = max(0.0, min(1.0, tv_shared + 0.5 * abs(m_rem_a - m_rem_b)))
    tv_hi = max(tv_lo, min(1.0, tv_shared + 0.5 * (m_rem_a + m_rem_b)))

    return {
        "kl_ab_lower": round(kl_ab_lo, 6),
        "kl_ba_lower": round(kl_ba_lo, 6),
        "js_lower": round(js_lo, 6),
        "js_upper": round(js_hi, 6),
        "tv_lower": round(tv_lo, 6),
        "tv_upper": round(tv_hi, 6),
        "entropy_a_lower": round(h_a_lo, 6),
        "entropy_a_upper": round(h_a_hi, 6),
        "entropy_b_lower": round(h_b_lo, 6),
        "entropy_b_upper": round(h_b_hi, 6),
        "tail_mass_a": round(r_a, 6),
        "tail_mass_b": round(r_b, 6),
    }
