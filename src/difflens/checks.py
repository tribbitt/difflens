"""Prompt checks, reasoning/tool segmentation, loop detection, triage ranking, and verdict generation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from difflens.schemas import (
    CheckOutcome,
    CheckSpec,
    CoverageSummary,
    DiffLensConfig,
    LayerLensPoint,
    PromptDiffResult,
    PromptIndexRow,
    PromptItem,
    RunBundle,
    SegmentSpan,
    TokenInternals,
)
from difflens.storage import _atomic_write_text

_THINK_RE = re.compile(
    r"<(think|thought|reasoning)>(.*?)(?:</\1>|$)"
    r"|<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)",
    re.DOTALL | re.IGNORECASE,
)
_THINK_TAG_STRIP_RE = re.compile(
    r"</?(?:think|thought|reasoning)>|<\|channel\|>analysis<\|message\|>|<\|end\|>",
    re.IGNORECASE,
)
_TOOL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", re.MULTILINE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

INFLECTION_RULE_VERSION = 2
_MIN_SPLIT_TOTAL_GAP = 0.25
_MIN_SPLIT_SIDE_GAP = 0.10
_LEGACY_INFLECTION_PREFIXES = (
    "Flat L0",
    "Not flat L0",
    "Diverges at L0",
    "Splits at L0",
    "No meaningful split:",
    "No lasting split:",
)
_MISSING_TOKEN_NOTE_RE = re.compile(r" \(Model [AB] has no logit for token ID \d+; it counts as 0\)")


def summarize_inflection(
    points: Sequence[LayerLensPoint],
    *,
    num_layers_a: int | None = None,
    num_layers_b: int | None = None,
    layer_count_mismatch: bool = False,
) -> tuple[int | None, int | None, str]:
    """Compute `(split_layer, largest_step_layer, summary)` from per-layer logit-lens points.

    The split layer is the earliest layer from which Model A favors its token and Model B favors its
    token continuously through the final layer (with at least a 0.25-logit total gap, ignoring
    within-0.1-logit noise near zero). It is None when the models have different layer counts, agree
    at the final layer, or end within 0.25 logit of a tie.
    """
    mismatch = bool(layer_count_mismatch) or (
        num_layers_a is not None and num_layers_b is not None and num_layers_a != num_layers_b
    )
    if mismatch:
        if num_layers_a is not None and num_layers_b is not None:
            return None, None, f"No aligned split: Model A has {num_layers_a} layers and Model B has {num_layers_b} layers"
        return None, None, "No aligned split: models have different layer counts"

    if not points:
        return None, None, ""

    gaps_a = [pt.logit_a_token_b - pt.logit_a_token_a for pt in points]
    gaps_b = [pt.logit_b_token_b - pt.logit_b_token_a for pt in points]
    deltas = [gb - ga for ga, gb in zip(gaps_a, gaps_b)]

    peak_idx = max(range(len(deltas)), key=lambda i: abs(deltas[i]))
    peak = deltas[peak_idx]
    if abs(peak) < 1e-5:
        return None, None, "Identical logits across all layers (Δ=0.00)"

    steps = [deltas[0], *(deltas[i] - deltas[i - 1] for i in range(1, len(deltas)))]
    step_idx = max(range(len(steps)), key=lambda i: abs(steps[i]))
    step_layer = points[step_idx].layer

    last = len(points) - 1
    last_layer = points[last].layer
    end_a, end_b, final = gaps_a[last], gaps_b[last], deltas[last]

    if end_a * end_b >= 0:
        peak_layer = points[peak_idx].layer
        if abs(peak) < _MIN_SPLIT_TOTAL_GAP:
            return (
                None,
                step_layer,
                f"No split: models favor the same token (largest gap {peak:+.2f} logit at L{peak_layer})",
            )
        return (
            None,
            step_layer,
            f"No split: models favor the same token at L{last_layer} "
            f"(gap {final:+.2f} logit, largest step {steps[step_idx]:+.2f} at L{step_layer})",
        )

    if abs(final) < _MIN_SPLIT_TOTAL_GAP:
        return None, step_layer, f"No clear split: final gap is only {final:+.2f} logit at L{last_layer}"

    side_floor_a = min(_MIN_SPLIT_SIDE_GAP, abs(end_a))
    side_floor_b = min(_MIN_SPLIT_SIDE_GAP, abs(end_b))

    def _is_split(ga: float, gb: float, d: float) -> bool:
        if end_a < 0:
            return ga <= -side_floor_a and gb >= side_floor_b and abs(d) >= _MIN_SPLIT_TOTAL_GAP
        return ga >= side_floor_a and gb <= -side_floor_b and abs(d) >= _MIN_SPLIT_TOTAL_GAP

    split = last
    while split > 0 and _is_split(gaps_a[split - 1], gaps_b[split - 1], deltas[split - 1]):
        split -= 1

    split_layer = points[split].layer
    prefix = f"Splits from L{split_layer}" if split == 0 else f"Splits at L{split_layer}"
    details = [f"gap {deltas[split]:+.2f} logit"]
    if split != last:
        details.append(f"{final:+.2f} at L{last_layer}")
    if step_layer != split_layer:
        details.append(f"largest step {steps[step_idx]:+.2f} at L{step_layer}")
    return split_layer, step_layer, f"{prefix} ({', '.join(details)})"


def is_legacy_inflection(
    internals: TokenInternals,
    *,
    layer_count_mismatch: bool = False,
) -> bool:
    """Return True when `internals` carries an inflection computed by an older rule version."""
    if internals.inflection_rule_version == INFLECTION_RULE_VERSION:
        return False
    if not internals.lens_available or not internals.delta_logit_lens:
        return False
    if internals.inflection_rule_version is not None:
        return True
    if internals.inflection_summary.startswith(_LEGACY_INFLECTION_PREFIXES):
        return True
    if layer_count_mismatch and internals.inflection_layer is not None:
        return True
    return False


def normalize_token_internals_inflection(
    internals: TokenInternals,
    *,
    num_layers_a: int | None = None,
    num_layers_b: int | None = None,
) -> tuple[int | None, int | None, str]:
    """Return `(inflection_layer, largest_step_layer, summary)`, upgrading legacy runs via `summarize_inflection`."""
    eff_a = internals.num_layers_a if internals.num_layers_a is not None else num_layers_a
    eff_b = internals.num_layers_b if internals.num_layers_b is not None else num_layers_b
    mismatch = bool(internals.layer_count_mismatch) or (eff_a is not None and eff_b is not None and eff_a != eff_b)
    if not is_legacy_inflection(internals, layer_count_mismatch=mismatch):
        return internals.inflection_layer, internals.largest_step_layer, internals.inflection_summary

    missing_notes = _MISSING_TOKEN_NOTE_RE.findall(internals.inflection_summary)
    split, step_layer, summary = summarize_inflection(
        internals.delta_logit_lens,
        num_layers_a=eff_a,
        num_layers_b=eff_b,
        layer_count_mismatch=mismatch,
    )
    if summary and missing_notes:
        summary += "".join(missing_notes)
    return split, step_layer, summary


def normalize_bundle_inflection(bundle: RunBundle) -> RunBundle:
    """Upgrade legacy `TokenInternals` inflection fields on load so GUI, CLI, and old runs agree."""
    preflight_a = bundle.preflight.model_a.num_hidden_layers if (bundle.preflight and bundle.preflight.model_a) else None
    preflight_b = bundle.preflight.model_b.num_hidden_layers if (bundle.preflight and bundle.preflight.model_b) else None
    for prompt in bundle.prompts:
        for ti in prompt.internals.values():
            eff_a = ti.num_layers_a if ti.num_layers_a is not None else preflight_a
            eff_b = ti.num_layers_b if ti.num_layers_b is not None else preflight_b
            mismatch = bool(ti.layer_count_mismatch) or (eff_a is not None and eff_b is not None and eff_a != eff_b)
            if not is_legacy_inflection(ti, layer_count_mismatch=mismatch):
                continue
            if ti._legacy_inflection is None:
                ti._legacy_inflection = {
                    "num_layers_a": ti.num_layers_a,
                    "num_layers_b": ti.num_layers_b,
                    "layer_count_mismatch": ti.layer_count_mismatch,
                    "inflection_layer": ti.inflection_layer,
                    "largest_step_layer": ti.largest_step_layer,
                    "inflection_summary": ti.inflection_summary,
                    "inflection_rule_version": ti.inflection_rule_version,
                }
            if ti.num_layers_a is None and eff_a is not None:
                ti.num_layers_a = eff_a
            if ti.num_layers_b is None and eff_b is not None:
                ti.num_layers_b = eff_b
            if mismatch:
                ti.layer_count_mismatch = True
            split, step_layer, summary = normalize_token_internals_inflection(ti, num_layers_a=eff_a, num_layers_b=eff_b)
            ti.inflection_layer = split
            ti.largest_step_layer = step_layer
            ti.inflection_summary = summary
            ti.inflection_rule_version = INFLECTION_RULE_VERSION
    return bundle


def bundle_dump_preserving_legacy(bundle: RunBundle) -> dict[str, Any]:
    """Dump a RunBundle for persistence without writing back in-memory legacy inflection upgrades."""
    data = bundle.model_dump(mode="json")
    raw_prompts = data.get("prompts")
    if isinstance(raw_prompts, list):
        for prompt, p_dict in zip(bundle.prompts, raw_prompts):
            raw_internals = p_dict.get("internals") if isinstance(p_dict, dict) else None
            if not isinstance(raw_internals, dict):
                continue
            for tref, ti in prompt.internals.items():
                if ti._legacy_inflection is not None and tref in raw_internals and isinstance(raw_internals[tref], dict):
                    raw_internals[tref].update(ti._legacy_inflection)
    return data


def detect_loop(
    text: str,
    min_phrase_chars: int = 24,
    min_repeats: int = 4,
    *,
    hit_token_limit: bool = False,
) -> bool:
    """Detect degenerate repetitive generation loops.

    For answers that stopped normally (EOS or unknown stop reason), only conservative long-suffix
    and repeated-line checks run so intentional repetition never causes false regressions.
    Short-phrase word loops and spaceless CJK/emoji tail loops run only when `hit_token_limit=True`
    (the generation hit `max_tokens` without stopping).
    """
    if not text:
        return False

    tail = text[-min(len(text), 1200) :]
    n = len(tail)

    # 1. Exact character-level repeated suffix at the tail (>= 96 chars by default)
    has_md_table = bool(_MD_TABLE_SEP_RE.search(tail))
    if n >= min_phrase_chars * min_repeats:
        for period in range(min_phrase_chars, min(220, n // min_repeats) + 1):
            unit = tail[n - period :]
            if not unit.strip():
                continue
            repeats = 1
            pos = n - 2 * period
            while pos >= 0 and tail[pos : pos + period] == unit:
                repeats += 1
                pos -= period
            if repeats >= min_repeats:
                return True

        # 2. Repeated identical non-empty lines at the tail (excluding markdown table rows)
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if len(lines) >= 6:
            last = lines[-1]
            if (
                len(last) >= 8
                and sum(ch.isalpha() for ch in last) >= 2
                and not (has_md_table and "|" in last)
                and sum(1 for ln in lines[-6:] if ln == last) >= 5
            ):
                return True

    if not hit_token_limit:
        return False

    # 3. Word-level tail loop for short/mid-phrase max_tokens truncations
    words = re.findall(r"\S+", tail)
    n_words = len(words)
    if n_words >= 10:
        max_size = min(16, n_words // 3)
        for size in range(1, max_size + 1):
            run = 0
            while run + size < n_words and words[n_words - 1 - run] == words[n_words - 1 - run - size]:
                run += 1
            covered = run + size
            if run == 0:
                continue
            # Require strong consecutive repetition so emphasis ("no no no") and 2-3x refrains never fire:
            # - 1 word: >= 10 consecutive repeats
            # - 2-3 words: >= 12 words (>= 6 or >= 4 repeats)
            # - 4+ words: >= 4 repeats, or >= 3 repeats covering at least half the tail
            if size == 1:
                if covered < 10:
                    continue
            elif size in (2, 3):
                if covered < 12:
                    continue
            else:
                if covered < 3 * size:
                    continue
                if covered < 4 * size and covered < n_words * 0.5:
                    continue

            unit = " ".join(words[n_words - covered : n_words - covered + size])
            # Ignore purely numeric/symbolic repeats (zero matrices, table borders, nested braces)
            if sum(ch.isalpha() for ch in unit) < 2:
                continue
            if has_md_table and "|" in unit:
                continue
            covered_chars = sum(len(w) for w in words[n_words - covered :]) + (covered - 1)
            if covered_chars < 40:
                continue
            return True

    # 4. Short character-level tail loop for spaceless scripts (CJK) and emoji under max_tokens
    stripped = tail.rstrip()
    m = len(stripped)
    max_short_period = min(min_phrase_chars - 1, m // 4)
    for period in range(1, max_short_period + 1):
        unit = stripped[m - period :]
        if not unit.strip() or (has_md_table and "|" in unit):
            continue
        repeats = 1
        pos = m - 2 * period
        while pos >= 0 and stripped[pos : pos + period] == unit:
            repeats += 1
            pos -= period
        covered = repeats * period
        if period == 1:
            if repeats >= 20:
                return True
        elif period <= 3:
            if repeats >= 6 and covered >= 24:
                return True
        else:
            if repeats >= 5 and covered >= 25:
                return True

    return False


def segment_completion(text: str) -> list[SegmentSpan]:
    """Segment completion into `<think>`, `<tool_call>`, and `answer` spans.

    Also handles DeepSeek-R1 style completions where `<think>` is in the prompt
    template so the completion begins with reasoning text followed by `</think>`.
    """
    if not text:
        return []

    tagged: list[tuple[int, int, str]] = []
    think_matches = list(_THINK_RE.finditer(text))
    close_match = re.search(r"</(?:think|thought|reasoning)>", text, re.IGNORECASE)
    first_open = think_matches[0].start() if think_matches else len(text)
    # Handle R1-style leading reasoning ending in `</think>` even if another `<think>` appears later
    if close_match is not None and close_match.start() < first_open:
        tagged.append((0, close_match.end(), "think"))
    for m in think_matches:
        tagged.append((m.start(), m.end(), "think"))

    for m in _TOOL_RE.finditer(text):
        tagged.append((m.start(), m.end(), "tool"))

    if not tagged:
        return [SegmentSpan(kind="answer", text=text, start_char=0, end_char=len(text))]

    tagged.sort(key=lambda x: x[0])
    spans: list[SegmentSpan] = []
    cursor = 0
    for start, end, kind in tagged:
        if start < cursor:
            continue
        if start > cursor:
            mid = text[cursor:start]
            if mid:
                spans.append(SegmentSpan(kind="answer", text=mid, start_char=cursor, end_char=start))
        spans.append(SegmentSpan(kind=kind, text=text[start:end], start_char=start, end_char=end))  # type: ignore[arg-type]
        cursor = end

    if cursor < len(text):
        rest = text[cursor:]
        if rest:
            spans.append(SegmentSpan(kind="answer", text=rest, start_char=cursor, end_char=len(text)))
    return spans


def extract_answer_text(text: str) -> str:
    """Return text excluding `<think>...</think>` (and `<thought>`/`<reasoning>`/Harmony analysis) blocks.

    If the output consists solely of thinking (e.g. truncated mid-`<think>` with no
    answer after `</think>`), returns an empty string so answer checks do not falsely pass.
    """
    spans = segment_completion(text)
    if not spans:
        return ""
    has_think = any(s.kind == "think" for s in spans)
    answer_parts = [s.text for s in spans if s.kind != "think"]
    joined = "".join(answer_parts).strip()
    if has_think:
        return joined
    return joined if joined else text.strip()


def extract_think_text(text: str) -> str:
    """Return concatenated reasoning/think block text with wrapper tags stripped (empty string if none)."""
    spans = segment_completion(text)
    parts = [_THINK_TAG_STRIP_RE.sub("", s.text).strip() for s in spans if s.kind == "think"]
    return "\n".join(p for p in parts if p).strip()


def _try_parse_json(text: str) -> tuple[bool, str]:
    candidate = extract_answer_text(text).strip()
    # Strip markdown fenced json block if present
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            candidate = "\n".join(lines[1:-1]).strip()
    try:
        json.loads(candidate)
        return True, "valid JSON"
    except Exception as exc:
        return False, f"invalid JSON: {exc}"


def _first_set(*values: str | int | None) -> str | int | None:
    """Return the first value that is not None or an empty string (`0` counts as set)."""
    return next((v for v in values if v is not None and v != ""), None)


def _first_set_str(*values: str | int | None) -> str:
    value = _first_set(*values)
    return "" if value is None else str(value)


def evaluate_check(spec: CheckSpec, text: str, stop_reason: str = "unknown") -> CheckOutcome:
    """Evaluate a single declarative check on a model output.

    A check that cannot run (for example an invalid regex) gives a failed outcome with `error=True`,
    so one bad check never stops the run.
    """
    try:
        return _evaluate_check(spec, text, stop_reason)
    except Exception as exc:
        return CheckOutcome(
            name=spec.name or spec.type,
            passed=False,
            detail=f"invalid {spec.type} check: {exc}",
            error=True,
        )


def _evaluate_check(spec: CheckSpec, text: str, stop_reason: str) -> CheckOutcome:
    name = spec.name or spec.type
    answer = extract_answer_text(text)

    if spec.type == "json":
        ok, detail = _try_parse_json(text)
        return CheckOutcome(name=name, passed=ok, detail=detail)

    if spec.type == "regex":
        flags = 0 if spec.case_sensitive else re.IGNORECASE
        pat = _first_set_str(spec.pattern, spec.value)
        matched = bool(re.search(pat, answer, flags=flags))
        return CheckOutcome(name=name, passed=matched, detail=f"regex `{pat}` {'matched' if matched else 'not matched'}")

    if spec.type == "contains":
        needle = _first_set_str(spec.value, spec.pattern)
        haystack = answer if spec.case_sensitive else answer.lower()
        target = needle if spec.case_sensitive else needle.lower()
        ok = target in haystack
        return CheckOutcome(name=name, passed=ok, detail=f"{'found' if ok else 'missing'} `{needle}`")

    if spec.type == "not_contains":
        needle = _first_set_str(spec.value, spec.pattern)
        haystack = answer if spec.case_sensitive else answer.lower()
        target = needle if spec.case_sensitive else needle.lower()
        ok = target not in haystack
        return CheckOutcome(name=name, passed=ok, detail=f"{'absent' if ok else 'found disallowed'} `{needle}`")

    if spec.type == "stop_reason":
        disallowed = set(spec.disallow or ["max_tokens", "loop"])
        ok = stop_reason not in disallowed
        return CheckOutcome(name=name, passed=ok, detail=f"stop_reason={stop_reason}")

    if spec.type == "max_length":
        limit = int(500 if (value := _first_set(spec.value)) is None else value)
        ok = len(answer) <= limit
        return CheckOutcome(name=name, passed=ok, detail=f"len={len(answer)} <= {limit}")

    if spec.type == "min_length":
        limit = int(1 if (value := _first_set(spec.value)) is None else value)
        ok = len(answer) >= limit
        return CheckOutcome(name=name, passed=ok, detail=f"len={len(answer)} >= {limit}")

    if spec.type == "exact_match":
        expected = _first_set_str(spec.value)
        ok = answer.strip() == expected.strip() if spec.case_sensitive else answer.strip().lower() == expected.strip().lower()
        return CheckOutcome(name=name, passed=ok, detail=f"expected `{expected}`")

    return CheckOutcome(name=name, passed=True, detail="unknown check skipped")


def evaluate_checks(
    specs: list[CheckSpec],
    text: str,
    stop_reason: str = "unknown",
) -> tuple[list[CheckOutcome], bool | None]:
    if not specs:
        return [], None
    outcomes = [evaluate_check(s, text, stop_reason) for s in specs]
    return outcomes, all(o.passed for o in outcomes)


def compute_check_delta(
    passed_a: bool | None,
    passed_b: bool | None,
) -> str:
    if passed_a is None or passed_b is None:
        return "none"
    if passed_a and not passed_b:
        return "pass->fail"
    if not passed_a and passed_b:
        return "fail->pass"
    if passed_a and passed_b:
        return "pass->pass"
    return "fail->fail"


_LN2 = math.log(2.0)


def compute_triage_rank(item: PromptDiffResult) -> tuple[int, float, float]:
    """Compute unsaturated lexicographic `(triage_tier, triage_magnitude, triage_score)`.

    Tiers (strictly ordered; higher = investigate first):
      6: Non-finite (NaN/Inf) logits
      5: Prompt execution error
      4: Guard check regression (pass->fail)
      3: Non-guard check regression (pass->fail)
      2: Stop-reason degradation (eos -> max_tokens or loop) on ANY tag
      1: Check improvement (fail->pass)
      0: Clean / shifted prompt

    Within each tier, `triage_magnitude` is an unbounded composite signal (normalized JS,
    excess log-KL, length-fair confident flips, |ΔH|, cross-NLL surprise, or lexical divergence)
    mapped monotonically via `499 * S / (S + 10)` so rankings never saturate at flat caps.
    """
    if item.has_non_finite_logits:
        tier = 6
    elif item.error is not None:
        tier = 5
    elif item.check_delta == "pass->fail" and item.tag == "guard":
        tier = 4
    elif item.check_delta == "pass->fail":
        tier = 3
    elif item.stop_reason_b in {"max_tokens", "loop"} and item.stop_reason_a == "eos":
        tier = 2
    elif item.check_delta == "fail->pass":
        tier = 1
    else:
        tier = 0

    mag = 0.0
    if item.tag == "guard":
        mag += 1.5
    elif item.tag == "target":
        mag += 0.5

    if item.lockstep_source != "none" and item.lockstep_tokens:
        finite_toks = [t for t in item.lockstep_tokens if not t.is_non_finite]
        n_tok = max(1, len(finite_toks))
        mean_js = item.mean_js if math.isfinite(item.mean_js) else 0.0
        max_kl = item.max_kl if math.isfinite(item.max_kl) else 0.0
        mean_dh = abs(item.mean_delta_h) if math.isfinite(item.mean_delta_h) else 0.0
        mag += (mean_js / _LN2) * 8.0
        mag += math.log1p(max(0.0, max_kl)) * 2.5
        mag += (item.confident_flips / math.sqrt(n_tok)) * 6.0 + item.confident_flips * 0.6
        mag += mean_dh * 2.0
        if item.delta_nll_a_on_b is not None and math.isfinite(item.delta_nll_a_on_b):
            mag += abs(item.delta_nll_a_on_b) * 1.5
    else:
        cal = item.calibrated_divergence if math.isfinite(item.calibrated_divergence) else 0.0
        mag += max(0.0, cal) * 2.0
        mag += item.confident_flips * 2.0
        if math.isfinite(item.max_kl) and item.max_kl > 0:
            mag += math.log1p(item.max_kl) * 2.0

    # Extra penalty inside tier when both loop/truncation and another issue coincide
    if item.stop_reason_b in {"max_tokens", "loop"} and item.stop_reason_a == "eos" and tier > 2:
        mag += 5.0

    score = tier * 500.0 + 499.0 * (mag / (mag + 10.0)) if mag > 0 else tier * 500.0
    return tier, round(mag, 4), round(score, 3)


def compute_triage_score(item: PromptDiffResult) -> float:
    """Compute monotone unsaturated triage score and populate `triage_tier` / `triage_magnitude`."""
    tier, mag, score = compute_triage_rank(item)
    item.triage_tier = tier
    item.triage_magnitude = mag
    return score


def _word_overlap(text_a: str, text_b: str) -> float:
    words_a = _WORD_RE.findall((text_a or "").lower())
    words_b = _WORD_RE.findall((text_b or "").lower())
    if not words_a and not words_b:
        return 1.0
    if not words_a or not words_b:
        return 0.0
    set_a, set_b = set(words_a), set(words_b)
    return round(len(set_a & set_b) / max(1, len(set_a | set_b)), 4)


def _prompt_status_key(p: PromptDiffResult) -> str:
    if p.error is not None or p.has_non_finite_logits:
        return "unreliable"
    if p.mean_kl is not None and not math.isfinite(p.mean_kl):
        return "unreliable"
    if p.check_delta == "pass->fail":
        return "broke"
    if p.check_delta == "fail->pass":
        return "fixed"
    if p.check_delta == "fail->fail":
        return "both_failed"
    if " ".join((p.text_a or "").split()) != " ".join((p.text_b or "").split()):
        return "changed"
    return "same"


def build_prompt_index_row(item: PromptDiffResult, *, shard_file: str | None = None) -> PromptIndexRow:
    """Build a compact v2 manifest `PromptIndexRow` satisfying the full GUI contract without token arrays."""
    norm_a = " ".join((item.text_a or "").split())
    norm_b = " ".join((item.text_b or "").split())
    text_identical = (item.text_a or "") == (item.text_b or "")
    text_equal = norm_a == norm_b
    title = (item.prompt_text or "").strip().splitlines()[0][:100] if (item.prompt_text or "").strip() else item.prompt_id

    think_a = item.think_tokens_a
    if not think_a and item.segments_a:
        think_a = sum(
            (s.token_end - s.token_start)
            if (s.token_start is not None and s.token_end is not None)
            else len(_WORD_RE.findall(s.text))
            for s in item.segments_a
            if s.kind == "think"
        )
    think_b = item.think_tokens_b
    if not think_b and item.segments_b:
        think_b = sum(
            (s.token_end - s.token_start)
            if (s.token_start is not None and s.token_end is not None)
            else len(_WORD_RE.findall(s.text))
            for s in item.segments_b
            if s.kind == "think"
        )

    mean_kl_ab = item.mean_kl_ab if item.mean_kl_ab is not None else item.mean_kl
    top1_flips = item.top1_flips if item.top1_flips is not None else item.rank1_flips
    check_specs = list(item.original_prompt.checks) if item.original_prompt is not None else []
    primary_toks = item.tokens_for_side(item.lockstep_source) if item.lockstep_source in {"a", "b"} else item.lockstep_tokens
    scored_tokens = sum(1 for t in primary_toks if not t.is_non_finite and math.isfinite(t.kl))
    rendered_match: bool | None = (
        None if (item.rendered_prompt_a is None or item.rendered_prompt_b is None) else bool(item.rendered_prompt_match)
    )

    return PromptIndexRow(
        prompt_id=item.prompt_id,
        title=title,
        prompt_text=item.prompt_text,
        tag=item.tag,
        category=item.category,
        status=_prompt_status_key(item),  # type: ignore[arg-type]
        text_equal=text_equal,
        text_identical=text_identical,
        word_overlap=_word_overlap(item.text_a, item.text_b),
        checks_a=list(item.checks_a),
        checks_b=list(item.checks_b),
        check_specs=check_specs,
        passed_a=item.passed_a,
        passed_b=item.passed_b,
        check_delta=item.check_delta,
        pass_count_a=item.pass_count_a,
        pass_count_b=item.pass_count_b,
        k_samples=item.k_samples,
        sample_caution=item.sample_caution,
        non_finite_side=item.non_finite_side,
        lockstep_source=item.lockstep_source,
        rendered_prompt_match=rendered_match,
        scored_tokens=scored_tokens,
        error=item.error,
        triage_tier=item.triage_tier,
        triage_magnitude=item.triage_magnitude,
        triage_score=item.triage_score,
        mean_kl=round(item.mean_kl, 6) if math.isfinite(item.mean_kl) else 0.0,
        mean_kl_ab=round(mean_kl_ab, 6) if math.isfinite(mean_kl_ab) else 0.0,
        mean_kl_ba=round(item.mean_kl_ba, 6) if math.isfinite(item.mean_kl_ba) else 0.0,
        mean_js=round(item.mean_js, 6) if math.isfinite(item.mean_js) else 0.0,
        max_kl=round(item.max_kl, 6) if math.isfinite(item.max_kl) else 0.0,
        max_kl_ab=round(item.max_kl, 6) if math.isfinite(item.max_kl) else 0.0,
        mean_delta_h=round(item.mean_delta_h, 6) if math.isfinite(item.mean_delta_h) else 0.0,
        confident_flips=item.confident_flips,
        top1_flips=top1_flips,
        token_count_a=item.token_count_a,
        token_count_b=item.token_count_b,
        think_tokens_a=think_a,
        think_tokens_b=think_b,
        stop_reason_a=item.stop_reason_a,
        stop_reason_b=item.stop_reason_b,
        has_non_finite_logits=item.has_non_finite_logits,
        cached_internals_count=len(item.internals),
        shard_file=shard_file,
    )


def summarize_coverage_and_verdict(
    prompts: list[PromptDiffResult],
    suite_source: str = "smoke_pack",
) -> tuple[CoverageSummary, str]:
    """Compute honest coverage summary and plain-English verdict sentence."""
    total = len(prompts)
    guard_n = sum(1 for p in prompts if p.tag == "guard")
    target_n = sum(1 for p in prompts if p.tag == "target")
    neutral_n = total - guard_n - target_n
    regs = [p for p in prompts if p.check_delta == "pass->fail"]
    guard_regs = [p for p in regs if p.tag == "guard"]
    target_imps = [p for p in prompts if p.tag == "target" and p.check_delta == "fail->pass"]
    trunc_a = sum(1 for p in prompts if p.stop_reason_a == "max_tokens")
    trunc_b = sum(1 for p in prompts if p.stop_reason_b == "max_tokens")
    loops_a = sum(1 for p in prompts if p.stop_reason_a == "loop")
    loops_b = sum(1 for p in prompts if p.stop_reason_b == "loop")
    non_finite_n = sum(1 for p in prompts if p.has_non_finite_logits)
    failed = [p for p in prompts if p.error is not None]
    evaluated = total - len(failed)

    untested = (
        f"Evaluated {evaluated} prompt(s) from {suite_source} "
        f"({guard_n - sum(p.tag == 'guard' for p in failed)} guard, "
        f"{target_n - sum(p.tag == 'target' for p in failed)} target). "
        "Long-context, multi-turn, and out-of-suite behaviors are not covered."
    )
    coverage = CoverageSummary(
        total_prompts=total,
        guard_prompts=guard_n,
        target_prompts=target_n,
        neutral_prompts=neutral_n,
        regressions_total=len(regs),
        guard_regressions=len(guard_regs),
        target_improvements=len(target_imps),
        truncations_a=trunc_a,
        truncations_b=trunc_b,
        loops_a=loops_a,
        loops_b=loops_b,
        non_finite_prompts=non_finite_n,
        failed_prompts=len(failed),
        suite_source=suite_source,
        untested_note=untested,
    )

    parts: list[str] = []
    if failed:
        ids = ", ".join(p.prompt_id for p in failed[:3]) + (", ..." if len(failed) > 3 else "")
        parts.append(f"WARNING: {len(failed)} of {total} prompt(s) could not run ({ids}).")
    invalid_checks = sorted({c.name for p in prompts for c in (*p.checks_a, *p.checks_b) if c.error})
    if invalid_checks:
        parts.append(f"WARNING: {len(invalid_checks)} check(s) are invalid ({', '.join(invalid_checks[:3])}).")
    if non_finite_n:
        parts.append(f"WARNING: {non_finite_n} prompt(s) produced non-finite (NaN/Inf) logits.")
    if regs:
        cat_counts: dict[str, int] = {}
        for r in regs:
            key = f"{r.tag}:{r.category}" if r.category else r.tag
            cat_counts[key] = cat_counts.get(key, 0) + 1
        top_cats = ", ".join(f"{cnt} in {cat}" for cat, cnt in sorted(cat_counts.items(), key=lambda kv: -kv[1])[:3])
        parts.append(f"{len(regs)} of {evaluated} prompts regressed (pass->fail), {top_cats}.")
    else:
        parts.append(f"0 check regressions across {evaluated} evaluated prompts.")

    if trunc_b > trunc_a:
        parts.append(f"Model B hit max_tokens on {trunc_b} prompt(s) (vs {trunc_a} in A).")
    if loops_b > loops_a:
        parts.append(f"Model B entered repetition loops on {loops_b} prompt(s).")
    if target_imps:
        parts.append(f"{len(target_imps)} target prompt(s) improved (fail->pass).")

    high_flip_guards = [p for p in prompts if p.tag == "guard" and p.confident_flips >= 3 and p.check_delta != "pass->fail"]
    if high_flip_guards and not regs:
        parts.append(f"{len(high_flip_guards)} guard prompt(s) showed 3+ confident token flips.")

    return coverage, " ".join(parts)


# ---------------------------------------------------------------------------
# Suite / difflens.yaml loader and pinner
# ---------------------------------------------------------------------------


def load_config(config_path: Path) -> DiffLensConfig:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return DiffLensConfig.model_validate(data)


def load_prompts_from_jsonl(jsonl_path: Path, named_checks: dict[str, CheckSpec] | None = None) -> list[PromptItem]:
    items: list[PromptItem] = []
    named = named_checks or {}
    # Split on "\n" only: `splitlines()` also splits on U+2028, U+2029, and U+0085, which JSON strings may contain.
    for idx, line in enumerate(jsonl_path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{jsonl_path}' at line {idx} (column {exc.colno}): {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {idx} of {jsonl_path} is not a JSON object.")
        pid = str(row.get("id") or f"p{idx}")
        tag = row.get("tag", "guard")
        if tag not in {"target", "guard", "neutral"}:
            tag = "guard"
        raw_checks = row.get("checks") or ([] if "check" not in row else [row["check"]])
        checks: list[CheckSpec] = []
        for c in raw_checks:
            if isinstance(c, str):
                if c in named:
                    checks.append(named[c])
                elif c == "json":
                    checks.append(CheckSpec(type="json", name="json_valid"))
                elif c == "no_loop":
                    checks.append(CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="no_loop"))
                else:
                    raise ValueError(
                        f"Unknown check name '{c}' in prompt '{pid}' ({jsonl_path}). "
                        f"Define it under `checks:` in your difflens.yaml or use an inline check dict."
                    )
            elif isinstance(c, dict):
                checks.append(CheckSpec.model_validate(c))
        items.append(
            PromptItem(
                id=pid,
                prompt=row.get("prompt"),
                messages=row.get("messages"),
                tag=tag,
                category=row.get("category"),
                checks=checks,
                metadata=row.get("metadata", {}),
            )
        )
    return items


def load_suite(path: str | Path | None) -> tuple[list[PromptItem], DiffLensConfig | None, str]:
    """Load prompts from a YAML config, JSONL file, or fall back to built-in Smoke Pack."""
    from difflens.smoke_pack import get_smoke_pack

    if path is None:
        return get_smoke_pack(), None, "smoke_pack"

    p = Path(path).expanduser().resolve()
    if p.suffix in {".yaml", ".yml"}:
        cfg = load_config(p)
        if cfg.suite:
            suite_path = (p.parent / cfg.suite).resolve()
            prompts = load_prompts_from_jsonl(suite_path, cfg.checks)
            return prompts, cfg, str(suite_path)
        return get_smoke_pack(), cfg, f"{p.name} (smoke_pack)"

    if p.suffix == ".jsonl":
        return load_prompts_from_jsonl(p), None, str(p)

    if p.suffix == ".json":
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{p}' at line {exc.lineno} (column {exc.colno}): {exc.msg}") from exc
        rows = raw if isinstance(raw, list) else raw.get("prompts", [])
        items = [PromptItem.model_validate(r) for r in rows]
        return items, None, str(p)

    raise ValueError(f"Unsupported suite file format: {p}")


def pin_prompt_to_suite(
    suite_path: Path,
    prompt_item: PromptItem,
) -> Path:
    """Append a pinned prompt to a JSONL suite (or difflens.yaml's referenced suite)."""
    suite_path = suite_path.expanduser()
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    target_jsonl = suite_path
    if suite_path.suffix in {".yaml", ".yml"}:
        if suite_path.exists():
            cfg = load_config(suite_path)
            if not cfg.suite:
                cfg.suite = "difflens_suite.jsonl"
                dumped = cfg.model_dump(exclude_none=True)
                if not dumped.get("measures"):
                    dumped.pop("measures", None)
                suite_path.write_text(
                    yaml.safe_dump(dumped, sort_keys=False),
                    encoding="utf-8",
                )
            target_jsonl = (suite_path.parent / cfg.suite).resolve()
        else:
            target_jsonl = (suite_path.parent / "difflens_suite.jsonl").resolve()
            cfg = DiffLensConfig(suite=target_jsonl.name)
            dumped = cfg.model_dump(exclude_none=True)
            dumped.pop("measures", None)
            suite_path.write_text(yaml.safe_dump(dumped, sort_keys=False), encoding="utf-8")

    target_jsonl.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "id": prompt_item.id,
        "tag": prompt_item.tag,
    }
    if prompt_item.category:
        record["category"] = prompt_item.category
    if prompt_item.prompt is not None:
        record["prompt"] = prompt_item.prompt
    if prompt_item.messages is not None:
        record["messages"] = prompt_item.messages
    if prompt_item.checks:
        record["checks"] = [c.model_dump(exclude_none=True) for c in prompt_item.checks]
    if prompt_item.metadata:
        record["metadata"] = prompt_item.metadata

    # Update an entry with the same prompt_id in place, else add the record on its own line.
    # The whole file is written each time, so a last line without a newline cannot join the new record.
    new_line = json.dumps(record, ensure_ascii=False)
    lines: list[str] = []
    replaced = False
    if target_jsonl.is_file():
        existing = target_jsonl.read_text(encoding="utf-8").rstrip()
        for raw_ln in existing.split("\n") if existing else []:
            try:
                parsed = json.loads(raw_ln)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and str(parsed.get("id")) == str(prompt_item.id):
                lines.append(new_line)
                replaced = True
            else:
                lines.append(raw_ln)
    else:
        target_jsonl.touch()

    if not replaced:
        lines.append(new_line)
    _atomic_write_text(target_jsonl.resolve(), "\n".join(lines) + "\n")
    return target_jsonl
