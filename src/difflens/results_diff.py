"""Zero-GPU results diffing from saved JSONL evals and rollout outputs."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

from difflens.checks import (
    build_prompt_index_row,
    compute_check_delta,
    compute_triage_score,
    detect_loop,
    evaluate_checks,
    load_suite,
    segment_completion,
    summarize_coverage_and_verdict,
)
from difflens.forensics import compute_run_summary
from difflens.measures import (
    apply_fdr_to_measures,
    apply_measures_to_bundle,
    compare_measure_values,
    recompute_measure_summary,
    resolve_run_measures,
)
from difflens.schemas import (
    CheckOutcome,
    DiffLensConfig,
    EstimationMeta,
    Measure,
    MeasureValue,
    ModelRef,
    PromptDiffResult,
    PromptItem,
    RolloutSample,
    RunBundle,
    RunProgress,
    SamplingConfig,
    ThresholdConfig,
    UnmatchedPrompt,
    utcnow_iso,
)
from difflens.specs import compute_run_fingerprint

StopReason = Literal["eos", "max_tokens", "loop", "unknown"]

_MAX_UNMATCHED_PER_SIDE = 200
_MAX_UNMATCHED_PROMPT_CHARS = 500
_MAX_UNMATCHED_ANSWER_CHARS = 1000

_ID_KEYS = ("id", "prompt_id", "task_id", "doc_id", "index")
_PROMPT_KEYS = ("prompt", "input", "question")
_OUTPUT_KEYS = ("output", "response", "completion", "prediction", "text", "generation")
_SAMPLE_LIST_KEYS = ("samples", "generations")
_PASS_KEYS_STRICT = ("passed", "correct", "is_correct", "exact_match")
_PASS_KEYS = (*_PASS_KEYS_STRICT, "score")
_STOP_KEYS = ("stop_reason", "finish_reason")
_NON_SCORE_NUMERIC_KEYS = frozenset(
    {
        "id",
        "prompt_id",
        "task_id",
        "doc_id",
        "index",
        "token_count",
        "completion_tokens",
        "output_tokens",
        "k_samples",
        "k",
        "n_samples",
        "pass_count",
        "sample_idx",
    }
)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[bool, Any]:
    for k in keys:
        if k in row and row[k] is not None:
            return True, row[k]
    return False, None


def _normalize_stop_reason(raw: Any) -> StopReason:
    if raw is None:
        return "unknown"
    s = str(raw).strip().lower()
    if s in {"eos", "stop", "end_turn", "stop_sequence", "eot", "completed"}:
        return "eos"
    if s in {"max_tokens", "length", "max_length", "truncated", "token_limit"}:
        return "max_tokens"
    if s in {"loop", "repetition", "repeat_loop"}:
        return "loop"
    return "unknown"


def _normalize_passed(val: Any) -> bool | None:
    """Normalize strictly binary pass/fail indicators without binarizing continuous scores.

    Continuous floats (e.g. rubric score `0.73`, reward `3.8`, EQ-Bench `72.4`) return `None`
    and are instead imported as numeric `Measure` metrics so precision is never destroyed.
    """
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        if f == 1.0:
            return True
        if f == 0.0:
            return False
        return None
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "1", "1.0", "yes", "pass", "passed"}:
            return True
        if low in {"false", "0", "0.0", "no", "fail", "failed"}:
            return False
        return None
    return None


def _extract_numeric_scores(row: dict[str, Any]) -> tuple[dict[str, float], set[str]]:
    """Extract all numeric score fields from a raw JSONL row.

    Returns `(scores_by_name, explicit_scores_dict_names)` where `explicit_scores_dict_names`
    tracks keys explicitly supplied under `row["scores"]` (e.g. from importers).
    """
    out: dict[str, float] = {}
    explicit: set[str] = set()
    nested = row.get("scores")
    if isinstance(nested, dict):
        for k, v in nested.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                f = float(v)
                if f == f and abs(f) < float("inf"):
                    name = str(k).strip()
                    if name:
                        out[name] = f
                        explicit.add(name)
    for k, v in row.items():
        if k in _NON_SCORE_NUMERIC_KEYS or k in _PASS_KEYS_STRICT or k in out:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            f = float(v)
            if f == f and abs(f) < float("inf"):
                out[str(k)] = f
    return out, explicit


def _score_column_is_binary(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> bool:
    """Return True only if every numeric `score` value across both files is strictly 0 or 1."""
    saw_score = False
    for rows in (rows_a, rows_b):
        for r in rows:
            raw = r.get("raw") or {}
            if "score" in raw and raw["score"] is not None:
                val = raw["score"]
                if isinstance(val, bool):
                    saw_score = True
                    continue
                if isinstance(val, (int, float)):
                    f = float(val)
                    saw_score = True
                    if f not in (0.0, 1.0):
                        return False
                elif isinstance(val, str):
                    low = val.strip().lower()
                    if low not in {"true", "1", "1.0", "false", "0", "0.0", "yes", "no", "pass", "passed", "fail", "failed"}:
                        return False
                    saw_score = True
            for s in r.get("samples") or []:
                s_score = s.get("raw_score")
                if s_score is not None and not isinstance(s_score, bool) and isinstance(s_score, (int, float)):
                    saw_score = True
                    if float(s_score) not in (0.0, 1.0):
                        return False
    return saw_score


def _format_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for m in messages:
        if isinstance(m, dict):
            parts.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
        else:
            parts.append(str(m))
    return "\n".join(parts)


def _normalize_sample_entry(entry: Any) -> dict[str, Any]:
    if isinstance(entry, str):
        return {"output": entry, "passed": None, "passed_from_score": False, "raw_score": None, "stop_reason": "unknown"}
    if isinstance(entry, dict):
        has_out, out_val = _first_present(entry, _OUTPUT_KEYS)
        has_strict, strict_val = _first_present(entry, _PASS_KEYS_STRICT)
        has_score = "score" in entry and entry["score"] is not None
        if has_strict:
            passed = _normalize_passed(strict_val)
            from_score = False
        elif has_score:
            passed = _normalize_passed(entry["score"])
            from_score = True
        else:
            passed = None
            from_score = False
        has_stop, stop_val = _first_present(entry, _STOP_KEYS)
        return {
            "output": str(out_val) if has_out else "",
            "passed": passed,
            "passed_from_score": from_score,
            "raw_score": entry.get("score") if has_score else None,
            "stop_reason": _normalize_stop_reason(stop_val) if has_stop else "unknown",
        }
    return {"output": str(entry), "passed": None, "passed_from_score": False, "raw_score": None, "stop_reason": "unknown"}


def load_results_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load and normalize an eval/rollout JSONL file with flexible key mapping."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{p}' at line {line_no} (column {exc.colno}): {exc.msg}") from exc
        if not isinstance(raw, dict):
            continue

        has_id, id_val = _first_present(raw, _ID_KEYS)
        pid = str(id_val) if has_id else None

        has_prompt, prompt_val = _first_present(raw, _PROMPT_KEYS)
        messages = raw.get("messages") if isinstance(raw.get("messages"), list) else None
        prompt_explicit = str(prompt_val) if has_prompt else None
        if has_prompt:
            prompt_text = str(prompt_val)
        elif messages is not None:
            prompt_text = _format_messages(messages)
        else:
            prompt_text = ""

        has_out, out_val = _first_present(raw, _OUTPUT_KEYS)
        samples_raw: list[Any] | None = None
        for sk in _SAMPLE_LIST_KEYS:
            if isinstance(raw.get(sk), list):
                samples_raw = raw[sk]
                break

        samples: list[dict[str, Any]] = [_normalize_sample_entry(s) for s in samples_raw] if samples_raw is not None else []

        if has_out:
            output_text = str(out_val)
        elif samples:
            output_text = samples[0]["output"]
        else:
            output_text = ""

        has_strict_pass, strict_pass_val = _first_present(raw, _PASS_KEYS_STRICT)
        has_score_val = "score" in raw and raw["score"] is not None
        if has_strict_pass:
            passed = _normalize_passed(strict_pass_val)
            passed_from_score = False
        elif has_score_val:
            passed = _normalize_passed(raw["score"])
            passed_from_score = True
        else:
            passed = None
            passed_from_score = False

        numeric_scores, explicit_score_keys = _extract_numeric_scores(raw)

        has_stop, stop_val = _first_present(raw, _STOP_KEYS)
        stop_reason: StopReason = _normalize_stop_reason(stop_val) if has_stop else "unknown"
        if stop_reason == "unknown" and samples and samples[0]["stop_reason"] != "unknown":
            stop_reason = samples[0]["stop_reason"]

        raw_tag = raw.get("tag")
        tag = raw_tag if raw_tag in {"target", "guard", "neutral"} else None
        category = str(raw["category"]) if raw.get("category") is not None else None

        token_count: int | None = None
        for tk in ("token_count", "completion_tokens", "output_tokens"):
            if isinstance(raw.get(tk), int):
                token_count = int(raw[tk])
                break

        k_explicit: int | None = None
        for kk in ("k_samples", "k", "n_samples"):
            if isinstance(raw.get(kk), int) and raw[kk] > 0:
                k_explicit = int(raw[kk])
                break

        pass_count_explicit: int | None = None
        if isinstance(raw.get("pass_count"), int):
            pass_count_explicit = int(raw["pass_count"])

        rows.append(
            {
                "id": pid,
                "prompt": prompt_text,
                "prompt_explicit": prompt_explicit,
                "messages": messages,
                "output": output_text,
                "samples": samples,
                "passed": passed,
                "passed_from_score": passed_from_score,
                "numeric_scores": numeric_scores,
                "explicit_score_keys": explicit_score_keys,
                "stop_reason": stop_reason,
                "tag": tag,
                "category": category,
                "token_count": token_count,
                "k_explicit": k_explicit,
                "pass_count_explicit": pass_count_explicit,
                "raw": raw,
            }
        )
    return rows


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def _lexical_calibrated_divergence(text_a: str, text_b: str) -> float:
    """Lexical divergence proxy (Jaccard + sequence edit distance) mapped to [0, 10]."""
    toks_a = _TOKEN_RE.findall(text_a.lower())
    toks_b = _TOKEN_RE.findall(text_b.lower())
    if not toks_a and not toks_b:
        return 0.0
    if not toks_a or not toks_b:
        return 10.0
    if toks_a == toks_b:
        return 0.0

    set_a, set_b = set(toks_a), set(toks_b)
    jaccard_dist = 1.0 - (len(set_a & set_b) / max(1, len(set_a | set_b)))
    seq_dist = 1.0 - SequenceMatcher(None, toks_a, toks_b).ratio()
    combined = 0.5 * jaccard_dist + 0.5 * seq_dist
    return round(min(10.0, max(0.0, combined * 10.0)), 3)


def _evaluate_side(
    row: dict[str, Any],
    suite_item: PromptItem | None,
    *,
    allow_score_as_passed: bool = True,
) -> tuple[str, StopReason, list[CheckOutcome], bool | None, int, int | None, list[RolloutSample]]:
    """Evaluate text, stop reason, checks, and optional k-sample pass counts for one side."""
    text: str = row["output"]
    stop_reason: StopReason = row["stop_reason"]
    if detect_loop(text, hit_token_limit=(stop_reason == "max_tokens")):
        stop_reason = "loop"

    suite_checks = suite_item.checks if suite_item else []
    check_outcomes, suite_passed = evaluate_checks(suite_checks, text, stop_reason)

    explicit_passed: bool | None = row["passed"]
    if not allow_score_as_passed and row.get("passed_from_score"):
        explicit_passed = None
    if explicit_passed is not None:
        check_outcomes = [
            CheckOutcome(name="jsonl_passed", passed=explicit_passed, detail="from results JSONL"),
            *check_outcomes,
        ]

    samples: list[dict[str, Any]] = row["samples"]
    k_samples = max(len(samples), row["k_explicit"] or 1)
    pass_count: int | None = None
    rollouts: list[RolloutSample] = []

    if samples and len(samples) >= 2:
        sample_passes: list[bool] = []
        any_sample_eval = False
        for s_idx, s in enumerate(samples):
            s_text = s["output"]
            s_stop: StopReason = s["stop_reason"]
            if detect_loop(s_text, hit_token_limit=(s_stop == "max_tokens")):
                s_stop = "loop"
            s_outcomes, s_suite_ok = evaluate_checks(suite_checks, s_text, s_stop)
            s_explicit_ok: bool | None = s["passed"]
            if not allow_score_as_passed and s.get("passed_from_score"):
                s_explicit_ok = None
            s_passed: bool | None = None
            if s_explicit_ok is not None and s_suite_ok is not None:
                s_passed = s_explicit_ok and s_suite_ok
                sample_passes.append(s_passed)
                any_sample_eval = True
            elif s_explicit_ok is not None:
                s_passed = s_explicit_ok
                sample_passes.append(s_passed)
                any_sample_eval = True
            elif s_suite_ok is not None:
                s_passed = s_suite_ok
                sample_passes.append(s_passed)
                any_sample_eval = True
            rollouts.append(
                RolloutSample(
                    sample_idx=s_idx,
                    text=s_text,
                    stop_reason=s_stop,
                    token_count=_approx_token_count(s_text),
                    passed=s_passed,
                    checks=s_outcomes,
                )
            )
        if any_sample_eval:
            pass_count = sum(1 for ok in sample_passes if ok)
    elif row["pass_count_explicit"] is not None:
        pass_count = row["pass_count_explicit"]

    if explicit_passed is not None and suite_passed is not None:
        passed: bool | None = explicit_passed and suite_passed
    elif explicit_passed is not None:
        passed = explicit_passed
    elif suite_passed is not None:
        passed = suite_passed
    elif pass_count is not None:
        passed = (pass_count * 2) >= k_samples
    else:
        passed = None

    # If k>=2 samples were scored and row had no top-level passed flag, let pass_count drive passed
    if samples and len(samples) >= 2 and pass_count is not None and explicit_passed is None:
        passed = (pass_count * 2) >= len(samples)
        if not check_outcomes:
            check_outcomes = [
                CheckOutcome(
                    name="jsonl_pass_rate",
                    passed=passed,
                    detail=f"{pass_count}/{len(samples)} samples passed",
                )
            ]

    return text, stop_reason, check_outcomes, passed, k_samples, pass_count, rollouts


def _build_sample_caution(
    k_a: int,
    k_b: int,
    pass_count_a: int | None,
    pass_count_b: int | None,
) -> str | None:
    k_max = max(k_a, k_b)
    if k_max < 2:
        return None
    if pass_count_a is not None and pass_count_b is not None:
        delta = pass_count_b - pass_count_a
        if k_max < 10 and abs(delta) < 3:
            return (
                f"Small-k caution: paired pass rate {pass_count_a}/{k_a} -> {pass_count_b}/{k_b} "
                f"(delta {delta:+d} at k={k_max}) is weak statistical evidence; "
                "increase k (>=10) or inspect individual completions."
            )
        if k_max < 10:
            return (
                f"Small-k note: k={k_max} samples ({pass_count_a}/{k_a} -> {pass_count_b}/{k_b}); "
                "consider k>=10 for tighter confidence intervals."
            )
        return None
    if k_max < 10:
        return f"Small-k caution: k={k_max} samples; small sample size limits statistical confidence."
    return None


def _merge_duplicate_rows(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple JSONL rows sharing the same prompt ID into one multi-sample row."""
    if len(group) == 1:
        return group[0]

    merged_samples: list[dict[str, Any]] = []
    score_accum: dict[str, list[float]] = {}
    merged_explicit_keys: set[str] = set()
    for r in group:
        for sk, sv in (r.get("numeric_scores") or {}).items():
            score_accum.setdefault(sk, []).append(float(sv))
        merged_explicit_keys.update(r.get("explicit_score_keys") or set())
        if r["samples"]:
            merged_samples.extend(r["samples"])
        else:
            merged_samples.append(
                {
                    "output": r["output"],
                    "passed": r["passed"],
                    "passed_from_score": r.get("passed_from_score", False),
                    "raw_score": (r.get("raw") or {}).get("score"),
                    "stop_reason": r["stop_reason"],
                }
            )
    merged_scores = {sk: sum(vals) / len(vals) for sk, vals in score_accum.items() if vals}

    first = group[0]
    prompt_text = next((r["prompt"] for r in group if r["prompt"]), "")
    prompt_explicit = next((r.get("prompt_explicit") for r in group if r.get("prompt_explicit") is not None), None)
    messages = next((r["messages"] for r in group if r["messages"] is not None), None)
    tag = next((r["tag"] for r in group if r["tag"] is not None), None)
    category = next((r["category"] for r in group if r["category"] is not None), None)
    token_count = next((r["token_count"] for r in group if r["token_count"] is not None), None)
    stop_reason: StopReason = next(
        (r["stop_reason"] for r in group if r["stop_reason"] != "unknown"),
        "unknown",
    )
    output_text = first["output"] if first["output"] else (merged_samples[0]["output"] if merged_samples else "")

    return {
        "id": first["id"],
        "prompt": prompt_text,
        "prompt_explicit": prompt_explicit,
        "messages": messages,
        "output": output_text,
        "samples": merged_samples,
        "passed": None,
        "passed_from_score": False,
        "numeric_scores": merged_scores,
        "explicit_score_keys": merged_explicit_keys,
        "stop_reason": stop_reason,
        "tag": tag,
        "category": category,
        "token_count": token_count,
        "k_explicit": len(merged_samples),
        "pass_count_explicit": None,
        "raw": first["raw"],
    }


def _truncate_preview(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _pair_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> tuple[
    list[tuple[str, dict[str, Any], dict[str, Any]]],
    int,
    int,
    list[tuple[Literal["a", "b"], str, dict[str, Any]]],
]:
    """Match rows by ID (grouping duplicate IDs into multi-sample lists), or by position if IDs are absent.

    Returns `(paired_rows, unmatched_a_count, unmatched_b_count, unmatched_rows)` where `unmatched_rows`
    is capped at `_MAX_UNMATCHED_PER_SIDE` per side while the counts remain exact.
    """
    any_ids_a = any(r["id"] is not None for r in rows_a)
    any_ids_b = any(r["id"] is not None for r in rows_b)

    if not any_ids_a and not any_ids_b:
        paired = [(f"p{idx}", ra, rb) for idx, (ra, rb) in enumerate(zip(rows_a, rows_b), start=1)]
        min_len = len(paired)
        unmatched_rows: list[tuple[Literal["a", "b"], str, dict[str, Any]]] = []
        for idx, ra in enumerate(rows_a[min_len : min_len + _MAX_UNMATCHED_PER_SIDE], start=min_len + 1):
            unmatched_rows.append(("a", f"p{idx}", ra))
        for idx, rb in enumerate(rows_b[min_len : min_len + _MAX_UNMATCHED_PER_SIDE], start=min_len + 1):
            unmatched_rows.append(("b", f"p{idx}", rb))
        return paired, max(0, len(rows_a) - min_len), max(0, len(rows_b) - min_len), unmatched_rows

    groups_a: dict[str, list[dict[str, Any]]] = {}
    order_a: list[str] = []
    for idx, r in enumerate(rows_a, start=1):
        pid = r["id"] if r["id"] is not None else f"p{idx}"
        if pid not in groups_a:
            groups_a[pid] = []
            order_a.append(pid)
        groups_a[pid].append(r)

    groups_b: dict[str, list[dict[str, Any]]] = {}
    order_b: list[str] = []
    for idx, r in enumerate(rows_b, start=1):
        pid = r["id"] if r["id"] is not None else f"p{idx}"
        if pid not in groups_b:
            groups_b[pid] = []
            order_b.append(pid)
        groups_b[pid].append(r)

    paired_by_id: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    unmatched_rows = []
    unmatched_a = 0
    for pid in order_a:
        if pid in groups_b:
            paired_by_id.append((pid, _merge_duplicate_rows(groups_a[pid]), _merge_duplicate_rows(groups_b[pid])))
        else:
            unmatched_a += 1
            if unmatched_a <= _MAX_UNMATCHED_PER_SIDE:
                unmatched_rows.append(("a", pid, _merge_duplicate_rows(groups_a[pid])))

    unmatched_b = 0
    for pid in order_b:
        if pid not in groups_a:
            unmatched_b += 1
            if unmatched_b <= _MAX_UNMATCHED_PER_SIDE:
                unmatched_rows.append(("b", pid, _merge_duplicate_rows(groups_b[pid])))

    return paired_by_id, unmatched_a, unmatched_b, unmatched_rows


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
    else:
        h.update(str(path).encode("utf-8"))
    return h.hexdigest()[:16]


def run_results_diff(
    results_a_path: str | Path,
    results_b_path: str | Path,
    *,
    suite_path: str | Path | None = None,
    thresholds: ThresholdConfig | None = None,
    run_id: str | None = None,
    measures: Sequence[Measure | dict[str, Any]] | None = None,
    score_better: Literal["higher", "lower", "none"] = "higher",
) -> RunBundle:
    """Diff two saved JSONL evaluation/rollout result files without requiring any GPU."""
    t_start = time.monotonic()
    started_at = utcnow_iso()
    path_a = Path(results_a_path).expanduser().resolve()
    path_b = Path(results_b_path).expanduser().resolve()

    rows_a = load_results_jsonl(path_a)
    rows_b = load_results_jsonl(path_b)
    paired, unmatched_a, unmatched_b, unmatched_rows = _pair_rows(rows_a, rows_b)

    if not paired:
        raise ValueError(
            f"Zero matching prompt IDs between results A ({path_a.name}, {len(rows_a)} row(s)) "
            f"and B ({path_b.name}, {len(rows_b)} row(s)). "
            "Verify both JSONL files contain overlapping prompt IDs."
        )

    suite_by_id: dict[str, PromptItem] = {}
    suite_cfg: DiffLensConfig | None = None
    suite_source = f"results_diff ({path_a.name} vs {path_b.name})"
    resolved_thresholds = thresholds

    if suite_path is not None:
        suite_items, cfg, loaded_source = load_suite(suite_path)
        suite_by_id = {item.id: item for item in suite_items}
        suite_cfg = cfg
        suite_source = loaded_source
        if resolved_thresholds is None and cfg is not None:
            resolved_thresholds = cfg.thresholds

    resolved_measures = resolve_run_measures(explicit=measures, suite_cfg=suite_cfg)

    score_is_binary = _score_column_is_binary(rows_a, rows_b)

    results: list[PromptDiffResult] = []
    prompts_payload: list[dict[str, Any]] = []
    continuous_scores: dict[str, dict[str, tuple[float | None, float | None]]] = {}
    importable_score_col: dict[str, bool] = {}
    max_k = 1

    for pid, row_a, row_b in paired:
        suite_item = suite_by_id.get(pid)
        tag = suite_item.tag if suite_item else (row_a["tag"] or row_b["tag"] or "guard")
        category = suite_item.category if (suite_item and suite_item.category) else (row_a["category"] or row_b["category"])
        prompt_text = row_a["prompt"] or row_b["prompt"] or (suite_item.display_prompt() if suite_item else "")

        text_a, stop_a, checks_a, passed_a, k_a, pass_count_a, rollouts_a = _evaluate_side(
            row_a, suite_item, allow_score_as_passed=score_is_binary
        )
        text_b, stop_b, checks_b, passed_b, k_b, pass_count_b, rollouts_b = _evaluate_side(
            row_b, suite_item, allow_score_as_passed=score_is_binary
        )

        # Pair numeric scores strictly by identical metric name across A and B
        scores_a: dict[str, float] = row_a.get("numeric_scores") or {}
        scores_b: dict[str, float] = row_b.get("numeric_scores") or {}
        exp_keys = (row_a.get("explicit_score_keys") or set()) | (row_b.get("explicit_score_keys") or set())
        for key in set(scores_a) | set(scores_b):
            va = scores_a.get(key)
            vb = scores_b.get(key)
            continuous_scores.setdefault(key, {})[pid] = (va, vb)
            # Import any explicit `scores: {}` metric, or any non-binary numeric column (and non-binary `score`)
            if key in exp_keys:
                importable_score_col[key] = True
            elif (va is not None and va not in (0.0, 1.0)) or (vb is not None and vb not in (0.0, 1.0)):
                importable_score_col[key] = True
            elif key != "score" and (va is not None or vb is not None):
                importable_score_col[key] = True

        k_samples = max(k_a, k_b)
        if k_samples > max_k:
            max_k = k_samples
        sample_caution = _build_sample_caution(k_a, k_b, pass_count_a, pass_count_b)

        segments_a = segment_completion(text_a)
        segments_b = segment_completion(text_b)
        check_delta = compute_check_delta(passed_a, passed_b)
        cal_div = _lexical_calibrated_divergence(text_a, text_b)

        tok_count_a = row_a["token_count"] if row_a["token_count"] is not None else _approx_token_count(text_a)
        tok_count_b = row_b["token_count"] if row_b["token_count"] is not None else _approx_token_count(text_b)

        if suite_item is not None:
            original_prompt = suite_item.model_copy(
                deep=True,
                update={
                    "tag": tag,
                    "category": category,
                    "prompt": (
                        suite_item.prompt
                        if suite_item.prompt is not None
                        else (None if suite_item.messages is not None else prompt_text)
                    ),
                },
            )
        else:
            raw_messages = row_a["messages"] or row_b["messages"]
            clean_messages: list[dict[str, str]] | None = None
            if isinstance(raw_messages, list):
                parsed_msgs = [{str(k): str(v) for k, v in m.items()} for m in raw_messages if isinstance(m, dict)]
                if parsed_msgs:
                    clean_messages = parsed_msgs
            explicit_prompt = (
                row_a.get("prompt_explicit") if row_a.get("prompt_explicit") is not None else row_b.get("prompt_explicit")
            )
            original_prompt = PromptItem(
                id=pid,
                prompt=(
                    explicit_prompt if explicit_prompt is not None else (None if clean_messages is not None else prompt_text)
                ),
                messages=clean_messages,
                tag=tag,  # type: ignore[arg-type]
                category=category,
                checks=[],
            )

        item = PromptDiffResult(
            prompt_id=pid,
            tag=tag,  # type: ignore[arg-type]
            category=category,
            prompt_text=prompt_text,
            original_prompt=original_prompt,
            text_a=text_a,
            text_b=text_b,
            stop_reason_a=stop_a,
            stop_reason_b=stop_b,
            token_count_a=tok_count_a,
            token_count_b=tok_count_b,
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
            lockstep_source="none",
            calibrated_divergence=cal_div,
        )
        item.triage_score = compute_triage_score(item)
        results.append(item)
        prompts_payload.append({"id": pid, "tag": tag, "prompt": prompt_text})

    results.sort(key=lambda r: (-r.triage_score, r.prompt_id))
    coverage, verdict = summarize_coverage_and_verdict(results, suite_source=suite_source)
    coverage.unmatched_a = unmatched_a
    coverage.unmatched_b = unmatched_b
    coverage.unmatched = [
        UnmatchedPrompt(
            prompt_id=pid,
            side=side,
            prompt=_truncate_preview(
                str(row["prompt"] or (suite_by_id[pid].display_prompt() if pid in suite_by_id else "")),
                _MAX_UNMATCHED_PROMPT_CHARS,
            ),
            answer=_truncate_preview(
                str(row["output"] or (row["samples"][0]["output"] if row["samples"] else "")),
                _MAX_UNMATCHED_ANSWER_CHARS,
            ),
        )
        for side, pid, row in unmatched_rows
    ]
    if unmatched_a > 0 or unmatched_b > 0:
        unmatched_parts: list[str] = []
        if unmatched_a > 0:
            unmatched_parts.append(f"{unmatched_a} prompt ID(s) only in A")
        if unmatched_b > 0:
            unmatched_parts.append(f"{unmatched_b} prompt ID(s) only in B")
        coverage.untested_note = (f"{coverage.untested_note} Unmatched prompts excluded: {', '.join(unmatched_parts)}.").strip()

    auto_score_cols = [
        col_name
        for col_name in sorted(importable_score_col)
        if importable_score_col[col_name] and not (col_name == "score" and score_is_binary)
    ]
    fp_extra: dict[str, Any] = {"mode": "results_diff", "suite_source": suite_source}
    # When any score column is non-binary (or explicit numeric scores are imported), version the
    # fingerprint so v2 never collides with or overwrites a legacy v1 run that binarized `score`.
    if auto_score_cols:
        fp_extra["score_semantics"] = "continuous_v2"
        if score_better != "higher":
            fp_extra["score_better"] = score_better

    sampling_cfg = SamplingConfig(mode="sampled" if max_k > 1 else "greedy", k=max_k)
    fp = compute_run_fingerprint(
        _file_sha256_short(path_a),
        _file_sha256_short(path_b),
        prompts_payload,
        sampling_cfg.model_dump(),
        dtype="none",
        extra=fp_extra,
    )
    resolved_run_id = run_id or f"rdiff_{fp[:12]}"

    bundle = RunBundle(
        run_id=resolved_run_id,
        mode="results_diff",
        fingerprint=fp,
        started_at=started_at,
        duration_sec=round(max(0.0, time.monotonic() - t_start), 2),
        status="completed",
        progress=RunProgress(
            stage="completed",
            message=f"Diffed {len(results)} prompt(s) from saved JSONL results.",
            completed_prompts=len(results),
            total_prompts=len(results),
        ),
        model_a=ModelRef(raw=str(results_a_path), kind="local", path=str(path_a)),
        model_b=ModelRef(raw=str(results_b_path), kind="local", path=str(path_b)),
        sampling=sampling_cfg,
        thresholds=resolved_thresholds or ThresholdConfig(),
        estimation=EstimationMeta(mode="results_only"),
        verdict=verdict,
        coverage=coverage,
        prompts=results,
    )
    if resolved_measures:
        apply_measures_to_bundle(bundle, resolved_measures)
    # Auto-import numeric score columns (continuous scores, graded `score`, and `scores: {}` dicts)
    existing_names = {m.name.lower() for m in bundle.measures}
    auto_imported_measures: list[Measure] = []
    resolved_better: Literal["higher", "lower"] | None = None if score_better == "none" else score_better
    for col_name in auto_score_cols:
        if col_name.lower() in existing_names:
            continue
        m = Measure(name=col_name, kind="number", better=resolved_better)
        for pid, (va, vb) in continuous_scores[col_name].items():
            m.values[pid] = MeasureValue(a=va, b=vb, change=compare_measure_values(m, va, vb))
        recompute_measure_summary(m, bundle.prompts)
        bundle.measures.append(m)
        auto_imported_measures.append(m)
        existing_names.add(col_name.lower())
    if bundle.measures:
        apply_fdr_to_measures(bundle.measures)
    # Reflect auto-imported continuous score movement in the top-level verdict so 0.9 -> 0.2 never
    # reads merely as "0 check regressions".
    moved_score_notes: list[str] = []
    for m in auto_imported_measures:
        s = m.summary
        if s.compared > 0 and s.verdict not in {None, "unchanged"} and s.a is not None and s.b is not None:
            moved_score_notes.append(f"{m.name} moved {s.a:.4g} -> {s.b:.4g} ({s.verdict})")
    if moved_score_notes:
        bundle.verdict = f"{bundle.verdict.rstrip('.')}; {'; '.join(moved_score_notes)}."
    bundle.summary = compute_run_summary(bundle)
    bundle.prompt_index = [build_prompt_index_row(p) for p in bundle.prompts]
    return bundle
