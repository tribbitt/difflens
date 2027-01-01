"""User-defined and agent-scored measures: parsing, rule scoring, comparisons, summaries, and blind scoring."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from typing import Any, Literal

from difflens.checks import evaluate_check, extract_answer_text, extract_think_text
from difflens.schemas import (
    CheckSpec,
    DiffLensConfig,
    Measure,
    MeasureSummary,
    MeasureValue,
    PromptDiffResult,
    RunBundle,
)

_ALLOWED_SPEC_FIELDS = frozenset({"name", "rule", "ask", "kind", "scale", "choices", "better", "margin", "segment"})
_VALID_SEGMENTS = frozenset({"answer", "think", "full"})
_LINE_BREAK_CHARS = ("\n", "\r", "\u2028", "\u2029", "\u0085")
_VALID_KINDS = frozenset({"number", "yes_no", "choice"})
_NUMBER_BETTER = frozenset({"higher", "lower"})
_YES_NO_BETTER = frozenset({"yes", "no"})
_LEANING_VERDICT_NOTE = (
    "Moved in that direction on average, but the sample is too small or noisy to clear p < 0.05 (FDR-adjusted)."
)

MeasureScalar = bool | int | float | str | None


def _has_line_break(text: str) -> bool:
    return any(ch in text for ch in _LINE_BREAK_CHARS)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _parse_rule(rule: str) -> tuple[Literal["number", "yes_no"], str, str]:
    """Validate a rule string and return `(kind, op, arg)`."""
    r = rule.strip()
    if r == "words":
        return "number", "words", ""
    if r == "characters":
        return "number", "characters", ""
    if r == "json":
        return "yes_no", "json", ""
    if r == "no_loop":
        return "yes_no", "no_loop", ""

    for prefix, kind, is_regex in (
        ("count:", "number", True),
        ("number:", "number", True),
        ("contains:", "yes_no", False),
        ("not_contains:", "yes_no", False),
        ("regex:", "yes_no", True),
    ):
        if r.startswith(prefix):
            arg = r[len(prefix) :]
            if not arg:
                raise ValueError(f"Measure rule '{r}' requires a non-empty argument after '{prefix}'.")
            if is_regex:
                try:
                    re.compile(arg, flags=re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(f"Invalid regex in measure rule '{r}': {exc}.") from exc
            return kind, prefix[:-1], arg  # type: ignore[return-value]

    raise ValueError(
        f"Unknown measure rule '{r}'. Expected words, characters, count:<regex>, number:<regex>, "
        "json, no_loop, contains:<text>, not_contains:<text>, or regex:<regex>."
    )


def parse_measure(raw: dict[str, Any]) -> Measure:
    """Parse and validate a measure spec dict, raising ValueError with one clear sentence on error."""
    if not isinstance(raw, dict):
        raise ValueError("Measure spec must be a JSON object or mapping.")

    unknown = [k for k in raw if k not in _ALLOWED_SPEC_FIELDS]
    if unknown:
        bad = ", ".join(f"'{k}'" for k in unknown)
        raise ValueError(f"Unknown measure field {bad}.")

    raw_name = raw.get("name")
    if not isinstance(raw_name, str) or _has_line_break(raw_name):
        raise ValueError("Measure name must be 1 to 60 characters with no line breaks.")
    name = raw_name.strip()
    if not (1 <= len(name) <= 60):
        raise ValueError("Measure name must be 1 to 60 characters with no line breaks.")

    raw_rule = raw.get("rule")
    rule: str | None = None
    if raw_rule is not None:
        if not isinstance(raw_rule, str) or not raw_rule.strip():
            raise ValueError("Measure 'rule' must be a non-empty string.")
        rule = raw_rule.strip()

    raw_ask = raw.get("ask")
    ask: str | None = None
    if raw_ask is not None:
        if not isinstance(raw_ask, str) or not raw_ask.strip():
            raise ValueError("Measure 'ask' must be a non-empty string.")
        ask = raw_ask.strip()

    if rule is not None and ask is not None:
        raise ValueError("A measure cannot specify both 'rule' and 'ask'.")

    rule_kind: Literal["number", "yes_no"] | None = None
    if rule is not None:
        rule_kind, _, _ = _parse_rule(rule)

    raw_kind = raw.get("kind")
    if raw_kind is not None:
        if not isinstance(raw_kind, str) or raw_kind not in _VALID_KINDS:
            raise ValueError(f"Invalid measure kind '{raw_kind}'; expected 'number', 'yes_no', or 'choice'.")

    raw_scale = raw.get("scale")
    raw_choices = raw.get("choices")

    if rule_kind is not None:
        if raw_kind is not None and raw_kind != rule_kind:
            raise ValueError(f"Measure kind '{raw_kind}' does not match rule '{rule}' (expected '{rule_kind}').")
        kind: Literal["number", "yes_no", "choice"] = rule_kind
    elif raw_kind is not None:
        kind = raw_kind  # type: ignore[assignment]
    elif raw_choices is not None:
        kind = "choice"
    elif raw_scale is not None:
        kind = "number"
    elif ask is not None:
        kind = "yes_no"
    else:
        kind = "number"

    scale: list[int | float] | None = None
    if raw_scale is not None:
        if kind != "number":
            raise ValueError("'scale' is only allowed for number measures.")
        if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != 2:
            raise ValueError("'scale' must be a 2-element [low, high] list of numbers.")
        low, high = raw_scale[0], raw_scale[1]
        if not (_is_real_number(low) and _is_real_number(high)):
            raise ValueError("'scale' bounds must be finite numbers, not booleans or strings.")
        if not (math.isfinite(float(low)) and math.isfinite(float(high))):
            raise ValueError("'scale' bounds must be finite numbers.")
        if float(low) >= float(high):
            raise ValueError(f"'scale' low bound ({low}) must be less than high bound ({high}).")
        scale = [low, high]

    choices: list[str] | None = None
    if raw_choices is not None:
        if kind != "choice":
            raise ValueError("'choices' is only allowed for choice measures.")
        if not isinstance(raw_choices, (list, tuple)) or not (2 <= len(raw_choices) <= 12):
            raise ValueError("'choices' must contain between 2 and 12 labels.")
        cleaned_choices: list[str] = []
        seen_choices: set[str] = set()
        for item in raw_choices:
            if not isinstance(item, str) or _has_line_break(item) or not item.strip():
                raise ValueError("Each choice label must be a non-empty string with no line breaks.")
            label = item.strip()
            if label in seen_choices:
                raise ValueError(f"Duplicate choice label '{label}'.")
            seen_choices.add(label)
            cleaned_choices.append(label)
        choices = cleaned_choices
    elif kind == "choice":
        raise ValueError("A choice measure requires 'choices' with 2 to 12 labels.")

    raw_better = raw.get("better")
    better: str | None = None
    if raw_better is not None:
        if not isinstance(raw_better, str):
            raise ValueError(f"Invalid 'better' value {raw_better!r} for {kind} measure.")
        if kind == "number":
            if raw_better not in _NUMBER_BETTER:
                raise ValueError("For a number measure, 'better' must be 'higher', 'lower', or null.")
            better = raw_better
        elif kind == "yes_no":
            if raw_better not in _YES_NO_BETTER:
                raise ValueError("For a yes_no measure, 'better' must be 'yes', 'no', or null.")
            better = raw_better
        else:
            assert choices is not None
            if raw_better not in choices:
                raise ValueError(f"For a choice measure, 'better' must be one of {choices} or null.")
            better = raw_better

    raw_margin = raw.get("margin")
    margin: int | float = 0
    if raw_margin is not None:
        if not _is_real_number(raw_margin) or not math.isfinite(float(raw_margin)):
            raise ValueError("'margin' must be a finite non-negative number.")
        if float(raw_margin) < 0:
            raise ValueError("'margin' must be greater than or equal to 0.")
        if kind != "number" and float(raw_margin) != 0:
            raise ValueError("'margin' is only allowed for number measures.")
        margin = raw_margin if kind == "number" else 0

    raw_segment = raw.get("segment")
    segment: Literal["answer", "think", "full"] = "answer"
    if raw_segment is not None:
        if not isinstance(raw_segment, str) or raw_segment not in _VALID_SEGMENTS:
            raise ValueError(f"Invalid segment '{raw_segment}'; expected 'answer', 'think', or 'full'.")
        segment = raw_segment  # type: ignore[assignment]

    return Measure(
        name=name,
        rule=rule,
        ask=ask,
        kind=kind,
        scale=scale,
        choices=choices,
        better=better,
        margin=margin,
        segment=segment,
    )


def measure_to_spec_dict(measure: Measure) -> dict[str, Any]:
    """Return a clean spec-only dict (no values or summary) suitable for prefs, reuse, or from_run."""
    spec: dict[str, Any] = {
        "name": measure.name,
        "kind": measure.kind,
    }
    if measure.rule is not None:
        spec["rule"] = measure.rule
    if measure.ask is not None:
        spec["ask"] = measure.ask
    if measure.scale is not None:
        spec["scale"] = list(measure.scale)
    if measure.choices is not None:
        spec["choices"] = list(measure.choices)
    if measure.better is not None:
        spec["better"] = measure.better
    if measure.kind == "number" and measure.margin != 0:
        spec["margin"] = measure.margin
    if measure.segment != "answer":
        spec["segment"] = measure.segment
    return spec


def coerce_measure_spec(item: Measure | dict[str, Any]) -> Measure:
    """Parse a dict or normalize an existing Measure into a fresh spec-only Measure (no values/summary)."""
    if isinstance(item, Measure):
        return parse_measure(measure_to_spec_dict(item))
    return parse_measure(item)


def measure_specs_equal(a: Measure, b: Measure) -> bool:
    """Return True if two measures have the exact same spec (ignoring case in name and ignoring values/summary)."""
    scale_eq = (a.scale is None and b.scale is None) or (
        a.scale is not None
        and b.scale is not None
        and len(a.scale) == 2
        and len(b.scale) == 2
        and float(a.scale[0]) == float(b.scale[0])
        and float(a.scale[1]) == float(b.scale[1])
    )
    return (
        a.name.lower() == b.name.lower()
        and a.rule == b.rule
        and a.ask == b.ask
        and a.kind == b.kind
        and scale_eq
        and a.choices == b.choices
        and a.better == b.better
        and float(a.margin) == float(b.margin)
        and a.segment == b.segment
    )


def measures_from_config(cfg: DiffLensConfig | None) -> list[Measure]:
    """Convert `DiffLensConfig.measures` into validated spec-only `Measure` objects."""
    if cfg is None or not cfg.measures:
        return []
    out: list[Measure] = []
    for key, val in cfg.measures.items():
        if isinstance(val, str):
            out.append(parse_measure({"name": key, "rule": val}))
        else:
            out.append(parse_measure({**val, "name": key}))
    return out


def resolve_run_measures(
    *,
    explicit: Sequence[Measure | dict[str, Any]] | None = None,
    suite_cfg: DiffLensConfig | None = None,
    prev_bundle: RunBundle | None = None,
) -> list[Measure]:
    """Merge measure specs with precedence: explicit > suite > prev_bundle (specs only, never values)."""
    layers: list[list[Measure]] = []
    if prev_bundle is not None and prev_bundle.measures:
        layers.append([coerce_measure_spec(m) for m in prev_bundle.measures])
    if suite_cfg is not None and suite_cfg.measures:
        layers.append(measures_from_config(suite_cfg))
    if explicit:
        parsed_explicit: list[Measure] = []
        seen_explicit: set[str] = set()
        for item in explicit:
            m = coerce_measure_spec(item)
            key = m.name.lower()
            if key in seen_explicit:
                raise ValueError(f"Duplicate measure name '{m.name}' (names are unique without regard to case).")
            seen_explicit.add(key)
            parsed_explicit.append(m)
        layers.append(parsed_explicit)

    merged: list[Measure] = []
    idx_by_key: dict[str, int] = {}
    for layer in layers:
        for m in layer:
            key = m.name.lower()
            if key in idx_by_key:
                merged[idx_by_key[key]] = m
            else:
                idx_by_key[key] = len(merged)
                merged.append(m)
    return merged


def _parse_extracted_number(raw: str) -> int | float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        fval = float(text)
    except ValueError:
        return None
    if not math.isfinite(fval):
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        try:
            return int(text)
        except ValueError:
            pass
    return fval


def score_rule_value(measure: Measure, text: str, stop_reason: str = "unknown") -> bool | int | float | None:
    """Evaluate a rule measure on one answer (or `<think>` / `full` segment). Never raises on a bad rule or value."""
    if not measure.rule:
        return None
    try:
        kind, op, arg = _parse_rule(measure.rule)
        if measure.segment == "think":
            answer = extract_think_text(text)
        elif measure.segment == "full":
            answer = text or ""
        else:
            answer = extract_answer_text(text)

        if op == "words":
            val: bool | int | float | None = len(answer.split())
        elif op == "characters":
            val = len(answer)
        elif op == "count":
            val = sum(1 for _ in re.finditer(arg, answer, flags=re.IGNORECASE))
        elif op == "number":
            m = re.search(arg, answer, flags=re.IGNORECASE)
            if m is None:
                return None
            raw_num = next((g for g in m.groups() if g is not None), m.group(0))
            val = _parse_extracted_number(raw_num)
        elif op == "json":
            val = evaluate_check(CheckSpec(type="json", name="json_valid"), text, stop_reason).passed
        elif op == "no_loop":
            val = evaluate_check(
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="no_loop"),
                text,
                stop_reason,
            ).passed
        elif op == "contains":
            val = arg.lower() in answer.lower()
        elif op == "not_contains":
            val = arg.lower() not in answer.lower()
        elif op == "regex":
            val = bool(re.search(arg, answer, flags=re.IGNORECASE))
        else:
            return None

        if val is None:
            return None
        if kind == "number" and measure.scale is not None:
            low, high = measure.scale
            if float(val) < float(low) or float(val) > float(high):
                return None
        return val
    except Exception:
        return None


def compare_measure_values(
    measure: Measure,
    val_a: MeasureScalar,
    val_b: MeasureScalar,
) -> Literal["worse", "better", "same", "changed"] | None:
    """Compare model A and model B values for `measure`."""
    if val_a is None or val_b is None:
        return None

    if measure.kind == "number":
        fa, fb = float(val_a), float(val_b)  # type: ignore[arg-type]
        diff = fb - fa
        margin = float(measure.margin)
        tol = margin + 1e-9 * max(1.0, abs(fa), abs(fb), abs(margin))
        if abs(diff) <= tol:
            return "same"
        if measure.better is None:
            return "changed"
        if measure.better == "higher":
            return "better" if diff > 0 else "worse"
        return "better" if diff < 0 else "worse"

    if measure.kind == "yes_no":
        if val_a is val_b:
            return "same"
        if measure.better is None:
            return "changed"
        want = measure.better == "yes"
        return "better" if (val_b is want) else "worse"

    # choice
    if val_a == val_b:
        return "same"
    if measure.better is None:
        return "changed"
    if val_b == measure.better:
        return "better"
    if val_a == measure.better:
        return "worse"
    return "changed"


# ---------------------------------------------------------------------------
# Paired statistical inference (BCa bootstrap CI, exact Wilcoxon / McNemar, BH-FDR)
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF (accurate to ~1e-9)."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def paired_bca_bootstrap_ci(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Compute a deterministic paired BCa (bias-corrected & accelerated) bootstrap CI for mean(deltas)."""
    n = len(deltas)
    if n < 2:
        return None
    import numpy as np

    arr = np.asarray(deltas, dtype=np.float64)
    obs = float(arr.mean())
    if float(np.ptp(arr)) == 0.0:
        return round(obs, 6), round(obs, 6)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    boot_means.sort()

    # Tie-symmetric bias-correction factor z0 (so swapping A and B produces mirrored CIs)
    tol = 1e-12 * max(1.0, abs(obs))
    prop_less = float(np.mean(boot_means < obs - tol) + 0.5 * np.mean(np.abs(boot_means - obs) <= tol))
    prop_less = min(max(prop_less, 1.0 / (2 * n_resamples)), 1.0 - 1.0 / (2 * n_resamples))
    z0 = _norm_ppf(prop_less)

    # Acceleration factor a via jackknife
    total = float(arr.sum())
    jack = (total - arr) / (n - 1)
    jack_mean = float(jack.mean())
    diff = jack_mean - jack
    denom = float(np.sum(diff**2)) ** 1.5
    acc = float(np.sum(diff**3)) / (6.0 * denom) if denom > 0.0 else 0.0

    z_lo = _norm_ppf(alpha / 2.0)
    z_hi = _norm_ppf(1.0 - alpha / 2.0)

    def _adj_q(z_a: float) -> float:
        d = 1.0 - acc * (z0 + z_a)
        if abs(d) < 1e-9:
            return alpha / 2.0 if z_a < 0 else 1.0 - alpha / 2.0
        q = _norm_cdf(z0 + (z0 + z_a) / d)
        return min(max(q, 0.0), 1.0)

    q_lo = _adj_q(z_lo)
    q_hi = _adj_q(z_hi)
    lo = float(np.quantile(boot_means, q_lo))
    hi = float(np.quantile(boot_means, q_hi))
    return round(lo, 6), round(hi, 6)


def exact_mcnemar_pvalue(b_count: int, c_count: int) -> float:
    """Two-sided exact McNemar p-value using log-space binomial probabilities (overflow-safe)."""
    n = b_count + c_count
    if n <= 0:
        return 1.0
    k = min(b_count, c_count)
    log_half = -math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def wilcoxon_signed_rank_pvalue(deltas: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (exact DP for n_nz <= 20, continuity-corrected normal above)."""
    nz = [float(d) for d in deltas if abs(float(d)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0

    # Assign average ranks to |d|
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(nz[order[j]]) - abs(nz[order[i]])) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_plus = sum(ranks[idx] for idx in range(n) if nz[idx] > 0)
    w_minus = sum(ranks[idx] for idx in range(n) if nz[idx] < 0)
    w_obs = min(w_plus, w_minus)

    # Exact DP on doubled mid-ranks (always integers, handles ties exactly!) for n <= 20
    if n <= 20:
        doubled_ranks = [int(round(2.0 * r)) for r in ranks]
        max_sum = sum(doubled_ranks)
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for dr in doubled_ranks:
            for s in range(max_sum, dr - 1, -1):
                dp[s] += dp[s - dr]
        obs_int = int(round(2.0 * w_obs))
        total_ways = 1 << n
        p = 2.0 * sum(dp[: obs_int + 1]) / total_ways
        return min(1.0, p)

    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if tie_groups:
        var_w -= sum(t * (t * t - 1) for t in tie_groups) / 48.0
    if var_w <= 1e-12:
        return 1.0
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    return min(1.0, 2.0 * (1.0 - _norm_cdf(z)))


def _compute_metric_verdict(
    measure: Measure,
    delta_mean: float | None,
    ci_low: float | None,
    ci_high: float | None,
    p_or_q: float | None,
    worse: int,
    improved: int,
    changed: int,
) -> tuple[Literal["worse", "better", "leaning_worse", "leaning_better", "changed", "unchanged"], str | None]:
    if measure.better is None:
        if changed > 0 or (delta_mean is not None and abs(delta_mean) > float(measure.margin) + 1e-9):
            return "changed", None
        return "unchanged", None

    if delta_mean is None:
        if worse == improved:
            return "unchanged", None
        direction_is_better = improved > worse
        sig = p_or_q is not None and p_or_q < 0.05
        if direction_is_better:
            return ("better", None) if sig else ("leaning_better", _LEANING_VERDICT_NOTE)
        return ("worse", None) if sig else ("leaning_worse", _LEANING_VERDICT_NOTE)

    margin = float(measure.margin)
    if abs(delta_mean) <= margin + 1e-9 and worse == improved:
        return "unchanged", None

    if measure.kind == "number":
        want_positive = measure.better == "higher"
    elif measure.kind == "yes_no":
        want_positive = measure.better == "yes"
    else:
        want_positive = True

    signed_effect = delta_mean if want_positive else -delta_mean
    if abs(signed_effect) <= margin + 1e-9:
        if improved == worse:
            return "unchanged", None
        return ("leaning_better", _LEANING_VERDICT_NOTE) if improved > worse else ("leaning_worse", _LEANING_VERDICT_NOTE)

    ci_excludes_zero = (
        ci_low is not None and ci_high is not None and ((ci_low > 0.0 and ci_high > 0.0) or (ci_low < 0.0 and ci_high < 0.0))
    )
    is_sig = (p_or_q is not None and p_or_q < 0.05) and (ci_excludes_zero or ci_low is None) and abs(signed_effect) > margin
    if signed_effect > 0:
        return ("better", None) if is_sig else ("leaning_better", _LEANING_VERDICT_NOTE)
    return ("worse", None) if is_sig else ("leaning_worse", _LEANING_VERDICT_NOTE)


def apply_fdr_to_measures(measures: Sequence[Measure]) -> None:
    """Compute Benjamini-Hochberg FDR q-values across all metrics with finite p-values and refresh verdicts."""
    indexed = [
        (i, m.summary.p_value)
        for i, m in enumerate(measures)
        if m.summary.p_value is not None and math.isfinite(m.summary.p_value)
    ]
    k = len(indexed)
    if k == 0:
        return
    indexed.sort(key=lambda pair: pair[1])  # type: ignore[arg-type]
    q_vals = [1.0] * k
    running_min = 1.0
    for rank in range(k, 0, -1):
        p = float(indexed[rank - 1][1])  # type: ignore[arg-type]
        running_min = min(running_min, p * k / rank)
        q_vals[rank - 1] = min(1.0, running_min)
    for pos, (m_idx, _) in enumerate(indexed):
        m = measures[m_idx]
        s = m.summary
        s.q_value = round(q_vals[pos], 6)
        verdict, note = _compute_metric_verdict(
            m, s.delta_mean, s.ci_95_low, s.ci_95_high, s.q_value, s.worse, s.improved, s.changed
        )
        s.verdict = verdict
        s.verdict_note = note


def recompute_measure_summary(
    measure: Measure,
    prompts: Sequence[PromptDiffResult],
) -> MeasureSummary:
    """Recompute `change` on each stored value and aggregate `MeasureSummary` with paired statistics."""
    eligible_pids = [p.prompt_id for p in prompts if not p.error]
    eligible_set = set(eligible_pids)

    compared = 0
    worse = 0
    improved = 0
    same = 0
    changed = 0
    missing = 0

    a_nums: list[float] = []
    b_nums: list[float] = []
    a_yes = 0
    b_yes = 0
    yes_no_deltas: list[float] = []
    mcnemar_b = 0  # A=True, B=False (or A=better, B!=better)
    mcnemar_c = 0  # A=False, B=True (or A!=better, B=better)
    a_counts: dict[str, int] = dict.fromkeys(measure.choices or [], 0)
    b_counts: dict[str, int] = dict.fromkeys(measure.choices or [], 0)

    for pid, mv in measure.values.items():
        if pid not in eligible_set:
            mv.change = compare_measure_values(measure, mv.a, mv.b)

    for pid in eligible_pids:
        mv = measure.values.get(pid)
        val_a = mv.a if mv is not None else None
        val_b = mv.b if mv is not None else None

        if val_a is None:
            missing += 1
        if val_b is None:
            missing += 1

        if mv is not None:
            mv.change = compare_measure_values(measure, val_a, val_b)

        if val_a is not None and val_b is not None:
            compared += 1
            chg = compare_measure_values(measure, val_a, val_b)
            if chg == "worse":
                worse += 1
            elif chg == "better":
                improved += 1
            elif chg == "same":
                same += 1
            elif chg == "changed":
                changed += 1

            if measure.kind == "number":
                a_nums.append(float(val_a))  # type: ignore[arg-type]
                b_nums.append(float(val_b))  # type: ignore[arg-type]
            elif measure.kind == "yes_no":
                ba = val_a is True
                bb = val_b is True
                if ba:
                    a_yes += 1
                if bb:
                    b_yes += 1
                yes_no_deltas.append(float(int(bb) - int(ba)))
                if ba and not bb:
                    mcnemar_b += 1
                elif not ba and bb:
                    mcnemar_c += 1
            else:
                sa, sb = str(val_a), str(val_b)
                a_counts[sa] = a_counts.get(sa, 0) + 1
                b_counts[sb] = b_counts.get(sb, 0) + 1
                if measure.better is not None:
                    ba = sa == measure.better
                    bb = sb == measure.better
                    yes_no_deltas.append(float(int(bb) - int(ba)))
                    if ba and not bb:
                        mcnemar_b += 1
                    elif not ba and bb:
                        mcnemar_c += 1

    agg_a: float | dict[str, int] | None = None
    agg_b: float | dict[str, int] | None = None
    delta_mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    test_name: str | None = None

    if compared > 0:
        if measure.kind == "number":
            agg_a = round(sum(a_nums) / compared, 6)
            agg_b = round(sum(b_nums) / compared, 6)
            deltas = [b - a for a, b in zip(a_nums, b_nums)]
            delta_mean = round(sum(deltas) / compared, 6)
            ci = paired_bca_bootstrap_ci(deltas)
            if ci is not None:
                ci_low, ci_high = ci
            p_value = round(wilcoxon_signed_rank_pvalue(deltas), 6)
            test_name = "wilcoxon_signed_rank"
        elif measure.kind == "yes_no":
            agg_a = round(a_yes / compared, 6)
            agg_b = round(b_yes / compared, 6)
            delta_mean = round(agg_b - agg_a, 6)
            ci = paired_bca_bootstrap_ci(yes_no_deltas)
            if ci is not None:
                ci_low, ci_high = ci
            p_value = round(exact_mcnemar_pvalue(mcnemar_b, mcnemar_c), 6)
            test_name = "mcnemar_exact"
        else:
            agg_a = a_counts
            agg_b = b_counts
            if measure.better is not None and yes_no_deltas:
                delta_mean = round(sum(yes_no_deltas) / compared, 6)
                ci = paired_bca_bootstrap_ci(yes_no_deltas)
                if ci is not None:
                    ci_low, ci_high = ci
                p_value = round(exact_mcnemar_pvalue(mcnemar_b, mcnemar_c), 6)
                test_name = "mcnemar_exact"

    verdict, verdict_note = _compute_metric_verdict(measure, delta_mean, ci_low, ci_high, p_value, worse, improved, changed)

    summary = MeasureSummary(
        a=agg_a,
        b=agg_b,
        compared=compared,
        worse=worse,
        improved=improved,
        same=same,
        changed=changed,
        missing=missing,
        delta_mean=delta_mean,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        p_value=p_value,
        q_value=p_value,
        test_name=test_name,
        verdict=verdict,
        verdict_note=verdict_note,
    )
    measure.summary = summary
    return summary


def score_rule_measure(measure: Measure, prompts: Sequence[PromptDiffResult]) -> Measure:
    """Score a rule measure once across all non-error prompts and update its summary."""
    updated = measure.model_copy(deep=True)
    if updated.rule is not None:
        values: dict[str, MeasureValue] = {}
        for p in prompts:
            if p.error:
                continue
            val_a = score_rule_value(updated, p.text_a, p.stop_reason_a)
            val_b = score_rule_value(updated, p.text_b, p.stop_reason_b)
            if val_a is not None or val_b is not None:
                values[p.prompt_id] = MeasureValue(
                    a=val_a,
                    b=val_b,
                    change=compare_measure_values(updated, val_a, val_b),
                )
        updated.values = values
    recompute_measure_summary(updated, prompts)
    return updated


def apply_measures_to_bundle(
    bundle: RunBundle,
    measures: Sequence[Measure | dict[str, Any]] | None = None,
) -> RunBundle:
    """Attach (if provided) and score all rule measures once on `bundle`, updating every summary.

    Safe to call on completion of local runs, remote SSH runs, or results_diff runs; a bad rule
    or value never fails a finished run.
    """
    source = list(bundle.measures) if measures is None else [coerce_measure_spec(m) for m in measures]
    scored: list[Measure] = []
    for m in source:
        try:
            scored.append(score_rule_measure(m, bundle.prompts))
        except Exception:
            fallback = m.model_copy(deep=True)
            recompute_measure_summary(fallback, bundle.prompts)
            scored.append(fallback)
    bundle.measures = scored
    apply_fdr_to_measures(bundle.measures)
    return bundle


def answer_key(run_id: str, prompt_id: str, answer_text: str) -> str:
    """Opaque deterministic key hashing `(run_id, prompt_id, answer_text)` without revealing side."""
    payload = json.dumps([run_id, prompt_id, answer_text], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _prompt_plain_text(prompt: PromptDiffResult) -> str:
    if prompt.prompt_text:
        return prompt.prompt_text
    if prompt.original_prompt is not None:
        return prompt.original_prompt.display_prompt()
    return ""


def answers_to_score(
    bundle: RunBundle,
    names: Sequence[str] | None = None,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Return `(items, remaining)` of blind answers lacking a score for non-rule measures.

    When both sides of a prompt produced the same answer text (after stripping `<think>`), a single
    item is returned; scoring with its `key` populates both sides.
    """
    by_lower = {m.name.lower(): m for m in bundle.measures}
    if names is not None:
        selected: list[Measure] = []
        seen: set[str] = set()
        for raw_name in names:
            key = raw_name.strip().lower()
            if key not in by_lower:
                raise ValueError(f"Measure '{raw_name}' not found in run '{bundle.run_id}'.")
            if key not in seen:
                seen.add(key)
                m = by_lower[key]
                if m.rule is None:
                    selected.append(m)
    else:
        selected = [m for m in bundle.measures if m.rule is None]

    if not selected:
        return [], 0

    all_items: list[dict[str, Any]] = []
    for p in bundle.prompts:
        if p.error:
            continue
        ans_a = extract_answer_text(p.text_a)
        ans_b = extract_answer_text(p.text_b)
        prompt_text = _prompt_plain_text(p)

        if ans_a == ans_b:
            groups: list[tuple[str, str, tuple[Literal["a", "b"], ...]]] = [
                (answer_key(bundle.run_id, p.prompt_id, ans_a), ans_a, ("a", "b"))
            ]
        else:
            groups = [
                (answer_key(bundle.run_id, p.prompt_id, ans_a), ans_a, ("a",)),
                (answer_key(bundle.run_id, p.prompt_id, ans_b), ans_b, ("b",)),
            ]

        for k, ans, sides in groups:
            needed: list[str] = []
            for m in selected:
                mv = m.values.get(p.prompt_id)
                if mv is None or any(getattr(mv, s) is None for s in sides):
                    needed.append(m.name)
            if needed:
                all_items.append(
                    {
                        "key": k,
                        "prompt": prompt_text,
                        "answer": ans,
                        "measures": needed,
                    }
                )

    all_items.sort(key=lambda item: item["key"])
    page_size = max(0, int(limit))
    page = all_items[:page_size]
    remaining = max(0, len(all_items) - len(page))
    return page, remaining


def _validate_score_value(measure: Measure, raw_value: Any) -> MeasureScalar:
    """Validate and coerce one manually/agent-scored value against `measure`'s kind and scale/choices."""
    if raw_value is None:
        return None

    if measure.kind == "number":
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"expected a number for '{measure.name}', got {type(raw_value).__name__} ({raw_value!r})")
        if not math.isfinite(float(raw_value)):
            raise ValueError(f"number value for '{measure.name}' must be finite (got {raw_value!r})")
        if measure.scale is not None:
            low, high = measure.scale
            if float(raw_value) < float(low) or float(raw_value) > float(high):
                raise ValueError(f"value {raw_value} is outside scale [{low}, {high}] for '{measure.name}'")
        return raw_value

    if measure.kind == "yes_no":
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, str):
            norm = raw_value.strip().lower()
            if norm == "yes":
                return True
            if norm == "no":
                return False
        raise ValueError(f"expected true/false (or 'yes'/'no') for yes_no measure '{measure.name}', got {raw_value!r}")

    # choice
    if not isinstance(raw_value, str) or raw_value not in (measure.choices or []):
        raise ValueError(f"value {raw_value!r} is not in choices {measure.choices} for '{measure.name}'")
    return raw_value


def apply_measure_scores(
    bundle: RunBundle,
    rows: Sequence[dict[str, Any]],
) -> list[Measure]:
    """Validate every score row atomically and return the updated `Measure` list.

    Raises ValueError naming the 1-based row number and reason on any error without mutating `bundle`.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("Score rows must be a list of objects.")

    measures = [m.model_copy(deep=True) for m in bundle.measures]
    measure_by_lower = {m.name.lower(): m for m in measures}

    prompt_by_id = {p.prompt_id: p for p in bundle.prompts}
    key_targets: dict[str, list[tuple[str, Literal["a", "b"]]]] = {}
    for p in bundle.prompts:
        if p.error:
            continue
        for side, raw_text in (("a", p.text_a), ("b", p.text_b)):
            k = answer_key(bundle.run_id, p.prompt_id, extract_answer_text(raw_text))
            key_targets.setdefault(k, []).append((p.prompt_id, side))  # type: ignore[arg-type]

    # Phase 1: Validate every row before mutating any measure
    validated_ops: list[tuple[Measure, list[tuple[str, Literal["a", "b"]]], MeasureScalar, str | None]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx}: expected an object.")

        allowed_row_keys = {"measure", "metric", "value", "why", "key", "prompt_id", "side"}
        extra_keys = [k for k in row if k not in allowed_row_keys]
        if extra_keys:
            raise ValueError(f"Row {idx}: unknown field(s) {', '.join(repr(k) for k in extra_keys)}.")

        raw_mname = row.get("measure") if row.get("measure") is not None else row.get("metric")
        if not isinstance(raw_mname, str) or not raw_mname.strip():
            raise ValueError(f"Row {idx}: missing 'measure' name.")
        measure = measure_by_lower.get(raw_mname.strip().lower())
        if measure is None:
            raise ValueError(f"Row {idx}: measure '{raw_mname}' does not exist in run '{bundle.run_id}'.")
        if measure.rule is not None:
            raise ValueError(f"Row {idx}: measure '{measure.name}' has a rule and cannot be scored by hand.")

        if "value" not in row:
            raise ValueError(f"Row {idx}: missing 'value'.")
        try:
            clean_val = _validate_score_value(measure, row["value"])
        except ValueError as exc:
            raise ValueError(f"Row {idx}: {exc}.") from exc

        raw_why = row.get("why")
        why: str | None = None
        if raw_why is not None:
            if not isinstance(raw_why, str):
                raise ValueError(f"Row {idx}: 'why' must be a string.")
            why = raw_why

        has_key = row.get("key") is not None
        has_pid = row.get("prompt_id") is not None
        has_side = row.get("side") is not None
        if has_key and (has_pid or has_side):
            raise ValueError(f"Row {idx}: provide either 'key' or 'prompt_id' + 'side', not both.")
        if has_key:
            key = row["key"]
            if not isinstance(key, str) or key not in key_targets:
                raise ValueError(f"Row {idx}: unknown answer key '{key}'.")
            targets = key_targets[key]
        elif has_pid and has_side:
            pid = str(row["prompt_id"])
            side = row["side"]
            if side not in ("a", "b"):
                raise ValueError(f"Row {idx}: 'side' must be 'a' or 'b', got {side!r}.")
            prompt = prompt_by_id.get(pid)
            if prompt is None:
                raise ValueError(f"Row {idx}: unknown prompt_id '{pid}'.")
            if prompt.error:
                raise ValueError(f"Row {idx}: prompt '{pid}' failed with an error and cannot be scored.")
            targets = [(pid, side)]
        else:
            raise ValueError(f"Row {idx}: provide 'key' or both 'prompt_id' and 'side'.")

        validated_ops.append((measure, targets, clean_val, why))

    # Phase 2: Apply all validated operations and recompute affected summaries
    touched: set[str] = set()
    for measure, targets, clean_val, why in validated_ops:
        touched.add(measure.name.lower())
        for pid, side in targets:
            mv = measure.values.get(pid)
            if mv is None:
                mv = MeasureValue()
                measure.values[pid] = mv
            if side == "a":
                mv.a = clean_val
                mv.why_a = why or ""
            else:
                mv.b = clean_val
                mv.why_b = why or ""
            if mv.a is None and mv.b is None and not mv.why_a and not mv.why_b:
                measure.values.pop(pid, None)
            else:
                mv.change = compare_measure_values(measure, mv.a, mv.b)

    for m in measures:
        if m.name.lower() in touched:
            recompute_measure_summary(m, bundle.prompts)
    apply_fdr_to_measures(measures)

    return measures
