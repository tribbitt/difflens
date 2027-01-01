"""What the commands print: JSON for agents and scripts, and tables for people."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from difflens.schemas import (
    Measure,
    PromptDiffResult,
    RunBundle,
    wrap_untrusted,
)
from difflens.storage import RunStore

console = Console(stderr=False)
err_console = Console(stderr=True)


def emit_json(payload: Any) -> None:
    """Write strictly valid JSON to stdout without Rich ANSI formatting. A pipe gets it without indentation."""
    indent = 2 if sys.stdout.isatty() else None
    sys.stdout.write(json.dumps(payload, indent=indent, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def truncate_words(text: str, max_words: int = 40, max_chars: int = 240) -> str:
    s = text.strip()
    if not s:
        return ""
    words = s.split()
    truncated = False
    if len(words) > max_words:
        s = " ".join(words[:max_words])
        truncated = True
    if len(s) > max_chars:
        s = s[:max_chars].rstrip()
        truncated = True
    return f"{s}..." if truncated else s


def command_line(*words: object) -> str:
    """Build a `difflens` command line that a shell can run as it is."""
    return shlex.join(["difflens", *(str(w) for w in words)])


def lockstep_side(p: PromptDiffResult) -> str:
    return p.lockstep_source if p.lockstep_source in {"a", "b"} else "b"


def top_token_ref(p: PromptDiffResult) -> str | None:
    """Return the token to look at first: one with saved internals, else the one with the highest KL."""
    if p.internals:
        return next(iter(p.internals))
    if p.lockstep_tokens:
        peak = max(p.lockstep_tokens, key=lambda t: t.kl)
        return f"{p.prompt_id}.{lockstep_side(p)}.t{peak.pos}"
    return None


def run_next_actions(
    run_id: str, status: str, prompts: list[PromptDiffResult] | None = None, *, needs_scores: bool = False
) -> list[str]:
    """Commands that make sense after a look at this run. `prompts` is in triage order."""
    if status in {"queued", "running"}:
        return [command_line("wait", run_id, "--timeout", 100, "--json"), command_line("status", run_id, "--json")]
    if not prompts:
        return [command_line("show", run_id, "--json")]
    actions = [command_line("measure", "next", run_id, "--json")] if needs_scores else []
    actions.append(command_line("show", run_id, prompts[0].prompt_id, "--json"))
    top_with_internals = next((p for p in prompts if p.internals), None)
    if top_with_internals is not None:
        actions.append(command_line("show", run_id, top_token_ref(top_with_internals), "--lens", "--json"))
    return actions


def _measured(measure: Measure, value: Any) -> str:
    """The value of one side, for a person: a mean, a share of yes, or the count of each label."""
    if value is None:
        return "-"
    if isinstance(value, dict):
        return ", ".join(f"{label} {count}" for label, count in value.items() if count) or "-"
    return f"{value:.0%} yes" if measure.kind == "yes_no" else f"{value:.4g}"


def measure_line(measure: Measure) -> str:
    """One measure in a line, such as `polite: 4.2 -> 3.1, worse on 9 of 15, better on 2`."""
    s = measure.summary
    parts = []
    if s.compared:
        moved = [f"{word} on {n}" for word, n in (("worse", s.worse), ("better", s.improved), ("different", s.changed)) if n]
        moved[:1] = [f"{moved[0]} of {s.compared}"] if moved else [f"the same on all {s.compared}"]
        parts = [f"{_measured(measure, s.a)} -> {_measured(measure, s.b)}", *moved]
    if s.missing:
        parts.append(f"{s.missing} without a {'score' if measure.rule is None else 'value'}")
    return f"{measure.name}: {', '.join(parts) or 'nothing to compare'}"


def measure_summaries(measures: list[Measure], top_n: int = 5) -> list[dict[str, Any]]:
    """Each measure with its totals, and the prompts to look at first."""
    out = []
    for m in measures:
        spec = m.model_dump(exclude={"values", "summary"}, exclude_none=True)
        moved = [pid for change in ("worse", "changed") for pid, v in m.values.items() if v.change == change]
        out.append({**spec, "summary": m.summary.model_dump(), "moved_prompt_ids": moved[:top_n]})
    return out


def prompt_measures(bundle: RunBundle, prompt_id: str) -> dict[str, Any]:
    return {m.name: m.values[prompt_id].model_dump() for m in bundle.measures if prompt_id in m.values}


def _build_divergence_window(p: PromptDiffResult, max_tokens: int = 40) -> dict[str, Any]:
    """Build a strictly bounded (~40 token) divergence window wrapped in untrusted envelopes."""
    if p.lockstep_tokens:
        side = lockstep_side(p)
        anchor_idx = 0
        for idx, tok in enumerate(p.lockstep_tokens):
            if tok.is_confident_flip:
                anchor_idx = idx
                break
        else:
            for idx, tok in enumerate(p.lockstep_tokens):
                if tok.is_rank1_flip:
                    anchor_idx = idx
                    break
            else:
                anchor_idx = max(range(len(p.lockstep_tokens)), key=lambda i: p.lockstep_tokens[i].kl)

        start = max(0, anchor_idx - 10)
        end = min(len(p.lockstep_tokens), start + max_tokens)
        window_tokens = p.lockstep_tokens[start:end]
        anchor = p.lockstep_tokens[anchor_idx]
        window_text = "".join(t.token_text for t in window_tokens)
        if len(window_text) > 280:
            window_text = window_text[:280] + "..."
        return {
            "anchor_pos": anchor.pos,
            "anchor_token_ref": f"{p.prompt_id}.{side}.t{anchor.pos}",
            "anchor_kl": round(anchor.kl, 4),
            "top1_a": wrap_untrusted(anchor.top1_text_a),
            "top1_b": wrap_untrusted(anchor.top1_text_b),
            "window_tokens": len(window_tokens),
            "window_text": wrap_untrusted(window_text),
        }

    return {
        "snippet_a": wrap_untrusted(truncate_words(p.text_a, max_words=max_tokens)),
        "snippet_b": wrap_untrusted(truncate_words(p.text_b, max_words=max_tokens)),
    }


def format_run_summary_json(
    bundle: RunBundle,
    store: RunStore,
    *,
    top_n: int = 5,
    offset: int = 0,
    status_filter: str = "all",
    include_annotations: bool = False,
) -> dict[str, Any]:
    """Produce a compact, bounded agent-friendly JSON summary of a RunBundle."""
    from difflens.checks import _prompt_status_key

    sorted_prompts = sorted(bundle.prompts, key=lambda x: x.triage_score, reverse=True)
    if status_filter != "all":
        sorted_prompts = [p for p in sorted_prompts if _prompt_status_key(p) == status_filter]
    sliced = sorted_prompts[offset : offset + top_n]
    top_items: list[dict[str, Any]] = []
    for p in sliced:
        top_items.append(
            {
                "prompt_id": p.prompt_id,
                "tag": p.tag,
                "category": p.category,
                "check_delta": p.check_delta,
                "passed_a": p.passed_a,
                "passed_b": p.passed_b,
                "stop_reason_a": p.stop_reason_a,
                "stop_reason_b": p.stop_reason_b,
                "confident_flips": p.confident_flips,
                "rank1_flips": p.rank1_flips,
                "top1_flips": p.top1_flips if p.top1_flips is not None else p.rank1_flips,
                "mean_kl": round(p.mean_kl, 4),
                "mean_kl_ab": round(p.mean_kl_ab if p.mean_kl_ab is not None else p.mean_kl, 4),
                "mean_kl_ba": round(p.mean_kl_ba, 4),
                "mean_js": round(p.mean_js, 4),
                "mean_delta_h": round(p.mean_delta_h, 4),
                "max_kl": round(p.max_kl, 4),
                "calibrated_divergence": round(p.calibrated_divergence, 4),
                "triage_tier": p.triage_tier,
                "triage_score": p.triage_score,
                "top_token_ref": top_token_ref(p),
                "divergence_window": _build_divergence_window(p, max_tokens=40),
            }
        )

    m_summaries = measure_summaries(bundle.measures)
    summary_dump: dict[str, Any] | None = None
    if bundle.summary is not None:
        summary_dump = bundle.summary.model_dump(exclude={"shift_ledger"})
        if summary_dump.get("nmf_factors"):
            summary_dump["nmf_factors"] = wrap_nmf_factors(summary_dump["nmf_factors"])
    out: dict[str, Any] = {
        "schema_version": bundle.schema_version,
        "run_id": bundle.run_id,
        "mode": bundle.mode,
        "status": bundle.status,
        "model_a": bundle.model_a.raw,
        "model_b": bundle.model_b.raw,
        "verdict": bundle.verdict,
        "estimation": bundle.estimation.model_dump(),
        "summary": summary_dump,
        "metrics": m_summaries,
        "measures": m_summaries,
        "coverage": bundle.coverage.model_dump(exclude={"unmatched"}),
        "untested_note": bundle.coverage.untested_note,
        "noise_floor_kl": round(bundle.noise_floor_kl, 5),
        "top_prompts": top_items,
        "total_matching_prompts": len(sorted_prompts),
        "failed_prompts": dict([(p.prompt_id, p.error) for p in sorted_prompts if p.error][:10]),
        "total_prompts_omitted": max(0, len(sorted_prompts) - len(top_items)),
        "run_file": str(store.run_file(bundle.run_id)),
        # The report is a file outside the store, so it can be gone.
        "html_report_path": (
            bundle.html_report_path if bundle.html_report_path and Path(bundle.html_report_path).is_file() else None
        ),
        "has_weights_diff": bundle.has_weights_diff,
        "annotations_count": len(bundle.annotations),
        "next_actions": run_next_actions(
            bundle.run_id,
            bundle.status,
            sorted_prompts,
            needs_scores=any(m.rule is None and m.summary.missing for m in bundle.measures),
        ),
    }
    if include_annotations:
        out["annotations"] = [a.model_dump() for a in bundle.annotations]
    if bundle.error is not None:
        out["error"] = bundle.error.model_dump()
    return out


def print_run_summary(
    bundle: RunBundle,
    store: RunStore,
    *,
    limit: int = 10,
    offset: int = 0,
    status_filter: str = "all",
) -> None:
    from difflens.checks import _prompt_status_key

    cov = bundle.coverage
    border = "red" if cov.regressions_total > 0 else "green"
    div_line = ""
    if bundle.summary and bundle.summary.divergences.total_tokens_scored > 0:
        d = bundle.summary.divergences
        fci_s = f" | FCI={d.forking_concentration_index:.2f}" if d.forking_concentration_index is not None else ""
        div_line = (
            f"\nKL(A||B)={d.mean_kl_ab:.3f} | KL(B||A)={d.mean_kl_ba:.3f} | JS={d.mean_js:.3f} | "
            f"ΔH={d.mean_delta_h:+.3f} nats | top-1 flips={d.top1_flip_rate:.1%}{fci_s}"
        )
    console.print(
        Panel(
            f"[bold]{rich_escape(bundle.verdict or 'No verdict')}[/bold]\n"
            f"Run: [cyan]{rich_escape(bundle.run_id)}[/cyan] | Mode: {rich_escape(bundle.mode)} | Status: {rich_escape(bundle.status)}\n"
            f"A: {rich_escape(bundle.model_a.raw)}\nB: {rich_escape(bundle.model_b.raw)}{div_line}\n"
            f"[dim]{rich_escape(cov.untested_note)}[/dim]",
            title="DiffLens Verdict",
            border_style=border,
        )
    )
    for m in bundle.measures:
        verdict_tag = f" [{m.summary.verdict}]" if m.summary.verdict else ""
        console.print(f"{measure_line(m)}{verdict_tag}", markup=False, soft_wrap=True)

    table = Table(title="Top Triaged Prompts")
    table.add_column("ID", style="cyan")
    table.add_column("Tag")
    table.add_column("Checks")
    table.add_column("Stop A/B")
    table.add_column("Conf/Top-1 Flips", justify="right")
    table.add_column("KL(A||B)/JS", justify="right")
    table.add_column("ΔH", justify="right")
    table.add_column("Score", justify="right")

    ordered = sorted(bundle.prompts, key=lambda x: x.triage_score, reverse=True)
    if status_filter != "all":
        ordered = [p for p in ordered if _prompt_status_key(p) == status_filter]
    for p in ordered[offset : offset + limit]:
        delta_style = "red" if p.check_delta == "pass->fail" else ("green" if p.check_delta == "fail->pass" else "white")
        top1_f = p.top1_flips if p.top1_flips is not None else p.rank1_flips
        table.add_row(
            rich_escape(p.prompt_id),
            rich_escape(p.tag),
            f"[{delta_style}]{rich_escape(p.check_delta)}[/{delta_style}]",
            f"{rich_escape(p.stop_reason_a)}/{rich_escape(p.stop_reason_b)}",
            f"{p.confident_flips}/{top1_f}",
            f"{(p.mean_kl_ab if p.mean_kl_ab is not None else p.mean_kl):.3f}/{p.mean_js:.3f}",
            f"{p.mean_delta_h:+.2f}",
            f"{p.triage_score:.1f}",
        )
    console.print(table)
    console.print(
        f"[dim]Bundle: {rich_escape(str(store.run_file(bundle.run_id)))} | "
        f"Open UI: difflens open {rich_escape(bundle.run_id)}[/dim]"
    )


def _wrap_lens_point(pt_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(pt_dict)
    if out.get("top_promoted_token") is not None:
        out["top_promoted_token"] = wrap_untrusted(str(out["top_promoted_token"]))
    if out.get("top_demoted_token") is not None:
        out["top_demoted_token"] = wrap_untrusted(str(out["top_demoted_token"]))
    return out


def wrap_internals(int_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(int_dict)
    out["token_a_text"] = wrap_untrusted(str(out.get("token_a_text", "")))
    out["token_b_text"] = wrap_untrusted(str(out.get("token_b_text", "")))
    out["top_k_delta"] = [
        {**item, "token_text": wrap_untrusted(str(item.get("token_text", "")))} for item in (out.get("top_k_delta") or [])
    ]
    out["delta_logit_lens"] = [_wrap_lens_point(pt) for pt in (out.get("delta_logit_lens") or [])]
    return out


def _wrap_token_diff_list(tokens: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    wrapped: list[dict[str, Any]] = []
    for tok in tokens or []:
        t_out = dict(tok)
        t_out["token_text"] = wrap_untrusted(str(t_out.get("token_text", "")))
        t_out["top1_text_a"] = wrap_untrusted(str(t_out.get("top1_text_a", "")))
        t_out["top1_text_b"] = wrap_untrusted(str(t_out.get("top1_text_b", "")))
        t_out["top_k_a"] = [
            {**c, "token_text": wrap_untrusted(str(c.get("token_text", "")))} for c in (t_out.get("top_k_a") or [])
        ]
        t_out["top_k_b"] = [
            {**c, "token_text": wrap_untrusted(str(c.get("token_text", "")))} for c in (t_out.get("top_k_b") or [])
        ]
        if t_out.get("top_k_union"):
            t_out["top_k_union"] = [
                {**c, "token_text": wrap_untrusted(str(c.get("token_text", "")))} for c in (t_out.get("top_k_union") or [])
            ]
        wrapped.append(t_out)
    return wrapped


def wrap_shift_ledger(ledger: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(ledger, dict):
        return ledger
    out = dict(ledger)
    for key in ("promoted_tokens", "suppressed_tokens"):
        out[key] = [{**e, "token_text": wrap_untrusted(str(e.get("token_text", "")))} for e in (out.get(key) or [])]
    for key in ("promoted_ngrams", "suppressed_ngrams"):
        out[key] = [{**e, "ngram": wrap_untrusted(str(e.get("ngram", "")))} for e in (out.get(key) or [])]
    return out


def wrap_nmf_factors(factors: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    wrapped: list[dict[str, Any]] = []
    for f in factors or []:
        f_out = dict(f)
        if "label" in f_out and f_out["label"] is not None:
            f_out["label"] = wrap_untrusted(str(f_out["label"]))
        if f_out.get("top_tokens"):
            f_out["top_tokens"] = [
                {**t, "token_text": wrap_untrusted(str(t.get("token_text", "")))}
                if isinstance(t, dict)
                else wrap_untrusted(str(t))
                for t in f_out["top_tokens"]
            ]
        wrapped.append(f_out)
    return wrapped


def wrap_bundle(bundle: RunBundle) -> dict[str, Any]:
    """Return full RunBundle dict with all untrusted prompt/model/token strings wrapped."""
    data = bundle.model_dump()
    if isinstance(data.get("summary"), dict):
        s_out = dict(data["summary"])
        if s_out.get("shift_ledger") is not None:
            s_out["shift_ledger"] = wrap_shift_ledger(s_out["shift_ledger"])
        if s_out.get("nmf_factors"):
            s_out["nmf_factors"] = wrap_nmf_factors(s_out["nmf_factors"])
        data["summary"] = s_out
    if data.get("prompt_index"):
        data["prompt_index"] = [
            {
                **row,
                "title": wrap_untrusted(str(row.get("title", ""))),
                "prompt_text": wrap_untrusted(str(row.get("prompt_text", ""))),
            }
            for row in data["prompt_index"]
        ]
    wrapped_prompts: list[dict[str, Any]] = []
    for pd in data.get("prompts") or []:
        p_out = dict(pd)
        if p_out.get("original_prompt") is not None:
            orig = dict(p_out["original_prompt"])
            if orig.get("prompt") is not None:
                orig["prompt"] = wrap_untrusted(str(orig["prompt"]))
            if orig.get("messages"):
                orig["messages"] = [{**m, "content": wrap_untrusted(str(m.get("content", "")))} for m in orig["messages"]]
            p_out["original_prompt"] = orig
        p_out["prompt_text"] = wrap_untrusted(str(p_out.get("prompt_text", "")))
        p_out["text_a"] = wrap_untrusted(str(p_out.get("text_a", "")))
        p_out["text_b"] = wrap_untrusted(str(p_out.get("text_b", "")))
        if p_out.get("rendered_prompt_a") is not None:
            p_out["rendered_prompt_a"] = wrap_untrusted(str(p_out["rendered_prompt_a"]))
        if p_out.get("rendered_prompt_b") is not None:
            p_out["rendered_prompt_b"] = wrap_untrusted(str(p_out["rendered_prompt_b"]))
        p_out["segments_a"] = [
            {**seg, "text": wrap_untrusted(str(seg.get("text", "")))} for seg in (p_out.get("segments_a") or [])
        ]
        p_out["segments_b"] = [
            {**seg, "text": wrap_untrusted(str(seg.get("text", "")))} for seg in (p_out.get("segments_b") or [])
        ]
        p_out["lockstep_tokens"] = _wrap_token_diff_list(p_out.get("lockstep_tokens"))
        p_out["lockstep_a"] = _wrap_token_diff_list(p_out.get("lockstep_a"))
        p_out["lockstep_b"] = _wrap_token_diff_list(p_out.get("lockstep_b"))
        p_out["rollouts_a"] = [{**r, "text": wrap_untrusted(str(r.get("text", "")))} for r in (p_out.get("rollouts_a") or [])]
        p_out["rollouts_b"] = [{**r, "text": wrap_untrusted(str(r.get("text", "")))} for r in (p_out.get("rollouts_b") or [])]
        p_out["internals"] = {k: wrap_internals(v) for k, v in (p_out.get("internals") or {}).items()}
        wrapped_prompts.append(p_out)
    data["prompts"] = wrapped_prompts
    return data
