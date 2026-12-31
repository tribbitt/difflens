"""`measure`: say what to look for in the answers of a run, and score it."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import typer

from difflens import EXIT_USAGE_ERROR
from difflens.cli.errors import fail, load_run_or_fail, reported_errors
from difflens.cli.output import (
    command_line,
    console,
    emit_json,
    measure_line,
    measure_summaries,
)
from difflens.measures import answers_to_score, parse_measure
from difflens.schemas import RunBundle, StructuredError, wrap_untrusted
from difflens.storage import get_store

_RANGE_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:-|to)\s*(-?\d+(?:\.\d+)?)\s*$")


def _parse_scale(text: str) -> list[float]:
    match = _RANGE_RE.match(text)
    if match is None:
        raise ValueError(f"--scale needs a low and a high number, such as 1-5, not '{text}'.")
    return [float(n) if "." in n else int(n) for n in match.groups()]


def _next_actions(bundle: RunBundle) -> list[str]:
    actions = [command_line("show", bundle.run_id, "--json")]
    if any(m.rule is None and m.summary.missing for m in bundle.measures):
        actions.insert(0, command_line("measure", "next", bundle.run_id, "--json"))
    return actions


def _report(bundle: RunBundle, names: set[str] | None = None, *, json_output: bool, **fields: Any) -> None:
    """Print the measures that a command changed, or all of them."""
    changed = [m for m in bundle.measures if names is None or m.name.casefold() in names]
    if json_output:
        emit_json(
            {
                "ok": True,
                "run_id": bundle.run_id,
                **fields,
                "measures": measure_summaries(changed),
                "next_actions": _next_actions(bundle),
            }
        )
        return
    for m in changed:
        console.print(f"  {measure_line(m)}", markup=False, soft_wrap=True)
    if any(m.rule is None and m.summary.missing for m in bundle.measures):
        console.print(f"  Next: {command_line('measure', 'next', bundle.run_id)}", markup=False, soft_wrap=True)


def cmd_add(
    run_id: str = typer.Argument(..., help="Run ID to measure."),
    name: str = typer.Argument(..., help="Short name, such as `polite`."),
    rule: str | None = typer.Option(
        None,
        "--rule",
        help="Score the text by rule: words, characters, count:REGEX, number:REGEX, json, no_loop, contains:TEXT, "
        "not_contains:TEXT, or regex:REGEX.",
    ),
    ask: str | None = typer.Option(
        None, "--ask", help="A question that you or an agent answers for each answer. Yes or no by default."
    ),
    scale: str | None = typer.Option(None, "--scale", help="Answer --ask with a number in this range, such as 1-5."),
    choices: str | None = typer.Option(None, "--choices", help="Answer --ask with one of these labels, separated by commas."),
    better: str | None = typer.Option(
        None, "--better", help="higher, lower, yes, no, or a label. Leave out if neither is better."
    ),
    margin: float | None = typer.Option(None, "--margin", help="Count a difference up to this number as the same."),
    replace: bool = typer.Option(False, "--replace", help="Replace a measure with the same name, and drop its scores."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Add a measure to a run that is done. With neither --rule nor --ask, the scores come from your own script."""
    with reported_errors(json_output=json_output):
        store = get_store()
        load_run_or_fail(store, run_id, json_output=json_output)
        spec: dict[str, Any] = {"name": name, "rule": rule, "ask": ask, "better": better, "margin": margin}
        try:
            if scale is not None:
                spec["scale"] = _parse_scale(scale)
            if choices is not None:
                spec["choices"] = [label.strip() for label in choices.split(",") if label.strip()]
            measure = parse_measure({key: value for key, value in spec.items() if value is not None})
            bundle = store.add_measures(run_id, [measure], replace=replace)
        except ValueError as exc:
            fail(
                StructuredError(error_code="USAGE_ERROR", message=str(exc)),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command="difflens measure add --help",
            )
        _report(bundle, {measure.name.casefold()}, json_output=json_output, added=measure.name)


def cmd_next(
    run_id: str = typer.Argument(..., help="Run ID to score."),
    name: str | None = typer.Argument(None, help="Only this measure."),
    limit: int = typer.Option(20, "--limit", min=1, max=200, help="How many answers to get."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Get answers that still need a score. It does not say which model wrote them."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)
        if name is not None:
            _require_measure(bundle, name, json_output=json_output)
        items, remaining = answers_to_score(bundle, [name] if name is not None else None, limit=limit)
        wanted = {measure for item in items for measure in item["measures"]}
        questions = [
            {
                "measure": m.name,
                **{k: v for k in ("ask", "kind", "scale", "choices") if (v := getattr(m, k)) is not None},
            }
            for m in bundle.measures
            if m.name in wanted
        ]
        if json_output:
            save = command_line("measure", "score", run_id, "scores.jsonl", "--json")
            emit_json(
                {
                    "ok": True,
                    "run_id": run_id,
                    "questions": questions,
                    "answers": [
                        {**item, "prompt": wrap_untrusted(item["prompt"]), "answer": wrap_untrusted(item["answer"])}
                        for item in items
                    ],
                    "remaining": remaining,
                    "score_format": 'One JSON object on each line: {"key": "...", "measure": "...", "value": ..., "why": "..."}',
                    "next_actions": [save] if items else [command_line("show", run_id, "--json")],
                }
            )
            return
        if not items:
            console.print("Every answer has a score.")
            return
        for q in questions:
            how = "yes or no" if q["kind"] == "yes_no" else ", ".join(q.get("choices") or []) or "a number"
            if q.get("scale"):
                how = f"{q['scale'][0]:g} to {q['scale'][1]:g}"
            console.print(f"{q['measure']} ({how}): {q.get('ask') or 'scored by a script'}", markup=False, soft_wrap=True)
        for item in items:
            console.print(f"\n[bold]{item['key']}[/bold] needs {len(item['measures'])}: ", end="")
            console.print(", ".join(item["measures"]), markup=False)
            console.print(f"  Prompt: {item['prompt']}\n  Answer: {item['answer']}", markup=False, soft_wrap=True)
        console.print(
            f"\n{remaining} more after these. Score them in the app: difflens open {run_id}", markup=False, soft_wrap=True
        )


def _read_scores(source: str) -> list[Any]:
    """Read JSON Lines, or one JSON list, from a file or from standard input."""
    text = sys.stdin.read() if source == "-" else Path(source).expanduser().read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return json.loads(text)
    rows: list[Any] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {number} is not valid JSON: {exc.msg}.") from exc
    return rows


def cmd_score(
    run_id: str = typer.Argument(..., help="Run ID to score."),
    source: str = typer.Argument(..., metavar="FILE", help="JSON Lines with the scores, or - for standard input."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Save scores. Each line has a `measure` and a `value`, and the `key` from `measure next` or a `prompt_id` and a `side`."""
    with reported_errors(json_output=json_output):
        store = get_store()
        load_run_or_fail(store, run_id, json_output=json_output)
        try:
            rows = _read_scores(source)
            bundle = store.score_measures(run_id, rows)
        except (ValueError, OSError) as exc:
            fail(
                StructuredError(error_code="SCORES_NOT_SAVED", message=f"No score was saved. {exc}"),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command=command_line("measure", "next", run_id, "--json"),
            )
        _report(bundle, {row["measure"].strip().casefold() for row in rows}, json_output=json_output, saved=len(rows))


def cmd_remove(
    run_id: str = typer.Argument(..., help="Run ID."),
    name: str = typer.Argument(..., help="Name of the measure."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Remove a measure and its scores from a run."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)
        _require_measure(bundle, name, json_output=json_output)
        store.remove_measure(run_id, name)
        _report(store.load_run(run_id), json_output=json_output, removed=name)


def _require_measure(bundle: RunBundle, name: str, *, json_output: bool) -> None:
    names = [m.name for m in bundle.measures]
    if name.casefold() in (n.casefold() for n in names):
        return
    has = f"It has: {', '.join(names)}." if names else "It has no measures."
    fail(
        StructuredError(error_code="NOT_FOUND", message=f"Run '{bundle.run_id}' has no measure '{name}'. {has}"),
        EXIT_USAGE_ERROR,
        json_output=json_output,
        suggested_command=command_line("show", bundle.run_id, "--json"),
        available_measures=names,
    )
