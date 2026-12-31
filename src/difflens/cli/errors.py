"""How a command fails: one JSON envelope or one message, with a command that can help."""

from __future__ import annotations

import difflib
import re
import shlex
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NoReturn

import typer
from rich.markup import escape as rich_escape
from typer.core import TyperGroup

from difflens import (
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
)
from difflens.cli.output import (
    command_line,
    emit_json,
    err_console,
    lockstep_side,
)
from difflens.errors import classify_exception
from difflens.schemas import (
    PromptDiffResult,
    RunBundle,
    StructuredError,
)
from difflens.storage import RunStore

_SUGGESTED_COMMANDS = {
    "RUN_NOT_FOUND": "difflens list --json",
    "GPU_LEASE_CONFLICT": "difflens status --json",
}


def error_payload(
    err: StructuredError,
    *,
    suggested_command: str | None = None,
    next_actions: list[str] | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Build the JSON error envelope. Every command that fails uses these top-level keys."""
    suggested = suggested_command or _SUGGESTED_COMMANDS.get(err.error_code)
    actions = [suggested] if suggested else []
    return {
        "ok": False,
        "error_code": err.error_code,
        "message": err.message,
        "suggested_command": suggested,
        "next_actions": actions + [a for a in next_actions or [] if a not in actions],
        "remedies": [r.model_dump() for r in err.remedies],
        **fields,
        "error": err.model_dump(),
    }


def emit_error(err: StructuredError, *, json_output: bool, **envelope: Any) -> None:
    """Report a failure. `envelope` takes the keyword arguments of `error_payload`."""
    payload = error_payload(err, **envelope)
    if json_output:
        emit_json(payload)
    else:
        err_console.print(f"[bold red]{rich_escape(err.error_code)}[/bold red]: {rich_escape(err.message)}")
        for rem in err.remedies:
            tag = "[green]preserves measurement[/green]" if rem.preserves_measurement else "[yellow]changes measurement[/yellow]"
            err_console.print(f"  - {rich_escape(rem.flag)} ({tag}): {rich_escape(rem.note)}")
        for key in ("available_prompt_ids", "available_token_refs"):
            if payload.get(key):
                err_console.print(f"  {key}: {', '.join(payload[key])}", markup=False, soft_wrap=True)
        if payload["suggested_command"]:
            err_console.print(f"  Try: {payload['suggested_command']}", markup=False, soft_wrap=True)


def fail(err: StructuredError, code: int, *, json_output: bool, **envelope: Any) -> NoReturn:
    emit_error(err, json_output=json_output, **envelope)
    raise typer.Exit(code)


@contextmanager
def reported_errors(*, json_output: bool) -> Iterator[None]:
    """Report any exception of a command, and end it with the exit code that fits."""
    try:
        yield
    except typer.Exit:
        raise
    except Exception as exc:
        fail(*classify_exception(exc), json_output=json_output)


def is_regression_breach(bundle: RunBundle) -> bool:
    """Tell if `--fail-on-regression` ends with exit code 10."""
    return (
        bundle.coverage.guard_regressions > bundle.thresholds.max_guard_regressions
        # A prompt with no valid result cannot show that nothing broke.
        or bundle.coverage.non_finite_prompts > 0
        or bundle.coverage.failed_prompts > 0
    )


class JsonErrorGroup(TyperGroup):
    """Reports a wrong command line as the JSON error envelope when `--json` is present."""

    def main(self, args: Any = None, **kwargs: Any) -> Any:
        argv = list(sys.argv[1:] if args is None else args)
        if "--json" not in argv or not kwargs.pop("standalone_mode", True):
            return super().main(args, **kwargs)
        try:
            code = super().main(argv, standalone_mode=False, **kwargs)
        except typer.Abort:
            sys.exit(EXIT_RUNTIME_ERROR)
        except Exception as exc:
            if not hasattr(exc, "format_message"):  # only parser errors have it
                raise
            _emit_parser_error(exc)
            sys.exit(EXIT_USAGE_ERROR)
        sys.exit(code if isinstance(code, int) else EXIT_OK)


def _emit_parser_error(exc: Any) -> None:
    """Report an unknown command, an unknown flag, or a missing argument as JSON."""
    ctx = getattr(exc, "ctx", None)
    words: list[str] = []
    while ctx is not None and ctx.parent is not None:
        words.insert(0, ctx.info_name)
        ctx = ctx.parent
    message = exc.format_message()
    meant = re.search(r"No such command .* Did you mean '([\w-]+)'", message)
    if getattr(getattr(exc, "param", None), "name", None) == "run_id" or (meant and meant.group(1) in {"list", "runs"}):
        suggested = "difflens list --json"
    elif meant:
        suggested = command_line(*words, meant.group(1), "--help")
    else:
        suggested = command_line(*words, "--help")
    emit_error(
        StructuredError(error_code="USAGE_ERROR", message=message),
        json_output=True,
        suggested_command=suggested,
        next_actions=["difflens list --json", "difflens skill"],
    )


def fail_run_not_found(store: RunStore, run_id: str, *, json_output: bool) -> NoReturn:
    recent = [str(row["run_id"]) for row in store.list_run_summaries(limit=5)]
    fail(
        StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
        EXIT_RUNTIME_ERROR,
        json_output=json_output,
        available_run_ids=recent,
    )


def load_run_or_fail(store: RunStore, run_id: str, *, json_output: bool) -> RunBundle:
    try:
        return store.load_run(run_id)
    except FileNotFoundError:
        fail_run_not_found(store, run_id, json_output=json_output)


def fail_ref_not_found(
    bundle: RunBundle,
    ref: str,
    message: str,
    *,
    json_output: bool,
    prompt: PromptDiffResult | None = None,
    suggested_command: str | None = None,
) -> NoReturn:
    """Report a prompt ID or token ref that the run does not have, with the ones that it has."""
    ranked = sorted(bundle.prompts, key=lambda p: p.triage_score, reverse=True)
    prompt_ids = [p.prompt_id for p in ranked]
    prompts_to_show = [prompt] if prompt is not None else ranked
    per_prompt: list[list[str]] = []
    for p in prompts_to_show:
        by_kl = sorted(p.lockstep_tokens, key=lambda t: t.kl, reverse=True)[:10]
        refs = list(dict.fromkeys([*p.internals, *(f"{p.prompt_id}.{lockstep_side(p)}.t{t.pos}" for t in by_kl)]))
        if refs:
            per_prompt.append(refs)
    token_refs: list[str] = []
    idx = 0
    while len(token_refs) < 10 and per_prompt:
        progressed = False
        for refs in per_prompt:
            if idx < len(refs):
                token_refs.append(refs[idx])
                progressed = True
                if len(token_refs) >= 10:
                    break
        if not progressed:
            break
        idx += 1
    if suggested_command is None:
        close = difflib.get_close_matches(ref, [*prompt_ids, *token_refs], n=1)
        suggested_command = command_line("show", bundle.run_id, *close, "--json")
    fail(
        StructuredError(error_code="NOT_FOUND", message=message),
        EXIT_RUNTIME_ERROR,
        json_output=json_output,
        suggested_command=suggested_command,
        next_actions=[command_line("show", bundle.run_id, "--json")],
        available_prompt_ids=prompt_ids[:20],
        prompt_ids_omitted=max(0, len(prompt_ids) - 20),
        available_token_refs=token_refs,
    )


def find_prompt_or_fail(bundle: RunBundle, prompt_id: str, *, json_output: bool) -> PromptDiffResult:
    p = next((x for x in bundle.prompts if x.prompt_id == prompt_id), None)
    if p is None:
        # A token ref with a typing error, such as `g1.t4`, still names its prompt.
        named = next((x for x in bundle.prompts if prompt_id.startswith(f"{x.prompt_id}.")), None)
        message = f"Prompt '{prompt_id}' is not in run '{bundle.run_id}'."
        if named is not None:
            message += " A token ref has the form <prompt_id>.<a|b>.t<pos>."
        fail_ref_not_found(bundle, prompt_id, message, json_output=json_output, prompt=named)
    return p


def is_typed(ctx: typer.Context, param_name: str) -> bool:
    """Tell if the user gave this parameter. Compares names, because Typer can have its own copy of click and its enum."""
    source = ctx.get_parameter_source(param_name)
    return source is not None and source.name == "COMMANDLINE"


def replay_command(ctx: typer.Context, *extra: str, command: str | None = None, drop: tuple[str, ...] = ()) -> str:
    """Rebuild the command line that the user typed, with the flags in `extra` added or replaced."""
    words: list[str] = [command or str(ctx.info_name)]
    for param in ctx.command.params:
        name = str(param.name)
        value = ctx.params.get(name)
        if name in drop or value is None or param.opts[0] in extra or not is_typed(ctx, name):
            continue
        if isinstance(value, bool):
            words += [param.opts[0]] if value else []
            continue
        if param.param_type_name == "option":
            words.append(param.opts[0])
        words += [str(v) for v in value] if isinstance(value, (tuple, list)) else [str(value)]
    words += extra
    if "--json" in words:  # last, where people and the skill put it
        words.remove("--json")
        words.append("--json")
    return command_line(*words)


def remedy_command(ctx: typer.Context, err: StructuredError) -> str | None:
    """Return the typed command with the first remedy that keeps the measurement and that can run as it is."""
    for rem in err.remedies:
        if rem.preserves_measurement and rem.flag.startswith("--") and "<" not in rem.flag:
            flags = shlex.split(rem.flag)
            if not is_typed(ctx, flags[0].lstrip("-").replace("-", "_")):
                return replay_command(ctx, *flags)
    return None
