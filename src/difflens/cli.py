"""DiffLens CLI built with Typer and Rich."""

from __future__ import annotations

import difflib
import json
import os
import re
import shlex
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Literal, NoReturn, Optional

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table
from typer.core import TyperGroup

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_OK,
    EXIT_REGRESSION_BREACH,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    __version__,
)
from difflens.api import (
    TOKEN_REF_RE,
    _build_check_from_shorthand,
    _prompt_item_from_result,
    _resolve_gpu_lease_key,
    create_app,
    load_suite_checked,
    parse_token_ref,
    pin_to_suite_file,
)
from difflens.export_html import export_run_html
from difflens.schemas import (
    Annotation,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RemedyOption,
    RunBundle,
    SamplingConfig,
    StructuredError,
    ThresholdConfig,
    TokenDiff,
    TokenInternals,
    wrap_untrusted,
)
from difflens.skill import read_skill_text
from difflens.specs import parse_model_ref, validate_same_host
from difflens.storage import RunStore, get_store


class _JsonErrorGroup(TyperGroup):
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


app = typer.Typer(
    name="difflens",
    cls=_JsonErrorGroup,
    help="DiffLens — git diff for LLM checkpoints. AI agents: run `difflens skill` first.",
    add_completion=False,
    no_args_is_help=False,
)
skill_app = typer.Typer(help="Print or install the bundled DiffLens agent SKILL.md.")
app.add_typer(skill_app, name="skill")

console = Console(stderr=False)
err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Helpers: JSON emission, bounded agent summaries, server launch
# ---------------------------------------------------------------------------


def _emit_json(payload: Any) -> None:
    """Write strictly valid JSON to stdout without Rich ANSI formatting. A pipe gets it without indentation."""
    indent = 2 if sys.stdout.isatty() else None
    sys.stdout.write(json.dumps(payload, indent=indent, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _truncate_words(text: str, max_words: int = 40, max_chars: int = 240) -> str:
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


def _build_divergence_window(p: PromptDiffResult, max_tokens: int = 40) -> dict[str, Any]:
    """Build a strictly bounded (~40 token) divergence window wrapped in untrusted envelopes."""
    if p.lockstep_tokens:
        side = p.lockstep_source if p.lockstep_source in {"a", "b"} else "b"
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
        "snippet_a": wrap_untrusted(_truncate_words(p.text_a, max_words=max_tokens)),
        "snippet_b": wrap_untrusted(_truncate_words(p.text_b, max_words=max_tokens)),
    }


def _command(*words: object) -> str:
    """Build a `difflens` command line that a shell can run as it is."""
    return shlex.join(["difflens", *(str(w) for w in words)])


def _lockstep_side(p: PromptDiffResult) -> str:
    return p.lockstep_source if p.lockstep_source in {"a", "b"} else "b"


def _top_token_ref(p: PromptDiffResult) -> str | None:
    """Return the token to look at first: one with saved internals, else the one with the highest KL."""
    if p.internals:
        return next(iter(p.internals))
    if p.lockstep_tokens:
        peak = max(p.lockstep_tokens, key=lambda t: t.kl)
        return f"{p.prompt_id}.{_lockstep_side(p)}.t{peak.pos}"
    return None


def _run_next_actions(run_id: str, status: str, prompts: list[PromptDiffResult] | None = None) -> list[str]:
    """Commands that make sense after a look at this run. `prompts` is in triage order."""
    if status in {"queued", "running"}:
        return [_command("wait", run_id, "--timeout", 100, "--json"), _command("status", run_id, "--json")]
    if not prompts:
        return [_command("show", run_id, "--json")]
    actions = [_command("show", run_id, prompts[0].prompt_id, "--json")]
    top_with_internals = next((p for p in prompts if p.internals), None)
    if top_with_internals is not None:
        actions.append(_command("show", run_id, _top_token_ref(top_with_internals), "--lens", "--json"))
    return actions


def format_run_summary_json(
    bundle: RunBundle,
    store: RunStore,
    *,
    top_n: int = 5,
    include_annotations: bool = False,
) -> dict[str, Any]:
    """Produce a compact, bounded agent-friendly JSON summary of a RunBundle."""
    sorted_prompts = sorted(bundle.prompts, key=lambda x: x.triage_score, reverse=True)
    top_items: list[dict[str, Any]] = []
    for p in sorted_prompts[:top_n]:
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
                "mean_kl": round(p.mean_kl, 4),
                "max_kl": round(p.max_kl, 4),
                "calibrated_divergence": round(p.calibrated_divergence, 4),
                "triage_score": p.triage_score,
                "top_token_ref": _top_token_ref(p),
                "divergence_window": _build_divergence_window(p, max_tokens=40),
            }
        )

    out: dict[str, Any] = {
        "run_id": bundle.run_id,
        "mode": bundle.mode,
        "status": bundle.status,
        "model_a": bundle.model_a.raw,
        "model_b": bundle.model_b.raw,
        "verdict": bundle.verdict,
        "coverage": bundle.coverage.model_dump(),
        "untested_note": bundle.coverage.untested_note,
        "noise_floor_kl": round(bundle.noise_floor_kl, 5),
        "top_prompts": top_items,
        "failed_prompts": dict([(p.prompt_id, p.error) for p in sorted_prompts if p.error][:10]),
        "total_prompts_omitted": max(0, len(sorted_prompts) - len(top_items)),
        "run_file": str(store.run_file(bundle.run_id)),
        # The report is a file outside the store, so it can be gone.
        "html_report_path": (
            bundle.html_report_path if bundle.html_report_path and Path(bundle.html_report_path).is_file() else None
        ),
        "annotations_count": len(bundle.annotations),
        "next_actions": _run_next_actions(bundle.run_id, bundle.status, sorted_prompts),
    }
    if include_annotations:
        out["annotations"] = [a.model_dump() for a in bundle.annotations]
    if bundle.error is not None:
        out["error"] = bundle.error.model_dump()
    return out


_INFRA_ERROR_KEYWORDS = (
    "PREFLIGHT",
    "VRAM",
    "OUT_OF_MEMORY",
    "OOM",
    "GPU_LEASE",
    "LEASE",
    "SSH",
    "REMOTE_WORKER",
    "CROSS_HOST",
    "INFRA",
)


def _is_infra_error_code(error_code: str | None) -> bool:
    if not error_code:
        return False
    code = error_code.upper()
    return any(kw in code for kw in _INFRA_ERROR_KEYWORDS)


def _is_regression_breach(bundle: RunBundle) -> bool:
    return (
        bundle.coverage.guard_regressions > bundle.thresholds.max_guard_regressions
        # A prompt with no valid result cannot show that nothing broke.
        or bundle.coverage.non_finite_prompts > 0
        or bundle.coverage.failed_prompts > 0
    )


def _classify_exception(exc: BaseException) -> tuple[StructuredError, int]:
    """Convert any runtime/infra/OOM/lease/SSH error into a StructuredError + exit code."""
    try:
        from difflens.remote.leases import LeaseConflictError

        if isinstance(exc, LeaseConflictError):
            return (
                StructuredError(
                    error_code="GPU_LEASE_CONFLICT",
                    message=str(exc),
                    recoverable=True,
                    details={"gpu_key": exc.gpu_key, "holder": exc.holder},
                    remedies=[
                        RemedyOption(
                            flag="--gpu <other_index>",
                            preserves_measurement=True,
                            note="Use another free GPU, or wait for the active DiffLens job to finish.",
                        ),
                        RemedyOption(
                            flag="POST /api/worker/unload",
                            preserves_measurement=True,
                            note="If the DiffLens app or server holds the GPU, unload its live model or quit it.",
                        ),
                    ],
                ),
                EXIT_INFRA_OR_PREFLIGHT,
            )
    except Exception:
        pass

    # Check CUDA/MPS/host OOM
    is_oom = isinstance(exc, MemoryError)
    if not is_oom:
        msg_lower = str(exc).lower()
        if "out of memory" in msg_lower or "cuda error: out of memory" in msg_lower:
            is_oom = True
        else:
            # Never import torch here: it is slow, and it aborts the process in some agent sandboxes.
            torch = sys.modules.get("torch")
            oom_cls = getattr(torch, "OutOfMemoryError", None)
            cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            is_oom = any(cls is not None and isinstance(exc, cls) for cls in (oom_cls, cuda_oom_cls))
    if is_oom:
        return (
            StructuredError(
                error_code="OUT_OF_MEMORY",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__},
                remedies=[
                    RemedyOption(
                        flag="--sequential",
                        preserves_measurement=True,
                        note="Load models one at a time to reduce peak VRAM.",
                    )
                ],
            ),
            EXIT_INFRA_OR_PREFLIGHT,
        )

    # Check SSH / RemoteWorkerError
    structured = getattr(exc, "structured", None)
    if isinstance(structured, StructuredError):
        code = EXIT_INFRA_OR_PREFLIGHT if _is_infra_error_code(structured.error_code) else EXIT_RUNTIME_ERROR
        return structured, code

    exc_name = type(exc).__name__.upper()
    if any(tok in exc_name for tok in ("SSH", "REMOTE", "PREFLIGHT", "VRAM", "LEASE")):
        return (
            StructuredError(
                error_code="INFRA_OR_SSH_ERROR",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            ),
            EXIT_INFRA_OR_PREFLIGHT,
        )

    if isinstance(exc, FileNotFoundError):
        return (
            StructuredError(
                error_code="FILE_NOT_FOUND",
                message=str(exc),
                recoverable=False,
            ),
            EXIT_RUNTIME_ERROR,
        )

    if isinstance(exc, ValueError):
        return (
            StructuredError(
                error_code="INVALID_INPUT",
                message=str(exc),
                recoverable=False,
            ),
            EXIT_RUNTIME_ERROR,
        )

    return (
        StructuredError(
            error_code="RUNTIME_ERROR",
            message=str(exc),
            recoverable=False,
            details={"exception_type": type(exc).__name__},
        ),
        EXIT_RUNTIME_ERROR,
    )


def _wrap_lens_point_dict(pt_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(pt_dict)
    if out.get("top_promoted_token") is not None:
        out["top_promoted_token"] = wrap_untrusted(str(out["top_promoted_token"]))
    if out.get("top_demoted_token") is not None:
        out["top_demoted_token"] = wrap_untrusted(str(out["top_demoted_token"]))
    return out


def _wrap_internals_dict(int_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(int_dict)
    out["token_a_text"] = wrap_untrusted(str(out.get("token_a_text", "")))
    out["token_b_text"] = wrap_untrusted(str(out.get("token_b_text", "")))
    out["top_k_delta"] = [
        {**item, "token_text": wrap_untrusted(str(item.get("token_text", "")))}
        for item in (out.get("top_k_delta") or [])
    ]
    out["delta_logit_lens"] = [
        _wrap_lens_point_dict(pt) for pt in (out.get("delta_logit_lens") or [])
    ]
    return out


def _wrap_bundle_for_full_json(bundle: RunBundle) -> dict[str, Any]:
    """Return full RunBundle dict with all untrusted prompt/model/token strings wrapped."""
    data = bundle.model_dump()
    wrapped_prompts: list[dict[str, Any]] = []
    for pd in data.get("prompts") or []:
        p_out = dict(pd)
        if p_out.get("original_prompt") is not None:
            orig = dict(p_out["original_prompt"])
            if orig.get("prompt") is not None:
                orig["prompt"] = wrap_untrusted(str(orig["prompt"]))
            if orig.get("messages"):
                orig["messages"] = [
                    {**m, "content": wrap_untrusted(str(m.get("content", "")))}
                    for m in orig["messages"]
                ]
            p_out["original_prompt"] = orig
        p_out["prompt_text"] = wrap_untrusted(str(p_out.get("prompt_text", "")))
        p_out["text_a"] = wrap_untrusted(str(p_out.get("text_a", "")))
        p_out["text_b"] = wrap_untrusted(str(p_out.get("text_b", "")))
        if p_out.get("rendered_prompt_a") is not None:
            p_out["rendered_prompt_a"] = wrap_untrusted(str(p_out["rendered_prompt_a"]))
        if p_out.get("rendered_prompt_b") is not None:
            p_out["rendered_prompt_b"] = wrap_untrusted(str(p_out["rendered_prompt_b"]))
        p_out["segments_a"] = [
            {**seg, "text": wrap_untrusted(str(seg.get("text", "")))}
            for seg in (p_out.get("segments_a") or [])
        ]
        p_out["segments_b"] = [
            {**seg, "text": wrap_untrusted(str(seg.get("text", "")))}
            for seg in (p_out.get("segments_b") or [])
        ]
        wrapped_tokens: list[dict[str, Any]] = []
        for tok in p_out.get("lockstep_tokens") or []:
            t_out = dict(tok)
            t_out["token_text"] = wrap_untrusted(str(t_out.get("token_text", "")))
            t_out["top1_text_a"] = wrap_untrusted(str(t_out.get("top1_text_a", "")))
            t_out["top1_text_b"] = wrap_untrusted(str(t_out.get("top1_text_b", "")))
            t_out["top_k_a"] = [
                {**c, "token_text": wrap_untrusted(str(c.get("token_text", "")))}
                for c in (t_out.get("top_k_a") or [])
            ]
            t_out["top_k_b"] = [
                {**c, "token_text": wrap_untrusted(str(c.get("token_text", "")))}
                for c in (t_out.get("top_k_b") or [])
            ]
            wrapped_tokens.append(t_out)
        p_out["lockstep_tokens"] = wrapped_tokens
        p_out["internals"] = {
            k: _wrap_internals_dict(v)
            for k, v in (p_out.get("internals") or {}).items()
        }
        wrapped_prompts.append(p_out)
    data["prompts"] = wrapped_prompts
    return data


def _is_cli_override(ctx: typer.Context, param_name: str) -> bool:
    src = ctx.get_parameter_source(param_name)
    return src is not None and getattr(src, "name", None) == "COMMANDLINE"


def _resolve_sampling_with_cfg(
    ctx: typer.Context,
    cfg: Any | None,
    *,
    k: int,
    temp: float,
    seed: int,
    max_tokens: int,
) -> SamplingConfig:
    """Apply YAML cfg.sampling defaults, honoring any CLI flags explicitly set by the user."""
    if cfg is None:
        return SamplingConfig(
            mode="sampled" if k > 1 else "greedy",
            k=k,
            temperature=temp,
            seed=seed,
            max_new_tokens=max_tokens,
        )

    sampling = cfg.sampling.model_copy(deep=True)
    if _is_cli_override(ctx, "k"):
        sampling.k = k
        sampling.mode = "sampled" if k > 1 else "greedy"
    if _is_cli_override(ctx, "temp"):
        sampling.temperature = temp
    if _is_cli_override(ctx, "seed"):
        sampling.seed = seed
    if _is_cli_override(ctx, "max_tokens"):
        sampling.max_new_tokens = max_tokens
    return sampling


def _print_run_summary_rich(bundle: RunBundle, store: RunStore) -> None:
    cov = bundle.coverage
    border = "red" if cov.regressions_total > 0 else "green"
    console.print(
        Panel(
            f"[bold]{rich_escape(bundle.verdict or 'No verdict')}[/bold]\n"
            f"Run: [cyan]{rich_escape(bundle.run_id)}[/cyan] | Mode: {rich_escape(bundle.mode)} | Status: {rich_escape(bundle.status)}\n"
            f"A: {rich_escape(bundle.model_a.raw)}\nB: {rich_escape(bundle.model_b.raw)}\n"
            f"[dim]{rich_escape(cov.untested_note)}[/dim]",
            title="DiffLens Verdict",
            border_style=border,
        )
    )

    table = Table(title="Top Triaged Prompts")
    table.add_column("ID", style="cyan")
    table.add_column("Tag")
    table.add_column("Checks")
    table.add_column("Stop A/B")
    table.add_column("Flips", justify="right")
    table.add_column("Mean/Max KL", justify="right")
    table.add_column("Score", justify="right")

    for p in sorted(bundle.prompts, key=lambda x: x.triage_score, reverse=True)[:10]:
        delta_style = "red" if p.check_delta == "pass->fail" else ("green" if p.check_delta == "fail->pass" else "white")
        table.add_row(
            rich_escape(p.prompt_id),
            rich_escape(p.tag),
            f"[{delta_style}]{rich_escape(p.check_delta)}[/{delta_style}]",
            f"{rich_escape(p.stop_reason_a)}/{rich_escape(p.stop_reason_b)}",
            str(p.confident_flips),
            f"{p.mean_kl:.3f}/{p.max_kl:.3f}",
            f"{p.triage_score:.1f}",
        )
    console.print(table)
    console.print(
        f"[dim]Bundle: {rich_escape(str(store.run_file(bundle.run_id)))} | "
        f"Open UI: difflens open {rich_escape(bundle.run_id)}[/dim]"
    )


def _start_server(host: str, port: int, *, no_browser: bool = False, initial_hash: str = "") -> None:
    import uvicorn

    fastapi_app = create_app()
    token = fastapi_app.state.auth_token
    url = f"http://{host}:{port}/?token={token}{initial_hash}"
    console.print(f"[bold green]DiffLens v{__version__}[/bold green] listening on [cyan]{url}[/cyan]")

    if not no_browser:
        def _open() -> None:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        timer = threading.Timer(0.8, _open)
        timer.daemon = True
        timer.start()

    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


_SUGGESTED_COMMANDS = {
    "RUN_NOT_FOUND": "difflens list --json",
    "GPU_LEASE_CONFLICT": "difflens status --json",
}


def _error_payload(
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


def _emit_error(err: StructuredError, *, json_output: bool, **envelope: Any) -> None:
    """Report a failure. `envelope` takes the keyword arguments of `_error_payload`."""
    payload = _error_payload(err, **envelope)
    if json_output:
        _emit_json(payload)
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
        suggested = _command(*words, meant.group(1), "--help")
    else:
        suggested = _command(*words, "--help")
    _emit_error(
        StructuredError(error_code="USAGE_ERROR", message=message),
        json_output=True,
        suggested_command=suggested,
        next_actions=["difflens list --json", "difflens skill"],
    )


def _fail(err: StructuredError, code: int, *, json_output: bool, **envelope: Any) -> NoReturn:
    _emit_error(err, json_output=json_output, **envelope)
    raise typer.Exit(code)


def _fail_run_not_found(store: RunStore, run_id: str, *, json_output: bool) -> NoReturn:
    recent = [str(row["run_id"]) for row in store.list_run_summaries(limit=5)]
    _fail(
        StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
        EXIT_RUNTIME_ERROR,
        json_output=json_output,
        available_run_ids=recent,
    )


def _load_run_or_fail(store: RunStore, run_id: str, *, json_output: bool) -> RunBundle:
    try:
        return store.load_run(run_id)
    except FileNotFoundError:
        _fail_run_not_found(store, run_id, json_output=json_output)


def _fail_ref_not_found(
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
        refs = list(dict.fromkeys([*p.internals, *(f"{p.prompt_id}.{_lockstep_side(p)}.t{t.pos}" for t in by_kl)]))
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
        suggested_command = _command("show", bundle.run_id, *close, "--json")
    _fail(
        StructuredError(error_code="NOT_FOUND", message=message),
        EXIT_RUNTIME_ERROR,
        json_output=json_output,
        suggested_command=suggested_command,
        next_actions=[_command("show", bundle.run_id, "--json")],
        available_prompt_ids=prompt_ids[:20],
        prompt_ids_omitted=max(0, len(prompt_ids) - 20),
        available_token_refs=token_refs,
    )


def _find_prompt_or_fail(bundle: RunBundle, prompt_id: str, *, json_output: bool) -> PromptDiffResult:
    p = next((x for x in bundle.prompts if x.prompt_id == prompt_id), None)
    if p is None:
        # A token ref with a typing error, such as `g1.t4`, still names its prompt.
        named = next((x for x in bundle.prompts if prompt_id.startswith(f"{x.prompt_id}.")), None)
        message = f"Prompt '{prompt_id}' is not in run '{bundle.run_id}'."
        if named is not None:
            message += " A token ref has the form <prompt_id>.<a|b>.t<pos>."
        _fail_ref_not_found(bundle, prompt_id, message, json_output=json_output, prompt=named)
    return p


def _replay_command(ctx: typer.Context, *extra: str, command: str | None = None, drop: tuple[str, ...] = ()) -> str:
    """Rebuild the command line that the user typed, with the flags in `extra` added or replaced."""
    words: list[str] = [command or str(ctx.info_name)]
    for param in ctx.command.params:
        name = str(param.name)
        value = ctx.params.get(name)
        if name in drop or value is None or param.opts[0] in extra or not _is_cli_override(ctx, name):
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
    return _command(*words)


def _remedy_command(ctx: typer.Context, err: StructuredError) -> str | None:
    """Return the typed command with the first remedy that keeps the measurement and that can run as it is."""
    for rem in err.remedies:
        if rem.preserves_measurement and rem.flag.startswith("--") and "<" not in rem.flag:
            flags = shlex.split(rem.flag)
            if not _is_cli_override(ctx, flags[0].lstrip("-").replace("-", "_")):
                return _replay_command(ctx, *flags)
    return None


def _normalize_dtype(value: str) -> str:
    """Accept the common spellings of a dtype, and refuse one that the engine cannot load."""
    key = value.strip().lower().removeprefix("torch.")
    dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(key, key)
    if dtype not in {"auto", "bf16", "fp16", "fp32"}:
        raise typer.BadParameter(f"'{value}' is not supported. Use bf16, fp16, fp32, or auto.")
    return dtype


# ---------------------------------------------------------------------------
# Callback (bare `difflens` launches UI) + `serve` / `open` / `install-app`
# ---------------------------------------------------------------------------


def _launch_ui(
    ctx: typer.Context,
    host: str,
    port: int,
    *,
    browser: bool,
    no_open: bool,
    run_id: str | None = None,
) -> None:
    """Open the desktop window, or serve the web UI when a browser or a plain server is needed."""
    from difflens import desktop

    # The desktop server only accepts loopback connections, so another bind host means a shared web server.
    if not browser and not no_open and host in {"127.0.0.1", "localhost"}:
        reason = desktop.desktop_unavailable_reason()
        if reason is None:
            console.print(f"[bold green]DiffLens v{__version__}[/bold green] opens in a desktop window.")
            try:
                clean = desktop.run_desktop(run_id, port=port if _is_cli_override(ctx, "port") else 0)
            except desktop.DesktopUnavailableError as exc:
                reason = str(exc)
            except Exception as exc:
                err, code = _classify_exception(exc)
                _emit_error(err, json_output=False)
                raise typer.Exit(code)
            else:
                desktop.finish_process(clean=clean)
                return
        err_console.print(f"[yellow]No desktop window: {rich_escape(reason)}. Using the browser instead.[/yellow]")

    _start_server(host, port, no_browser=no_open, initial_hash=f"#run/{run_id}" if run_id else "")


_NO_TERMINAL_HINT = """\
DiffLens compares two LLM checkpoints. This output is not a terminal, so no window opened and no server started.

  difflens list --json                             Find earlier runs and their run IDs
  difflens skill                                   Print the guide for AI agents
  difflens check <model_a> <model_b> --json        Check two checkpoints without loading weights
  difflens diff <model_a> <model_b> --async --json Start a comparison in the background
  difflens serve --no-open                         Start the web UI server (runs until you stop it)

Run `difflens --help` for all commands.
"""


def _stdout_is_piped() -> bool:
    """Tell if stdout goes to a pipe or a file, as it does when an agent or a script runs the command."""
    try:
        return not os.isatty(sys.stdout.fileno())
    except (AttributeError, OSError, ValueError):
        # No file descriptor: a caller in this process replaced stdout, so there is no pipe that can hang.
        return False


@app.callback(invoke_without_command=True)
def default_entry(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the web UI. Other hosts than loopback use the browser."),
    port: int = typer.Option(7842, "--port", help="Port for the web UI. The desktop window uses any free port by default."),
    browser: bool = typer.Option(False, "--browser", help="Open in the default web browser instead of a desktop window."),
    no_open: bool = typer.Option(False, "--no-open", "--no-browser", help="Only start the server. Open no window and no browser."),
) -> None:
    """Open the DiffLens desktop app when invoked with no subcommand."""
    if ctx.invoked_subcommand is None:
        if not browser and not no_open and _stdout_is_piped():
            sys.stdout.write(_NO_TERMINAL_HINT)
            return
        _launch_ui(ctx, host, port, browser=browser, no_open=no_open)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(7842, "--port", help="Bind port."),
    no_open: bool = typer.Option(False, "--no-open", "--no-browser", help="Do not open browser automatically."),
) -> None:
    """Start the DiffLens REST/SSE server and web UI."""
    _start_server(host, port, no_browser=no_open)


@app.command("open")
def cmd_open(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="Run ID to open in the DiffLens UI."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the web UI. Other hosts than loopback use the browser."),
    port: int = typer.Option(7842, "--port", help="Port for the web UI. The desktop window uses any free port by default."),
    browser: bool = typer.Option(False, "--browser", help="Open in the default web browser instead of a desktop window."),
    no_open: bool = typer.Option(False, "--no-open", "--no-browser", help="Only start the server. Open no window and no browser."),
) -> None:
    """Open a cached run directly in the DiffLens desktop app."""
    try:
        _load_run_or_fail(get_store(), run_id, json_output=False)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _fail(err, code, json_output=False)
    _launch_ui(ctx, host, port, browser=browser, no_open=no_open, run_id=run_id)


@app.command("install-app")
def cmd_install_app(
    dest: Optional[Path] = typer.Option(None, "--dest", help="Folder for DiffLens.app (default: ~/Applications)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Create a clickable DiffLens.app for this Python environment (macOS)."""
    if sys.platform != "darwin":
        _emit_error(
            StructuredError(
                error_code="UNSUPPORTED_PLATFORM",
                message="install-app creates a macOS app bundle. On this platform, run `difflens` to open the desktop window.",
            ),
            json_output=json_output,
        )
        raise typer.Exit(EXIT_USAGE_ERROR)

    from difflens.desktop import install_app

    try:
        result = install_app(dest)
    except Exception as exc:
        _emit_error(StructuredError(error_code="APP_INSTALL_FAILED", message=str(exc)), json_output=json_output)
        raise typer.Exit(EXIT_RUNTIME_ERROR)
    if json_output:
        _emit_json({"ok": True, **result})
    else:
        console.print(f"Installed [green]{rich_escape(result['app_path'])}[/green]")
        console.print(f"  Start it from Finder or Spotlight. Log: {result['log_path']}", markup=False)


# ---------------------------------------------------------------------------
# `list` — Recent runs (also `runs`, and `status` with no run ID)
# ---------------------------------------------------------------------------

_LIST_FIELDS = (
    "run_id",
    "status",
    "mode",
    "model_a",
    "model_b",
    "verdict",
    "outcomes",
    "regressions_total",
    "top_kl",
    "created_at",
)


def _show_run_list(limit: int, *, json_output: bool) -> None:
    try:
        store = get_store()
        summaries = store.list_run_summaries(limit=limit + 1)
        has_more = len(summaries) > limit
        rows = [{key: row.get(key) for key in _LIST_FIELDS} for row in summaries[:limit]]
        for row in rows:
            if row["status"] in {"queued", "running"}:
                # The index keeps the last saved status, also when the worker died. This checks the worker.
                from difflens.jobs import get_job_status

                row["status"] = get_job_status(str(row["run_id"]), store=store)["status"]
            row["verdict"] = _truncate_words(str(row["verdict"] or ""))

        if rows:
            next_actions = _run_next_actions(str(rows[0]["run_id"]), str(rows[0]["status"]))
            regressed = next((r for r in rows if r["regressions_total"]), None)
            if regressed is not None and regressed is not rows[0]:
                next_actions.append(_command("show", regressed["run_id"], "--json"))
        else:
            next_actions = ["difflens check <model_a> <model_b> --json", "difflens diff <model_a> <model_b> --async --json"]

        if json_output:
            _emit_json({"ok": True, "runs": rows, "has_more": has_more, "next_actions": next_actions})
            return
        if not rows:
            console.print(f"No runs in {store.runs_dir}. Start with: {next_actions[0]}", markup=False, soft_wrap=True)
            return
        for row in rows:
            console.print(f"{row['run_id']}  {row['status']}  {str(row['created_at'])[:19]}", markup=False, style="bold")
            console.print(f"  A: {row['model_a']}\n  B: {row['model_b']}", markup=False, soft_wrap=True)
            if row["verdict"]:
                console.print(f"  {row['verdict']}", markup=False, soft_wrap=True)
        if has_more:
            console.print(f"Showing {limit} runs. Use --limit to see more.", markup=False)
        console.print(f"Next: {next_actions[0].removesuffix(' --json')}", markup=False, soft_wrap=True)
    except Exception as exc:
        err, code = _classify_exception(exc)
        _fail(err, code, json_output=json_output)


@app.command("list")
@app.command("runs", hidden=True)
def cmd_list(
    limit: int = typer.Option(20, "--limit", min=1, help="Maximum number of runs, newest first."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List recent runs with their run IDs, models, and verdicts."""
    _show_run_list(limit, json_output=json_output)


# ---------------------------------------------------------------------------
# `check` — Static preflight
# ---------------------------------------------------------------------------


def _preflight_problem(report: PreflightReport) -> StructuredError | None:
    """Return why a diff is not known to be safe, or None when it is."""
    if report.vram_error is not None:
        return report.vram_error
    fatal = [f for f in report.findings if f.severity == "fatal"]
    if fatal or not report.ok:
        return StructuredError(
            error_code="PREFLIGHT_FAILED",
            message="; ".join(f"{f.code}: {f.message}" for f in fatal) or "Preflight failed.",
            details={
                "findings": [f.model_dump() for f in report.findings],
                "fix_hints": [f.fix_hint for f in fatal if f.fix_hint],
            },
        )
    if report.execution_plan is not None and not report.execution_plan.safe:
        reasons = [f.message for f in report.findings if f.code in _UNVERIFIED_CODES] or [report.execution_plan.note]
        return StructuredError(
            error_code="PREFLIGHT_UNVERIFIED",
            message=" ".join(reasons),
            remedies=report.execution_plan.remedies,
        )
    return None


_UNVERIFIED_CODES = {"HF_HUB_UNVERIFIED_OFFLINE", "AMBIGUOUS_LOCAL_PATH_AS_HUB", "VRAM_ESTIMATE_UNKNOWN"}


def _preflight_error_payload(
    ctx: typer.Context, report: PreflightReport, problem: StructuredError, base: dict[str, Any]
) -> dict[str, Any]:
    """Put the error envelope before the fields of `base`, so output that is cut off still has the error."""
    # The small config file proves that a Hub ID exists, and gives preflight what it needs to estimate the size.
    unverified_hub = [
        info.ref
        for info in (report.model_a, report.model_b)
        if problem.error_code == "PREFLIGHT_UNVERIFIED" and info.ref.kind == "hf_hub" and info.estimated_vram_gb is None
    ]
    lookups = [
        shlex.join(["hf", "download", ref.path, "config.json", *(["--revision", ref.revision] if ref.revision else [])])
        for ref in unverified_hub
    ]
    envelope = _error_payload(
        problem,
        suggested_command=lookups[0] if lookups else _remedy_command(ctx, problem),
        next_actions=[*lookups, _replay_command(ctx, "--json")],
    )
    if base.get("execution_plan"):
        base["execution_plan"]["safe"] = False
    return {**envelope, **{key: value for key, value in base.items() if key not in envelope}}


@app.command("check")
def cmd_check(
    ctx: typer.Context,
    model_a: str = typer.Argument(..., help="Model A path, HF Hub ID, or host:path."),
    model_b: str = typer.Argument(..., help="Model B path, HF Hub ID, or host:path."),
    base: Optional[str] = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    dtype: str = typer.Option("bf16", "--dtype", callback=_normalize_dtype, help="Target dtype (bf16, fp16, fp32, auto)."),
    gpu: Optional[int] = typer.Option(None, "--gpu", help="Preferred GPU index."),
    sequential: bool = typer.Option(False, "--sequential", help="Plan sequential loading to save VRAM."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Run static preflight checks on two checkpoints before loading weights."""
    from difflens.preflight import run_preflight

    try:
        report = run_preflight(
            model_a,
            model_b,
            base_model=base,
            dtype=dtype,
            gpu_index=gpu,
            sequential=sequential,
        )

        problem = _preflight_problem(report)
        if json_output:
            payload = report.model_dump()
            if problem is not None:
                payload = _preflight_error_payload(ctx, report, problem, payload)
            else:
                payload = {**payload, "next_actions": [_replay_command(ctx, "--async", "--json", command="diff")]}
            _emit_json(payload)
        else:
            status_str = "[bold green]OK[/bold green]" if problem is None else "[bold red]FAILED[/bold red]"
            console.print(f"Preflight: {status_str} ({report.elapsed_sec:.2f}s)")
            for f in report.findings:
                color = {"fatal": "red", "warning": "yellow", "info": "cyan"}.get(f.severity, "white")
                console.print(f"  [{color}][{rich_escape(f.severity.upper())}][/{color}] {rich_escape(f.code)}: {rich_escape(f.message)}")
                if f.fix_hint:
                    console.print(f"    [dim]Fix: {rich_escape(f.fix_hint)}[/dim]")
            if report.execution_plan:
                ep = report.execution_plan
                console.print(
                    f"  Plan: strategy={rich_escape(ep.strategy)}, device={rich_escape(ep.device)}, dtype={rich_escape(ep.dtype)}, "
                    f"est_peak={ep.estimated_peak_vram_gb:.1f}GB, safe={problem is None}"
                )
            if report.vram_error:
                _emit_error(report.vram_error, json_output=False, suggested_command=_remedy_command(ctx, report.vram_error))

        if problem is not None:
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# `diff` — Zero-GPU results diff, GPU diff, --from-run, --plan, --async
# ---------------------------------------------------------------------------


@app.command("diff")
def cmd_diff(
    ctx: typer.Context,
    model_a: Optional[str] = typer.Argument(None, help="Model A path, HF Hub ID, or host:path."),
    model_b: Optional[str] = typer.Argument(None, help="Model B path, HF Hub ID, or host:path."),
    base: Optional[str] = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    suite: Optional[Path] = typer.Option(None, "--suite", help="Path to difflens.yaml, .jsonl, or .json suite."),
    results: Optional[tuple[Path, Path]] = typer.Option(
        None,
        "--results",
        metavar="A.jsonl B.jsonl",
        help="Zero-GPU diff of two eval JSONL files. Separate the two paths with a space.",
    ),
    from_run: Optional[str] = typer.Option(None, "--from-run", help="Drill down on prompts from an earlier run ID."),
    only_regressions: bool = typer.Option(
        False, "--only-regressions", help="With --from-run, run only regressed (pass->fail) prompts."
    ),
    gpu: Optional[int] = typer.Option(None, "--gpu", help="Preferred GPU index."),
    sequential: bool = typer.Option(False, "--sequential", help="Load models sequentially to fit lower VRAM."),
    plan: bool = typer.Option(False, "--plan", help="Run preflight and print execution plan without running inference."),
    run_async: bool = typer.Option(False, "--async", help="Start diff job in background and return run_id immediately."),
    force: bool = typer.Option(False, "--force", help="Ignore cached runs with the same fingerprint and re-run."),
    k: int = typer.Option(1, "--k", min=1, help="Number of samples per prompt."),
    temp: float = typer.Option(0.6, "--temp", help="Sampling temperature when k > 1."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    max_tokens: int = typer.Option(256, "--max-tokens", min=1, help="Max new tokens per prompt."),
    dtype: str = typer.Option("bf16", "--dtype", callback=_normalize_dtype, help="Weight precision (bf16, fp16, fp32, auto)."),
    top_n_internals: int = typer.Option(5, "--top-n-internals", min=0, help="Precompute internals for top-N diverged tokens."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow custom HuggingFace modeling code."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 10 if regressions breach threshold."),
    json_output: bool = typer.Option(False, "--json", help="Emit bounded agent-friendly JSON output."),
) -> None:
    """Compare two LLM checkpoints or two eval results JSONL files."""
    if results is not None and any(str(path).startswith("-") for path in results):
        raise typer.BadParameter("--results needs two paths separated by a space: --results a.jsonl b.jsonl")
    try:
        store = get_store()

        # 1) Zero-GPU results diff mode
        if results is not None:
            from difflens.results_diff import run_results_diff

            res_a, res_b = results
            thresholds = ThresholdConfig()
            if suite is not None:
                _, cfg, _ = load_suite_checked(suite)
                if cfg is not None:
                    thresholds = cfg.thresholds
            try:
                bundle = run_results_diff(res_a, res_b, suite_path=suite, thresholds=thresholds)
            except FileNotFoundError as exc:
                _emit_error(
                    StructuredError(error_code="RESULTS_FILE_NOT_FOUND", message=str(exc)),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_RUNTIME_ERROR)
            except Exception as exc:
                _emit_error(
                    StructuredError(error_code="RESULTS_DIFF_ERROR", message=str(exc)),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_RUNTIME_ERROR)

            store.save_run(bundle)
            if json_output:
                _emit_json({"ok": True, **format_run_summary_json(bundle, store)})
            else:
                _print_run_summary_rich(bundle, store)

            if fail_on_regression and _is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        # 2) GPU diff mode (optionally seeded by --from-run)
        prev_bundle: RunBundle | None = None
        if from_run is not None:
            from click.core import ParameterSource
            from difflens.jobs import apply_from_run_settings

            prev_bundle = _load_run_or_fail(store, from_run, json_output=json_output)
            dtype_explicit = ctx.get_parameter_source("dtype") not in (None, ParameterSource.DEFAULT)
            inherited = apply_from_run_settings(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "base_model": base,
                    "dtype": dtype if dtype_explicit else None,
                },
                prev_bundle,
            )
            if prev_bundle.mode == "gpu_diff":
                if isinstance(inherited.get("model_a"), dict):
                    ref_a_prev = ModelRef.model_validate(inherited["model_a"])
                    model_a = ref_a_prev.raw
                    if base is None and ref_a_prev.base_model:
                        base = ref_a_prev.base_model
                elif model_a is None:
                    model_a = prev_bundle.model_a.raw
                if isinstance(inherited.get("model_b"), dict):
                    ref_b_prev = ModelRef.model_validate(inherited["model_b"])
                    model_b = ref_b_prev.raw
                    if base is None and ref_b_prev.base_model:
                        base = ref_b_prev.base_model
                elif model_b is None:
                    model_b = prev_bundle.model_b.raw
                if not dtype_explicit and inherited.get("dtype"):
                    dtype = str(inherited["dtype"])

        if not model_a or not model_b:
            _fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message="Provide <model_a> and <model_b>, or use --results <a.jsonl> <b.jsonl>.",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command="difflens diff --help",
            )

        ref_a = parse_model_ref(model_a, base_model=base)
        ref_b = parse_model_ref(model_b, base_model=base)
        same_host_ok, exec_host, host_err = validate_same_host(ref_a, ref_b)
        if not same_host_ok:
            _emit_error(
                StructuredError(
                    error_code="CROSS_HOST_REFUSED",
                    message=host_err or "Cross-host diff refused.",
                    remedies=[
                        RemedyOption(
                            flag="place both models on one host",
                            preserves_measurement=True,
                            note="Run on the SSH host holding both checkpoints or pass a Hub ID for the base model.",
                        )
                    ],
                ),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)

        # Build prompt list & resolve YAML sampling / thresholds
        thresholds = ThresholdConfig()
        cfg = None

        if prev_bundle is not None:
            suite_map: dict[str, PromptItem] = {}
            thresholds = prev_bundle.thresholds.model_copy(deep=True)
            if suite is not None:
                loaded_items, cfg, _ = load_suite_checked(suite)
                suite_map = {item.id: item for item in loaded_items}
                if cfg is not None:
                    thresholds = cfg.thresholds.model_copy(deep=True)
            else:
                from difflens.schemas import DiffLensConfig

                cfg = DiffLensConfig(
                    sampling=prev_bundle.sampling.model_copy(deep=True),
                    thresholds=prev_bundle.thresholds.model_copy(deep=True),
                )
            source_prompts = prev_bundle.prompts
            if only_regressions:
                source_prompts = [p for p in source_prompts if p.check_delta == "pass->fail"]
            prompts = [
                suite_map[p.prompt_id]
                if p.prompt_id in suite_map
                else _prompt_item_from_result(p)
                for p in source_prompts
            ]
            suite_source = f"from_run:{from_run}{':regressions' if only_regressions else ''}"
        else:
            prompts, cfg, suite_source = load_suite_checked(suite)
            if cfg is not None:
                thresholds = cfg.thresholds.model_copy(deep=True)

        sampling = _resolve_sampling_with_cfg(
            ctx,
            cfg,
            k=k,
            temp=temp,
            seed=seed,
            max_tokens=max_tokens,
        )

        # Preflight check
        from difflens.preflight import run_preflight

        report = run_preflight(
            ref_a,
            ref_b,
            base_model=base,
            dtype=dtype,
            gpu_index=gpu,
            sequential=sequential,
        )

        problem = _preflight_problem(report)
        # Only a plan must be proven safe. A diff can download a Hub model that is not in the cache yet.
        if problem is not None and not plan and problem.error_code != "PREFLIGHT_UNVERIFIED":
            if json_output:
                _emit_json(_preflight_error_payload(ctx, report, problem, {}))
            else:
                _emit_error(problem, json_output=False, suggested_command=_remedy_command(ctx, problem))
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)

        # Resolve effective GPU and sequential strategy from preflight plan
        effective_gpu = (
            gpu
            if gpu is not None
            else (report.execution_plan.gpu_index if report.execution_plan else None)
        )
        effective_sequential = sequential or (
            report.execution_plan.strategy == "sequential" if report.execution_plan else False
        )

        from difflens.jobs import _compute_job_fingerprint, start_async_diff_job

        params: dict[str, Any] = {
            "model_a": model_a,
            "model_b": model_b,
            "base_model": base,
            "suite": str(suite) if suite else None,
            "from_run": from_run,
            "only_regressions": only_regressions,
            "prompts": [p.model_dump() for p in prompts],
            "suite_source": suite_source,
            "dtype": dtype,
            "gpu_index": effective_gpu,
            "sequential": effective_sequential,
            "force": force,
            "top_n_internals": top_n_internals,
            "trust_remote_code": trust_remote_code,
            "sampling": sampling.model_dump(),
            "thresholds": thresholds.model_dump(),
        }
        if report.model_a.fingerprint:
            params["fp_a"] = report.model_a.fingerprint
        if report.model_b.fingerprint:
            params["fp_b"] = report.model_b.fingerprint

        cached_run: RunBundle | None = None
        fingerprint = ""
        if problem is None or not plan:
            # The same fingerprint as a background job, so both kinds of run can reuse each other.
            fingerprint = _compute_job_fingerprint(params, ref_a, ref_b, prompts, sampling, thresholds=thresholds)
            if not force:
                cached_run = store.find_by_fingerprint(fingerprint)
                if cached_run is not None and cached_run.status != "completed":
                    cached_run = None

        if plan:
            if json_output:
                payload: dict[str, Any] = {
                    "ok": problem is None,
                    "model_a": model_a,
                    "model_b": model_b,
                    "prompt_count": len(prompts),
                    "suite_source": suite_source,
                    "execution_plan": report.execution_plan.model_dump() if report.execution_plan else None,
                    "findings": [f.model_dump() for f in report.findings],
                    "vram_error": report.vram_error.model_dump() if report.vram_error else None,
                    "cached_run_id": cached_run.run_id if cached_run else None,
                }
                if problem is not None:
                    payload = _preflight_error_payload(ctx, report, problem, payload)
                elif cached_run is not None:
                    payload["next_actions"] = [_command("show", cached_run.run_id, "--json")]
                else:
                    payload["next_actions"] = [_replay_command(ctx, "--async", "--json", drop=("plan",))]
                _emit_json(payload)
            else:
                console.print(f"Plan for {len(prompts)} prompt(s) from {rich_escape(suite_source)}:")
                if report.execution_plan:
                    console.print(report.execution_plan.model_dump())
                for f in report.findings:
                    console.print(f"  {rich_escape(f'[{f.severity}]')} {rich_escape(f.code)}: {rich_escape(f.message)}")
                if cached_run is not None:
                    console.print(f"  A finished run has the same inputs: {cached_run.run_id}", markup=False)
            if problem is not None:
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            return

        # Async launch
        if run_async:
            bundle = start_async_diff_job(params, store=store)
            if json_output:
                _emit_json(
                    {
                        "ok": True,
                        "run_id": bundle.run_id,
                        "status": bundle.status,
                        "eta_sec": bundle.progress.eta_sec,
                        "reused_cache": bundle.status == "completed",
                        "warnings": [problem.message] if problem is not None else [],
                        "next_actions": _run_next_actions(bundle.run_id, bundle.status),
                    }
                )
            else:
                console.print(f"Started async run [cyan]{rich_escape(bundle.run_id)}[/cyan] (status={rich_escape(bundle.status)})")
                console.print(f"  Check: difflens status {rich_escape(bundle.run_id)} | Wait: difflens wait {rich_escape(bundle.run_id)}")
            return

        # Synchronous execution (finished run with the same inputs, SSH remote, or local DiffEngine)
        if cached_run is not None:
            bundle = cached_run
        elif exec_host is not None:
            from difflens.remote.ssh import run_remote_diff_job

            run_id = store.generate_run_id()
            payload = {
                "run_id": run_id,
                "model_a": ref_a.model_dump(),
                "model_b": ref_b.model_dump(),
                "prompts": [p.model_dump() for p in prompts],
                "suite_source": suite_source,
                "sampling": sampling.model_dump(),
                "thresholds": thresholds.model_dump(),
                "dtype": dtype,
                "gpu_index": effective_gpu,
                "sequential": effective_sequential,
                "top_n_internals": top_n_internals,
                "trust_remote_code": trust_remote_code,
            }
            try:
                bundle = run_remote_diff_job(exec_host, payload)
            except Exception as exc:
                remote_err = getattr(exc, "structured", None)  # for example OUT_OF_MEMORY with its remedies
                if not isinstance(remote_err, StructuredError):
                    remote_err = StructuredError(
                        error_code="REMOTE_SSH_FAILED",
                        message=str(exc),
                        remedies=[
                            RemedyOption(
                                flag=f"difflens doctor {exec_host}",
                                preserves_measurement=True,
                                note="Verify SSH connectivity, Python environment, and GPU availability.",
                            )
                        ],
                    )
                _fail(
                    remote_err,
                    EXIT_INFRA_OR_PREFLIGHT,
                    json_output=json_output,
                    suggested_command=_remedy_command(ctx, remote_err) or _command("doctor", exec_host, "--json"),
                )
            bundle.run_id = run_id
            bundle.model_a = ref_a
            bundle.model_b = ref_b
            bundle.preflight = report
            bundle.fingerprint = fingerprint
            store.save_run(bundle)
        else:
            from difflens.engine.diff_engine import DiffEngine
            from difflens.remote.leases import acquire_lease, release_lease

            run_id = store.generate_run_id()
            # A LeaseConflictError goes to `_classify_exception` below.
            lease = acquire_lease(
                gpu_key=_resolve_gpu_lease_key(effective_gpu),
                run_id=run_id,
                owner="cli",
                lease_dir=store.home / "leases",
            )
            engine: DiffEngine | None = None
            try:
                engine = DiffEngine(
                    ref_a,
                    ref_b,
                    dtype=dtype,
                    gpu_index=effective_gpu,
                    sequential=effective_sequential,
                    trust_remote_code=trust_remote_code,
                )
                bundle = engine.run_diff(
                    prompts,
                    sampling=sampling,
                    thresholds=thresholds,
                    preflight=report,
                    suite_source=suite_source,
                    top_n_internals=top_n_internals,
                    run_id=run_id,
                )
            finally:
                try:
                    if engine is not None:
                        engine.unload()
                except Exception:
                    pass
                release_lease(lease)
            bundle.fingerprint = fingerprint
            store.save_run(bundle)

        if json_output:
            _emit_json(
                {"ok": True, "reused_cache": cached_run is not None, **format_run_summary_json(bundle, store)}
            )
        else:
            if cached_run is not None:
                console.print(f"Reused run {bundle.run_id}: same models and settings. Use --force to run again.", markup=False)
            _print_run_summary_rich(bundle, store)

        if fail_on_regression and _is_regression_breach(bundle):
            raise typer.Exit(EXIT_REGRESSION_BREACH)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _fail(err, code, json_output=json_output, suggested_command=_remedy_command(ctx, err))


# ---------------------------------------------------------------------------
# `status` and `wait`
# ---------------------------------------------------------------------------


@app.command("status")
def cmd_status(
    run_id: Optional[str] = typer.Argument(None, help="Run ID to query. Without it, list recent runs."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check progress/status of a diff job, or list recent runs when no run ID is given."""
    if run_id is None:
        _show_run_list(20, json_output=json_output)
        return

    from difflens.jobs import get_job_status

    try:
        store = get_store()
        try:
            st = get_job_status(run_id, store=store)
        except FileNotFoundError:
            _fail_run_not_found(store, run_id, json_output=json_output)

        if json_output:
            _emit_json({**st, "next_actions": _run_next_actions(run_id, str(st.get("status")))})
        else:
            prog = st.get("progress") or {}
            console.print(
                f"Run [cyan]{rich_escape(run_id)}[/cyan]: status=[bold]{rich_escape(str(st.get('status')))}[/bold] "
                f"stage={rich_escape(str(prog.get('stage')))} ({prog.get('completed_prompts', 0)}/{prog.get('total_prompts', 0)}) "
                f"{rich_escape(str(prog.get('message', '')))}"
            )
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


@app.command("wait")
def cmd_wait(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="Run ID to wait for."),
    timeout: float = typer.Option(300.0, "--timeout", help="Maximum seconds to wait."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 10 if regressions breach threshold."),
    json_output: bool = typer.Option(False, "--json", help="Emit bounded JSON summary on completion."),
) -> None:
    """Wait for an asynchronous diff job to finish."""
    from difflens.jobs import wait_for_job

    try:
        store = get_store()
        try:
            bundle = wait_for_job(run_id, timeout_sec=timeout, store=store)
        except TimeoutError as exc:
            _fail(
                StructuredError(error_code="WAIT_TIMEOUT", message=f"{exc} The job still runs. Wait again."),
                EXIT_RUNTIME_ERROR,
                json_output=json_output,
                suggested_command=_replay_command(ctx),
                next_actions=[_command("status", run_id, "--json")],
                run_id=run_id,
            )
        except FileNotFoundError:
            _fail_run_not_found(store, run_id, json_output=json_output)

        job_error = bundle.error
        if job_error is None and bundle.status in {"failed", "cancelled"}:
            job_error = StructuredError(error_code=f"RUN_{bundle.status.upper()}", message=f"Run '{run_id}' {bundle.status}.")
        if json_output:
            summary = format_run_summary_json(bundle, store)
            _emit_json({"ok": True, **summary} if job_error is None else {**summary, **_error_payload(job_error)})
        else:
            _print_run_summary_rich(bundle, store)
            if job_error is not None:
                _emit_error(job_error, json_output=False)

        if bundle.status == "failed":
            if bundle.error is not None and _is_infra_error_code(bundle.error.error_code):
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            raise typer.Exit(EXIT_RUNTIME_ERROR)
        if bundle.status == "cancelled":
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if fail_on_regression and _is_regression_breach(bundle):
            raise typer.Exit(EXIT_REGRESSION_BREACH)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# `show` — Compact run view, prompt view, token X-Ray internals, snippet
# ---------------------------------------------------------------------------


def _describe_inflection(cached: TokenInternals) -> tuple[int | None, int | None, str]:
    """Return `(inflection_layer, largest_step_layer, summary)` for one token.

    Runs from older versions call the layer with the largest step the split, and say "Flat L0-L20" without
    a test that these layers are flat. For them, this applies the rules of `_summarize_inflection` in
    `engine/diff_engine.py` to the saved lens values. That module needs torch, and `show` must work without it.
    """
    is_old = cached.largest_step_layer is None and cached.inflection_summary.startswith(("Flat L0", "Diverges at L0"))
    if not is_old or not cached.delta_logit_lens:
        return cached.inflection_layer, cached.largest_step_layer, cached.inflection_summary

    gaps = [pt.delta_logit_diff for pt in cached.delta_logit_lens]
    end = cached.delta_logit_lens[-1]
    last = len(gaps) - 1
    note = re.search(r" \(truncated .*\)$", cached.inflection_summary)
    suffix = note.group(0) if note else ""
    peak_layer = max(range(len(gaps)), key=lambda x: abs(gaps[x]))
    peak, final = gaps[peak_layer], gaps[last]
    steps = [gaps[0], *(gaps[x] - gaps[x - 1] for x in range(1, len(gaps)))]
    step_layer = max(range(len(steps)), key=lambda x: abs(steps[x]))
    choices_differ_at_end = (end.logit_a_token_b - end.logit_a_token_a) * (end.logit_b_token_b - end.logit_b_token_a) < 0
    if not choices_differ_at_end and abs(peak) < 0.5:
        return None, step_layer, f"No meaningful split: the largest gap is {peak:+.2f} logit at L{peak_layer}{suffix}"
    if not choices_differ_at_end and abs(final) < 0.25 * abs(peak):
        return None, step_layer, (
            f"No lasting split: the gap peaks at L{peak_layer} ({peak:+.2f} logit) and closes to {final:+.2f} at L{last}{suffix}"
        )

    split = last
    while split > 0 and gaps[split - 1] * final > 0 and abs(gaps[split - 1]) >= 0.5 * abs(final):
        split -= 1
    before = "L0" if split == 1 else f"L0-L{split - 1}"
    largest_before = max((abs(g) for g in gaps[:split]), default=0.0)
    if split == 0:
        prefix = "Splits at L0"
    elif largest_before <= 0.1 * abs(final):
        prefix = f"Flat {before} -> Splits at L{split}"
    else:
        prefix = f"Not flat {before} (gap up to {largest_before:.2f}) -> Splits at L{split}"
    details = [f"gap {gaps[split]:+.2f} logit"]
    if split != last:
        details.append(f"{final:+.2f} at L{last}")
    if step_layer != split:
        details.append(f"largest step {steps[step_layer]:+.2f} at L{step_layer}")
    return split, step_layer, f"{prefix} ({', '.join(details)}){suffix}"


def _describe_dla(cached: TokenInternals) -> str:
    """Return the DLA summary with the sign of its peak, because the share of the shift hides the direction."""
    totals = {pt.layer: pt.total_delta_logit or 0.0 for pt in cached.block_dla}
    band = [layer for layer in cached.peak_layer_band if layer in totals]
    if not cached.dla_available or not band or re.search(r"toward|against", cached.dla_summary):
        return cached.dla_summary
    net = sum(totals[layer] for layer in band)
    direction = "toward token_b" if net > 0 else "toward token_a, against token_b"
    band_label = f"L{band[0]}" if len(band) == 1 else f"L{band[0]}-L{band[-1]}"
    return f"{cached.dla_summary.rstrip('.')}. {band_label} block total {net:+.2f} logit: pushes model B {direction}"


def _pushing_layers(cached: TokenInternals, *, sign: int) -> list[dict[str, Any]]:
    """Return the three layers that push model B most toward token_b (`sign=1`) or token_a (`sign=-1`)."""
    ranked = sorted(cached.block_dla, key=lambda pt: -sign * (pt.total_delta_logit or 0.0))
    return [
        {"layer": pt.layer, "total": pt.total_delta_logit, "attn": pt.attn_delta_logit, "mlp": pt.mlp_delta_logit}
        for pt in ranked[:3]
        if sign * (pt.total_delta_logit or 0.0) > 0
    ]


def _layer_checkpoints(cached: TokenInternals, split: int | None) -> list[dict[str, Any]]:
    """Return the few layers that show how the gap grows from the first layer to the last."""
    gaps = {pt.layer: pt.delta_logit_diff for pt in cached.delta_logit_lens}
    if not gaps:
        return []
    shift = {pt.layer: pt for pt in cached.residual_shift}
    roles: dict[int, list[str]] = {}
    for role, layer in (
        ("first", min(gaps)),
        ("before_split", None if split is None else split - 1),
        ("split", split),
        ("peak", max(gaps, key=lambda x: abs(gaps[x]))),
        ("last", max(gaps)),
    ):
        if layer is not None and layer in gaps:
            roles.setdefault(layer, []).append(role)
    return [
        {
            "layer": layer,
            "at": roles[layer],
            "delta_logit": round(gaps[layer], 2),
            "residual_l2": round(shift[layer].l2_delta, 2) if layer in shift else None,
        }
        for layer in sorted(roles)
    ]


def _top_candidates(tok: TokenDiff | None, cached: TokenInternals | None, side: Literal["a", "b"]) -> list[dict[str, Any]]:
    if tok is not None:
        found = [(c.token_text, c.prob) for c in (tok.top_k_a if side == "a" else tok.top_k_b)]
    else:
        items = cached.top_k_delta if cached is not None else []
        found = [(i.token_text, i.prob_a if side == "a" else i.prob_b) for i in items]
    found.sort(key=lambda pair: -pair[1])
    return [{**wrap_untrusted(text), "prob": round(prob, 4)} for text, prob in found[:5]]


def _internals_rerun_command(bundle: RunBundle) -> str | None:
    """Return a command that repeats this run and saves internals for more tokens."""
    if bundle.mode != "gpu_diff":
        return None
    words: list[object] = ["diff"]
    words += [ref.path if ref.kind == "local" else ref.raw for ref in (bundle.model_a, bundle.model_b)]
    base = next((ref.base_model for ref in (bundle.model_b, bundle.model_a) if ref.is_lora and ref.base_model), None)
    if base:
        words += ["--base", base]
    if bundle.preflight is not None and bundle.preflight.execution_plan is not None:
        words += ["--dtype", bundle.preflight.execution_plan.dtype]
    default = SamplingConfig()
    for flag, field in (("--k", "k"), ("--temp", "temperature"), ("--seed", "seed"), ("--max-tokens", "max_new_tokens")):
        if getattr(bundle.sampling, field) != getattr(default, field):
            words += [flag, getattr(bundle.sampling, field)]
    return _command(*words, "--from-run", bundle.run_id, "--top-n-internals", 20, "--async", "--json")


def _token_payload(
    bundle: RunBundle,
    p: PromptDiffResult,
    token_ref: str,
    side: Literal["a", "b"],
    pos: int,
    tok: TokenDiff | None,
    cached: TokenInternals | None,
    *,
    lens: bool,
    full: bool,
) -> dict[str, Any]:
    """Build the JSON for one token: a bounded summary, and the complete arrays only with `full`."""
    payload: dict[str, Any] = {
        "ok": True,
        "run_id": bundle.run_id,
        "token_ref": token_ref,
        "prompt_id": p.prompt_id,
        "side": side,
        "token_pos": pos,
        "evidence_type": "observational",
        "internals_cached": cached is not None,
    }
    if cached is not None:
        token_a, token_b = (cached.token_a_id, cached.token_a_text), (cached.token_b_id, cached.token_b_text)
    elif tok is not None:
        token_a, token_b = (tok.top1_id_a, tok.top1_text_a), (tok.top1_id_b, tok.top1_text_b)
    else:
        raise ValueError(f"Token '{token_ref}' has no data in run '{bundle.run_id}'.")
    payload["token_a"] = {"token_id": token_a[0], **wrap_untrusted(token_a[1])}
    payload["token_b"] = {"token_id": token_b[0], **wrap_untrusted(token_b[1])}
    payload["top_k_a"] = _top_candidates(tok, cached, "a")
    payload["top_k_b"] = _top_candidates(tok, cached, "b")
    payload["kl"] = round(tok.kl, 5) if tok is not None else None
    if tok is not None and (full or not lens):
        payload["token_diff"] = {
            "token_id": tok.token_id,
            "token_text": wrap_untrusted(tok.token_text),
            "kl": round(tok.kl, 5),
            "js": round(tok.js, 5),
            "prob_a": round(tok.prob_a, 5),
            "prob_b": round(tok.prob_b, 5),
            "top1_a": wrap_untrusted(tok.top1_text_a),
            "top1_prob_a": round(tok.top1_prob_a, 5),
            "top1_b": wrap_untrusted(tok.top1_text_b),
            "top1_prob_b": round(tok.top1_prob_b, 5),
            "is_confident_flip": tok.is_confident_flip,
            "is_rank1_flip": tok.is_rank1_flip,
        }

    show_cmd = ("show", bundle.run_id, token_ref)
    if cached is None:
        rerun = _internals_rerun_command(bundle)
        other = _top_token_ref(p) if p.internals else None
        if token_ref in p.internals_errors:
            payload["internals_error"] = p.internals_errors[token_ref]
        payload["note"] = "This run has no layer data for this token." + (
            " The `difflens diff` command in next_actions computes it for the 20 most different tokens." if rerun else ""
        )
        payload["next_actions"] = [
            *([_command("show", bundle.run_id, other, "--lens", "--json")] if other else []),
            *([rerun] if rerun else []),
        ]
        return payload

    split, largest_step, inflection_summary = _describe_inflection(cached)
    payload["token_a_text"] = wrap_untrusted(cached.token_a_text)
    payload["token_b_text"] = wrap_untrusted(cached.token_b_text)
    payload["lens_available"] = cached.lens_available
    if not cached.lens_available:
        payload["lens_unavailable_reason"] = cached.lens_unavailable_reason
    if cached.layer_count_mismatch:
        payload["num_layers"] = {"a": cached.num_layers_a, "b": cached.num_layers_b}
    if cached.oov_input_tokens_a or cached.oov_input_tokens_b:
        payload["replaced_input_tokens"] = {"a": cached.oov_input_tokens_a, "b": cached.oov_input_tokens_b}
    payload["inflection_layer"] = split
    payload["largest_step_layer"] = largest_step
    payload["inflection_summary"] = inflection_summary
    payload["dla_available"] = cached.dla_available
    if not cached.dla_available:
        payload["dla_unavailable_reason"] = cached.dla_unavailable_reason
    payload["dla_summary"] = _describe_dla(cached)
    if lens:
        payload["layer_checkpoints"] = _layer_checkpoints(cached, split)
        payload["layers_toward_token_b"] = _pushing_layers(cached, sign=1)
        payload["layers_toward_token_a"] = _pushing_layers(cached, sign=-1)
    if full:
        arrays = _wrap_internals_dict(cached.model_dump())
        for key in ("top_k_delta", "delta_logit_lens", "residual_shift", "block_dla"):
            payload[key] = arrays[key]
        for key in ("peak_layer_band", "dla_residual_rel_error", "lens_last_layer_error"):
            payload[key] = arrays[key]

    payload["next_actions"] = [
        *([_command(*show_cmd, "--lens", "--json")] if not lens and not full else []),
        *([_command(*show_cmd, "--lens", "--full", "--json")] if lens and not full else []),
        _command(*show_cmd, "--snippet"),
    ]
    return payload


def _check_token_ref(
    bundle: RunBundle,
    p: PromptDiffResult,
    token_ref: str,
    side: Literal["a", "b"],
    pos: int,
    *,
    flags: list[str],
    json_output: bool,
) -> None:
    """Stop with NOT_FOUND unless the run has data for this token."""
    scored_side = _lockstep_side(p)
    has_scores = side == scored_side and any(t.pos == pos for t in p.lockstep_tokens)
    if has_scores or any(v.side == side and v.token_pos == pos for v in p.internals.values()):
        return
    completion = p.completion_token_ids_a if side == "a" else p.completion_token_ids_b
    if "--snippet" in flags and pos < len(completion):
        return  # a snippet needs only the token IDs

    top_ref = _top_token_ref(p)
    if not p.lockstep_tokens and not p.internals:
        message = f"Run '{bundle.run_id}' has no token scores for prompt '{p.prompt_id}'."
        if bundle.mode == "results_diff":
            message += " It compares saved text only. A GPU diff gives token scores."
    elif side != scored_side and p.lockstep_tokens:
        message = f"Side '{side}' of prompt '{p.prompt_id}' has no token scores in this run. They exist for side '{scored_side}'."
        if any(t.pos == pos for t in p.lockstep_tokens):
            top_ref = f"{p.prompt_id}.{scored_side}.t{pos}"
    else:
        last = max((t.pos for t in p.lockstep_tokens), default=0)
        message = f"Token '{token_ref}' is not in run '{bundle.run_id}'. Valid positions are t0 to t{last}."
    _fail_ref_not_found(
        bundle,
        token_ref,
        message,
        json_output=json_output,
        prompt=p,
        suggested_command=_command("show", bundle.run_id, top_ref or p.prompt_id, *(flags if top_ref else ["--json"])),
    )


@app.command("show")
def cmd_show(
    run_id: str = typer.Argument(..., help="Run ID to inspect. `difflens list` shows the run IDs."),
    token_ref: Optional[str] = typer.Argument(None, help="Optional prompt ID (e.g. g1) or token ref (e.g. g1.b.t4)."),
    lens: bool = typer.Option(False, "--lens", help="Add a summary of the layers for a token ref. With --full, add every layer."),
    annotations: bool = typer.Option(False, "--annotations", help="Include human annotations."),
    snippet: bool = typer.Option(False, "--snippet", help="Output minimal Python repro snippet for a token ref."),
    full: bool = typer.Option(False, "--full", help="Include full untruncated output. For a whole run this can pass 700 KB."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Inspect a cached run, a specific prompt, or a single diverged token."""
    try:
        store = get_store()
        bundle = _load_run_or_fail(store, run_id, json_output=json_output)

        # A token ref always has the form `<prompt_id>.<a|b>.t<pos>`, but a prompt ID can look the same.
        is_token_ref = (
            token_ref is not None
            and TOKEN_REF_RE.match(token_ref.strip()) is not None
            and not any(p.prompt_id == token_ref for p in bundle.prompts)
        )
        flags = [f for f, on in (("--lens", lens), ("--snippet", snippet), ("--full", full), ("--json", json_output)) if on]
        if (lens or snippet) and not is_token_ref:
            if token_ref is None:
                candidates = sorted(bundle.prompts, key=lambda p: p.triage_score, reverse=True)
            else:
                candidates = [_find_prompt_or_fail(bundle, token_ref, json_output=json_output)]
            best = next((p for p in candidates if p.internals), None) or next(iter(candidates), None)
            best_ref = _top_token_ref(best) if best is not None else None
            _fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message="--lens and --snippet need a token ref: difflens show <run_id> <prompt_id>.<a|b>.t<pos>",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command=_command("show", run_id, *([best_ref, *flags] if best_ref else ["--json"])),
            )

        # Case 1: Run-level view
        if token_ref is None:
            if full:
                if json_output:
                    _emit_json(_wrap_bundle_for_full_json(bundle))
                else:
                    _print_run_summary_rich(bundle, store)
                return

            if json_output:
                _emit_json({"ok": True, **format_run_summary_json(bundle, store, include_annotations=annotations)})
            else:
                _print_run_summary_rich(bundle, store)
                if annotations and bundle.annotations:
                    console.print("\n[bold]Annotations:[/bold]")
                    for a in bundle.annotations:
                        console.print(
                            f"  - {rich_escape(f'[{a.prompt_id}]')} ({rich_escape(a.label)}) "
                            f"{rich_escape(a.note)} [dim]by {rich_escape(a.author)}[/dim]"
                        )
            return

        # Case 2: Token-level view (`<prompt_id>.<a|b>.t<pos>`)
        if is_token_ref:
            prompt_id, side, pos = parse_token_ref(token_ref)
            token_ref = f"{prompt_id}.{side}.t{pos}"
            p = _find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
            _check_token_ref(bundle, p, token_ref, side, pos, flags=flags, json_output=json_output)

            if snippet:
                from difflens.engine.snippets import generate_repro_snippet  # works without torch

                code = generate_repro_snippet(bundle, p, pos, side=side)
                if json_output:
                    _emit_json({"ok": True, "run_id": run_id, "token_ref": token_ref, "snippet": code})
                else:
                    sys.stdout.write(code + ("\n" if not code.endswith("\n") else ""))
                return

            # The scores of the other side must never appear under this token ref.
            tok = next((t for t in p.lockstep_tokens if t.pos == pos), None) if side == _lockstep_side(p) else None
            cached = next((v for v in p.internals.values() if v.side == side and v.token_pos == pos), None)
            payload = _token_payload(bundle, p, token_ref, side, pos, tok, cached, lens=lens, full=full)

            if json_output:
                _emit_json(payload)
            else:
                console.print(f"[bold]Token {rich_escape(token_ref)}[/bold] [yellow](evidence_type: observational)[/yellow]")
                if tok is not None:
                    console.print(
                        f"  KL={tok.kl:.4f} | A top1={tok.top1_text_a!r} ({tok.top1_prob_a:.3f}) | "
                        f"B top1={tok.top1_text_b!r} ({tok.top1_prob_b:.3f})",
                        markup=False,
                    )
                if cached is not None:
                    console.print(f"  Layers: {payload['inflection_summary']}", markup=False, soft_wrap=True)
                    if payload["dla_summary"]:
                        console.print(f"  DLA: {payload['dla_summary']}", markup=False, soft_wrap=True)
                else:
                    console.print(f"  {payload['note']}", markup=False, soft_wrap=True)
                for action in payload["next_actions"][:1]:
                    console.print(f"  Next: {action}", markup=False, soft_wrap=True)
            return

        # Case 3: Prompt-level view (`<prompt_id>`)
        p = _find_prompt_or_fail(bundle, token_ref, json_output=json_output)

        top_ref = _top_token_ref(p)
        token_view = [_command("show", run_id, top_ref, *(["--lens"] if p.internals else []), "--json")] if top_ref else []
        prompt_anns = [a.model_dump() for a in bundle.annotations if a.prompt_id == p.prompt_id]
        prompt_payload: dict[str, Any] = {
            "ok": True,
            "run_id": run_id,
            "prompt_id": p.prompt_id,
            "tag": p.tag,
            "category": p.category,
            "prompt_text": wrap_untrusted(p.prompt_text if full else _truncate_words(p.prompt_text, max_words=80, max_chars=480)),
            "error": p.error,
            "check_delta": p.check_delta,
            "passed_a": p.passed_a,
            "passed_b": p.passed_b,
            "checks_a": [c.model_dump() for c in p.checks_a],
            "checks_b": [c.model_dump() for c in p.checks_b],
            "stop_reason_a": p.stop_reason_a,
            "stop_reason_b": p.stop_reason_b,
            "confident_flips": p.confident_flips,
            "rank1_flips": p.rank1_flips,
            "mean_kl": round(p.mean_kl, 4),
            "max_kl": round(p.max_kl, 4),
            "top_token_ref": top_ref,
            "cached_internals_refs": list(p.internals.keys()),
            "next_actions": [*token_view, _command("show", run_id, "--json")],
            "output_a": wrap_untrusted(p.text_a if full else _truncate_words(p.text_a, max_words=80, max_chars=480)),
            "output_b": wrap_untrusted(p.text_b if full else _truncate_words(p.text_b, max_words=80, max_chars=480)),
        }
        if full:
            prompt_payload["text_a"] = wrap_untrusted(p.text_a)
            prompt_payload["text_b"] = wrap_untrusted(p.text_b)
            prompt_payload["segments_a"] = [
                {**seg.model_dump(), "text": wrap_untrusted(seg.text)} for seg in p.segments_a
            ]
            prompt_payload["segments_b"] = [
                {**seg.model_dump(), "text": wrap_untrusted(seg.text)} for seg in p.segments_b
            ]
        if annotations or prompt_anns:
            prompt_payload["annotations"] = prompt_anns

        if json_output:
            _emit_json(prompt_payload)
        else:
            console.print(
                f"[bold]Prompt {rich_escape(p.prompt_id)}[/bold] ({rich_escape(p.tag)}) | check_delta={rich_escape(p.check_delta)}"
            )
            text_a_disp = p.text_a if full else p.text_a[:200]
            text_b_disp = p.text_b if full else p.text_b[:200]
            console.print(f"  Model A ({p.stop_reason_a}): {text_a_disp}", markup=False)
            console.print(f"  Model B ({p.stop_reason_b}): {text_b_disp}", markup=False)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# `annotate`, `pin`, `export`, `doctor`
# ---------------------------------------------------------------------------


@app.command("annotate")
def cmd_annotate(
    run_id: str = typer.Argument(..., help="Run ID to annotate."),
    prompt_id: str = typer.Argument(..., help="Prompt ID within the run."),
    label: Literal["expected_change", "regression", "noise", "investigate", "other"] = typer.Option(
        "expected_change", "--label", help="Annotation label."
    ),
    note: str = typer.Option("", "--note", help="Freeform explanation."),
    author: str = typer.Option("user", "--author", help="Annotation author."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Attach a human/agent annotation to a prompt in a cached run."""
    try:
        store = get_store()
        bundle = _load_run_or_fail(store, run_id, json_output=json_output)

        _find_prompt_or_fail(bundle, prompt_id, json_output=json_output)

        ann = Annotation(prompt_id=prompt_id, label=label, note=note, author=author)
        store.add_annotation(run_id, ann)
        if json_output:
            _emit_json({"ok": True, "run_id": run_id, "annotation": ann.model_dump()})
        else:
            console.print(
                f"Annotated [cyan]{rich_escape(run_id)}/{rich_escape(prompt_id)}[/cyan] as [bold]{rich_escape(label)}[/bold]."
            )
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


@app.command("pin")
def cmd_pin(
    run_id: str = typer.Argument(..., help="Run ID containing the prompt."),
    prompt_id: str = typer.Argument(..., help="Prompt ID to pin into a regression suite."),
    suite: Path = typer.Option(Path("difflens.yaml"), "--suite", help="Target difflens.yaml or .jsonl suite."),
    tag: Optional[Literal["target", "guard", "neutral"]] = typer.Option(None, "--tag", help="Override prompt tag."),
    check: Optional[str] = typer.Option(None, "--check", help="Optional check shorthand (json, no_loop, contains:..., regex:...)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Pin a prompt from a run into a suite file (difflens.yaml or JSONL)."""
    try:
        store = get_store()
        bundle = _load_run_or_fail(store, run_id, json_output=json_output)

        p = _find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
        item = _prompt_item_from_result(
            p,
            tag_override=tag,
            extra_checks=_build_check_from_shorthand(check),
        )
        dest = pin_to_suite_file(suite, item)
        if json_output:
            _emit_json({"ok": True, "pinned": True, "run_id": run_id, "prompt_id": prompt_id, "suite_path": str(dest)})
        else:
            console.print(f"Pinned [cyan]{rich_escape(prompt_id)}[/cyan] to [green]{rich_escape(str(dest))}[/green].")
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


@app.command("export")
def cmd_export(
    run_id: str = typer.Argument(..., help="Run ID to export."),
    html: Optional[Path] = typer.Option(None, "--html", help="Output path for self-contained offline HTML report."),
    bundle_out: Optional[Path] = typer.Option(None, "--bundle", help="Output path for portable .difflens JSON bundle."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Export a cached run as an offline HTML report and/or portable .difflens bundle."""
    try:
        store = get_store()
        bundle = _load_run_or_fail(store, run_id, json_output=json_output)

        if html is None and bundle_out is None:
            html = Path(f"{run_id}.html")

        result: dict[str, Any] = {"ok": True, "run_id": run_id}
        if html is not None:
            html = html.expanduser()
            export_run_html(bundle, output_path=html)
            resolved = str(html.resolve())
            bundle.html_report_path = resolved
            store.save_run(bundle)
            result["html_path"] = resolved

        if bundle_out is not None:
            exported = store.export_bundle(run_id, bundle_out)
            result["bundle_path"] = str(exported.expanduser().resolve())

        if json_output:
            _emit_json(result)
        else:
            if "html_path" in result:
                console.print(f"Exported offline HTML report -> [green]{rich_escape(result['html_path'])}[/green]")
            if "bundle_path" in result:
                console.print(f"Exported portable bundle -> [green]{rich_escape(result['bundle_path'])}[/green]")
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


@app.command("doctor")
def cmd_doctor(
    host: Optional[str] = typer.Argument(None, help="Optional SSH host alias (omit for local host)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check Python, DiffLens, GPU, and SSH readiness on local or remote host."""
    from difflens.remote.ssh import doctor_host

    try:
        info = doctor_host(host)
        if json_output:
            if info.get("ok") is False:
                host_err = StructuredError(
                    error_code="HOST_NOT_READY",
                    message=str(info.get("error") or "The host is not ready."),
                    details={"missing": info.get("missing") or []},
                )
                info = {**info, **_error_payload(host_err)}
            _emit_json(info)
        else:
            ok = info.get("ok", True)
            label = rich_escape(host or "local")
            console.print(f"Doctor ({label}): {'[green]OK[/green]' if ok else '[red]ISSUES DETECTED[/red]'}")
            for k, v in info.items():
                console.print(f"  {k}: {v}", markup=False)

        if info.get("ok") is False:
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# `skill` subcommands
# ---------------------------------------------------------------------------


def _print_skill() -> None:
    sys.stdout.write(read_skill_text())
    sys.stdout.flush()


@skill_app.callback(invoke_without_command=True)
def cmd_skill(ctx: typer.Context) -> None:
    """Print the bundled DiffLens agent SKILL.md, or install it with `install`."""
    if ctx.invoked_subcommand is None:
        _print_skill()


@skill_app.command("show")
def cmd_skill_show() -> None:
    """Print the bundled DiffLens agent SKILL.md."""
    _print_skill()


@skill_app.command("install")
def cmd_skill_install(
    target_dir: Path = typer.Option(Path("."), "--dir", help="Directory where SKILL.md should be copied."),
) -> None:
    """Copy the bundled SKILL.md into the target directory."""
    dest_dir = target_dir.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "SKILL.md"
    dest.write_text(read_skill_text(), encoding="utf-8")
    console.print(f"Installed DiffLens SKILL.md -> [green]{dest}[/green]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
