"""DiffLens CLI built with Typer and Rich."""

from __future__ import annotations

import json
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Literal, Optional

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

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
    parse_token_ref,
)
from difflens.checks import load_suite, pin_prompt_to_suite
from difflens.export_html import export_run_html
from difflens.schemas import (
    Annotation,
    PromptDiffResult,
    PromptItem,
    RemedyOption,
    RunBundle,
    SamplingConfig,
    StructuredError,
    ThresholdConfig,
    wrap_untrusted,
)
from difflens.skill import read_skill_text
from difflens.specs import parse_model_ref, validate_same_host
from difflens.storage import RunStore, get_store

app = typer.Typer(
    name="difflens",
    help="DiffLens — git diff for LLM checkpoints.",
    add_completion=False,
    no_args_is_help=False,
)
skill_app = typer.Typer(help="Inspect or install the bundled DiffLens agent SKILL.md.")
app.add_typer(skill_app, name="skill")

console = Console(stderr=False)
err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Helpers: JSON emission, bounded agent summaries, server launch
# ---------------------------------------------------------------------------


def _emit_json(payload: Any) -> None:
    """Write strictly valid JSON to stdout without Rich ANSI formatting."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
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
        side = p.lockstep_source if p.lockstep_source in {"a", "b"} else "b"
        top_token_ref: str | None = None
        if p.internals:
            top_token_ref = next(iter(p.internals.keys()))
        elif p.lockstep_tokens:
            peak = max(p.lockstep_tokens, key=lambda t: t.kl)
            top_token_ref = f"{p.prompt_id}.{side}.t{peak.pos}"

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
                "top_token_ref": top_token_ref,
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
        "total_prompts_omitted": max(0, len(sorted_prompts) - len(top_items)),
        "run_file": str(store.run_file(bundle.run_id)),
        "html_report_path": bundle.html_report_path,
        "annotations_count": len(bundle.annotations),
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
        or bundle.coverage.non_finite_prompts > 0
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
                            flag="POST /api/worker/unload",
                            preserves_measurement=True,
                            note="Unload any cached live GUI/API model holding the GPU lease",
                        ),
                        RemedyOption(
                            flag="--gpu <other_index>",
                            preserves_measurement=True,
                            note="Target another free GPU or wait for the active DiffLens job to finish.",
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
            try:
                import torch

                oom_cls = getattr(torch, "OutOfMemoryError", None)
                cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
                if (oom_cls and isinstance(exc, oom_cls)) or (cuda_oom_cls and isinstance(exc, cuda_oom_cls)):
                    is_oom = True
            except Exception:
                pass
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


def _emit_error(err: StructuredError, *, json_output: bool) -> None:
    if json_output:
        _emit_json({"ok": False, "error": err.model_dump()})
    else:
        err_console.print(f"[bold red]{rich_escape(err.error_code)}[/bold red]: {rich_escape(err.message)}")
        for rem in err.remedies:
            tag = "[green]preserves measurement[/green]" if rem.preserves_measurement else "[yellow]changes measurement[/yellow]"
            err_console.print(f"  - {rich_escape(rem.flag)} ({tag}): {rich_escape(rem.note)}")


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
    store = get_store()
    try:
        store.load_run(run_id)
    except FileNotFoundError:
        err_console.print(f"[red]Run '{rich_escape(run_id)}' not found.[/red]")
        raise typer.Exit(EXIT_RUNTIME_ERROR)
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
# `check` — Static preflight
# ---------------------------------------------------------------------------


@app.command("check")
def cmd_check(
    model_a: str = typer.Argument(..., help="Model A path, HF Hub ID, or host:path."),
    model_b: str = typer.Argument(..., help="Model B path, HF Hub ID, or host:path."),
    base: Optional[str] = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    dtype: str = typer.Option("bf16", "--dtype", help="Target dtype (bf16, fp16, fp32)."),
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

        if json_output:
            _emit_json(report.model_dump())
        else:
            status_str = "[bold green]OK[/bold green]" if (report.ok and not report.has_fatal and report.vram_error is None) else "[bold red]FAILED[/bold red]"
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
                    f"est_peak={ep.estimated_peak_vram_gb:.1f}GB, safe={ep.safe}"
                )
            if report.vram_error:
                _emit_error(report.vram_error, json_output=False)

        if not report.ok or report.has_fatal or report.vram_error is not None:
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
        None, "--results", help="Zero-GPU diff of two eval JSONL files (A B)."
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
    dtype: str = typer.Option("bf16", "--dtype", help="Weight precision (bf16, fp16, fp32)."),
    top_n_internals: int = typer.Option(5, "--top-n-internals", min=0, help="Precompute internals for top-N diverged tokens."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow custom HuggingFace modeling code."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 10 if regressions breach threshold."),
    json_output: bool = typer.Option(False, "--json", help="Emit bounded agent-friendly JSON output."),
) -> None:
    """Compare two LLM checkpoints or two eval results JSONL files."""
    try:
        store = get_store()

        # 1) Zero-GPU results diff mode
        if results is not None:
            from difflens.results_diff import run_results_diff

            res_a, res_b = results
            thresholds = ThresholdConfig()
            if suite is not None:
                _, cfg, _ = load_suite(suite)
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
                _emit_json(format_run_summary_json(bundle, store))
            else:
                _print_run_summary_rich(bundle, store)

            if fail_on_regression and _is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        # 2) GPU diff mode (optionally seeded by --from-run)
        prev_bundle: RunBundle | None = None
        if from_run is not None:
            try:
                prev_bundle = store.load_run(from_run)
            except FileNotFoundError:
                _emit_error(
                    StructuredError(error_code="RUN_NOT_FOUND", message=f"Earlier run '{from_run}' not found."),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_RUNTIME_ERROR)
            if model_a is None and prev_bundle.mode == "gpu_diff":
                model_a = prev_bundle.model_a.raw
            if model_b is None and prev_bundle.mode == "gpu_diff":
                model_b = prev_bundle.model_b.raw

        if not model_a or not model_b:
            msg = "Provide <model_a> and <model_b>, or use --results <a.jsonl> <b.jsonl>."
            if json_output:
                _emit_json({"ok": False, "error": {"error_code": "USAGE_ERROR", "message": msg}})
            else:
                err_console.print(f"[red]{rich_escape(msg)}[/red]")
            raise typer.Exit(EXIT_USAGE_ERROR)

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
            if suite is not None:
                loaded_items, cfg, _ = load_suite(suite)
                suite_map = {item.id: item for item in loaded_items}
                if cfg is not None:
                    thresholds = cfg.thresholds.model_copy(deep=True)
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
            prompts, cfg, suite_source = load_suite(suite)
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

        if plan:
            if json_output:
                _emit_json(
                    {
                        "ok": report.ok and not report.has_fatal and report.vram_error is None,
                        "prompt_count": len(prompts),
                        "suite_source": suite_source,
                        "execution_plan": report.execution_plan.model_dump() if report.execution_plan else None,
                        "findings": [f.model_dump() for f in report.findings],
                        "vram_error": report.vram_error.model_dump() if report.vram_error else None,
                    }
                )
            else:
                console.print(f"Plan for {len(prompts)} prompt(s) from {rich_escape(suite_source)}:")
                if report.execution_plan:
                    console.print(report.execution_plan.model_dump())
                for f in report.findings:
                    console.print(f"  {rich_escape(f'[{f.severity}]')} {rich_escape(f.code)}: {rich_escape(f.message)}")
            if not report.ok or report.has_fatal or report.vram_error is not None:
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            return

        if not report.ok or report.has_fatal or report.vram_error is not None:
            if report.vram_error is not None:
                _emit_error(report.vram_error, json_output=json_output)
            else:
                fatals = [f for f in report.findings if f.severity == "fatal"]
                msg = "; ".join(f"{f.code}: {f.message}" for f in fatals) or "Preflight failed."
                remedies = [
                    RemedyOption(flag=f.fix_hint, preserves_measurement=True, note=f.message)
                    for f in fatals
                    if f.fix_hint
                ]
                _emit_error(
                    StructuredError(
                        error_code="PREFLIGHT_FAILED",
                        message=msg,
                        details={"findings": [f.model_dump() for f in report.findings]},
                        remedies=remedies,
                    ),
                    json_output=json_output,
                )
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

        # Async launch
        if run_async:
            from difflens.jobs import start_async_diff_job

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
            bundle = start_async_diff_job(params, store=store)
            if json_output:
                _emit_json(
                    {
                        "run_id": bundle.run_id,
                        "status": bundle.status,
                        "eta_sec": bundle.progress.eta_sec,
                    }
                )
            else:
                console.print(f"Started async run [cyan]{rich_escape(bundle.run_id)}[/cyan] (status={rich_escape(bundle.status)})")
                console.print(f"  Check: difflens status {rich_escape(bundle.run_id)} | Wait: difflens wait {rich_escape(bundle.run_id)}")
            return

        # Synchronous execution (SSH remote or local DiffEngine)
        if exec_host is not None:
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
                _emit_error(
                    StructuredError(
                        error_code="REMOTE_SSH_FAILED",
                        message=str(exc),
                        remedies=[
                            RemedyOption(
                                flag=f"difflens doctor {exec_host}",
                                preserves_measurement=True,
                                note="Verify SSH connectivity, Python environment, and GPU availability.",
                            )
                        ],
                    ),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            bundle.run_id = run_id
            bundle.model_a = ref_a
            bundle.model_b = ref_b
            bundle.preflight = report
            store.save_run(bundle)
        else:
            from difflens.engine.diff_engine import DiffEngine
            from difflens.remote.leases import LeaseConflictError, acquire_lease, release_lease

            run_id = store.generate_run_id()
            gpu_key = _resolve_gpu_lease_key(effective_gpu)
            try:
                lease = acquire_lease(
                    gpu_key=gpu_key,
                    run_id=run_id,
                    owner="cli",
                    lease_dir=store.home / "leases",
                )
            except LeaseConflictError as exc:
                _emit_error(
                    StructuredError(
                        error_code="GPU_LEASE_CONFLICT",
                        message=str(exc),
                        recoverable=True,
                        details={"gpu_key": exc.gpu_key, "holder": exc.holder},
                        remedies=[
                            RemedyOption(
                                flag="POST /api/worker/unload",
                                preserves_measurement=True,
                                note="Unload any cached live GUI/API model holding the GPU lease",
                            ),
                            RemedyOption(
                                flag="--gpu <other_index>",
                                preserves_measurement=True,
                                note="Select another free GPU or wait for the active DiffLens job to finish.",
                            ),
                        ],
                    ),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)

            engine = DiffEngine(
                ref_a,
                ref_b,
                dtype=dtype,
                gpu_index=effective_gpu,
                sequential=effective_sequential,
                trust_remote_code=trust_remote_code,
            )
            try:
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
                    engine.unload()
                except Exception:
                    pass
                release_lease(lease)
            store.save_run(bundle)

        if json_output:
            _emit_json(format_run_summary_json(bundle, store))
        else:
            _print_run_summary_rich(bundle, store)

        if fail_on_regression and _is_regression_breach(bundle):
            raise typer.Exit(EXIT_REGRESSION_BREACH)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = _classify_exception(exc)
        _emit_error(err, json_output=json_output)
        raise typer.Exit(code)


# ---------------------------------------------------------------------------
# `status` and `wait`
# ---------------------------------------------------------------------------


@app.command("status")
def cmd_status(
    run_id: str = typer.Argument(..., help="Run ID to query."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check progress/status of a diff job."""
    from difflens.jobs import get_job_status

    try:
        store = get_store()
        try:
            st = get_job_status(run_id, store=store)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if json_output:
            _emit_json(st)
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
            _emit_error(
                StructuredError(error_code="WAIT_TIMEOUT", message=str(exc)),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if json_output:
            _emit_json(format_run_summary_json(bundle, store))
        else:
            _print_run_summary_rich(bundle, store)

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


@app.command("show")
def cmd_show(
    run_id: str = typer.Argument(..., help="Run ID to inspect."),
    token_ref: Optional[str] = typer.Argument(None, help="Optional prompt ID (e.g. g1) or token ref (e.g. g1.b.t4)."),
    lens: bool = typer.Option(False, "--lens", help="Include Delta Logit Lens, Residual Shift, and Block DLA."),
    annotations: bool = typer.Option(False, "--annotations", help="Include human annotations."),
    snippet: bool = typer.Option(False, "--snippet", help="Output minimal Python repro snippet for a token ref."),
    full: bool = typer.Option(False, "--full", help="Include full untruncated output."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Inspect a cached run, a specific prompt, or a single diverged token."""
    try:
        store = get_store()
        try:
            bundle = store.load_run(run_id)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        # Case 1: Run-level view
        if token_ref is None:
            if full:
                if json_output:
                    _emit_json(_wrap_bundle_for_full_json(bundle))
                else:
                    _print_run_summary_rich(bundle, store)
                return

            if json_output:
                _emit_json(format_run_summary_json(bundle, store, include_annotations=annotations))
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
        if TOKEN_REF_RE.match(token_ref.strip()):
            prompt_id, side, pos = parse_token_ref(token_ref)
            p = next((x for x in bundle.prompts if x.prompt_id == prompt_id), None)
            if p is None:
                _emit_error(
                    StructuredError(error_code="PROMPT_NOT_FOUND", message=f"Prompt '{prompt_id}' not found in '{run_id}'."),
                    json_output=json_output,
                )
                raise typer.Exit(EXIT_RUNTIME_ERROR)

            if snippet:
                from difflens.engine.snippets import generate_repro_snippet

                code = generate_repro_snippet(bundle, p, pos, side=side)
                if json_output:
                    _emit_json({"run_id": run_id, "token_ref": token_ref, "snippet": code})
                else:
                    sys.stdout.write(code + ("\n" if not code.endswith("\n") else ""))
                return

            tok = next((t for t in p.lockstep_tokens if t.pos == pos), None)
            cached = p.internals.get(token_ref)
            if cached is None:
                cached = next((v for v in p.internals.values() if v.side == side and v.token_pos == pos), None)

            payload: dict[str, Any] = {
                "run_id": run_id,
                "token_ref": token_ref,
                "prompt_id": prompt_id,
                "side": side,
                "token_pos": pos,
                "evidence_type": "observational",
            }
            if tok is not None:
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

            if cached is not None:
                payload["internals_cached"] = True
                payload["token_a_text"] = wrap_untrusted(cached.token_a_text)
                payload["token_b_text"] = wrap_untrusted(cached.token_b_text)
                payload["top_k_delta"] = [
                    {
                        **item.model_dump(exclude={"token_text"}),
                        "token_text": wrap_untrusted(item.token_text),
                    }
                    for item in cached.top_k_delta
                ]
                if lens or cached.delta_logit_lens:
                    payload["inflection_layer"] = cached.inflection_layer
                    payload["inflection_summary"] = cached.inflection_summary
                    payload["peak_layer_band"] = cached.peak_layer_band
                    payload["delta_logit_lens"] = [
                        _wrap_lens_point_dict(pt.model_dump()) for pt in cached.delta_logit_lens
                    ]
                    payload["residual_shift"] = [pt.model_dump() for pt in cached.residual_shift]
                    payload["block_dla"] = [pt.model_dump() for pt in cached.block_dla]
                    payload["dla_available"] = cached.dla_available
                    payload["dla_unavailable_reason"] = cached.dla_unavailable_reason
                    payload["dla_residual_rel_error"] = cached.dla_residual_rel_error
                    payload["dla_summary"] = cached.dla_summary
            else:
                payload["internals_cached"] = False
                if lens:
                    payload["note"] = "Observational internals not cached for this token; run live worker or increase --top-n-internals."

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
                    console.print(
                        f"  Inflection: {cached.inflection_layer} — {cached.inflection_summary}",
                        markup=False,
                    )
                    if cached.dla_summary:
                        console.print(f"  DLA: {cached.dla_summary}", markup=False)
                else:
                    console.print("  [dim]Internals not cached for this token.[/dim]")
            return

        # Case 3: Prompt-level view (`<prompt_id>`)
        p = next((x for x in bundle.prompts if x.prompt_id == token_ref), None)
        if p is None:
            _emit_error(
                StructuredError(error_code="PROMPT_NOT_FOUND", message=f"Prompt or token ref '{token_ref}' not found in '{run_id}'."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        prompt_anns = [a.model_dump() for a in bundle.annotations if a.prompt_id == p.prompt_id]
        prompt_payload: dict[str, Any] = {
            "run_id": run_id,
            "prompt_id": p.prompt_id,
            "tag": p.tag,
            "category": p.category,
            "prompt_text": wrap_untrusted(p.prompt_text if full else _truncate_words(p.prompt_text, max_words=80, max_chars=480)),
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
            "cached_internals_refs": list(p.internals.keys()),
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
        try:
            bundle = store.load_run(run_id)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if not any(p.prompt_id == prompt_id for p in bundle.prompts):
            _emit_error(
                StructuredError(error_code="PROMPT_NOT_FOUND", message=f"Prompt '{prompt_id}' not found in '{run_id}'."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        ann = Annotation(prompt_id=prompt_id, label=label, note=note, author=author)
        store.add_annotation(run_id, ann)
        if json_output:
            _emit_json({"run_id": run_id, "annotation": ann.model_dump()})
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
        try:
            bundle = store.load_run(run_id)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        p = next((x for x in bundle.prompts if x.prompt_id == prompt_id), None)
        if p is None:
            _emit_error(
                StructuredError(error_code="PROMPT_NOT_FOUND", message=f"Prompt '{prompt_id}' not found in '{run_id}'."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        item = _prompt_item_from_result(
            p,
            tag_override=tag,
            extra_checks=_build_check_from_shorthand(check),
        )
        dest = pin_prompt_to_suite(suite, item)
        if json_output:
            _emit_json({"pinned": True, "run_id": run_id, "prompt_id": prompt_id, "suite_path": str(dest)})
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
        try:
            bundle = store.load_run(run_id)
        except FileNotFoundError:
            _emit_error(
                StructuredError(error_code="RUN_NOT_FOUND", message=f"Run '{run_id}' not found."),
                json_output=json_output,
            )
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if html is None and bundle_out is None:
            html = Path(f"{run_id}.html")

        result: dict[str, Any] = {"run_id": run_id}
        if html is not None:
            export_run_html(bundle, output_path=html)
            resolved = str(html.expanduser().resolve())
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


@skill_app.command("show")
def cmd_skill_show() -> None:
    """Print the bundled DiffLens agent SKILL.md."""
    sys.stdout.write(read_skill_text())
    sys.stdout.flush()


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
