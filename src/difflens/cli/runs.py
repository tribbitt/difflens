"""Commands for saved runs: `list`, `status`, `wait`, `annotate`, `pin`, and `export`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import typer
from rich.markup import escape as rich_escape

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_REGRESSION_BREACH,
    EXIT_RUNTIME_ERROR,
)
from difflens.cli.errors import (
    emit_error,
    error_payload,
    fail,
    fail_run_not_found,
    find_prompt_or_fail,
    is_regression_breach,
    load_run_or_fail,
    replay_command,
    reported_errors,
)
from difflens.cli.output import (
    command_line,
    console,
    emit_json,
    format_run_summary_json,
    print_run_summary,
    run_next_actions,
    truncate_words,
)
from difflens.errors import is_infra_error_code
from difflens.export_html import export_run_html
from difflens.prompts import (
    check_from_shorthand,
    pin_to_suite_file,
    prompt_item_from_result,
)
from difflens.schemas import (
    Annotation,
    StructuredError,
)
from difflens.storage import get_store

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
    with reported_errors(json_output=json_output):
        store = get_store()
        summaries = store.list_run_summaries(limit=limit + 1)
        has_more = len(summaries) > limit
        rows = [{key: row.get(key) for key in _LIST_FIELDS} for row in summaries[:limit]]
        for row in rows:
            if row["status"] in {"queued", "running"}:
                # The index keeps the last saved status, also when the worker died. This checks the worker.
                from difflens.jobs import get_job_status

                row["status"] = get_job_status(str(row["run_id"]), store=store)["status"]
            row["verdict"] = truncate_words(str(row["verdict"] or ""))

        if rows:
            next_actions = run_next_actions(str(rows[0]["run_id"]), str(rows[0]["status"]))
            regressed = next((r for r in rows if r["regressions_total"]), None)
            if regressed is not None and regressed is not rows[0]:
                next_actions.append(command_line("show", regressed["run_id"], "--json"))
        else:
            next_actions = ["difflens check <model_a> <model_b> --json", "difflens diff <model_a> <model_b> --async --json"]

        if json_output:
            emit_json({"ok": True, "runs": rows, "has_more": has_more, "next_actions": next_actions})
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


def cmd_list(
    limit: int = typer.Option(20, "--limit", min=1, help="Maximum number of runs, newest first."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List recent runs with their run IDs, models, and verdicts."""
    _show_run_list(limit, json_output=json_output)


def cmd_status(
    run_id: str | None = typer.Argument(None, help="Run ID to query. Without it, list recent runs."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check progress/status of a diff job, or list recent runs when no run ID is given."""
    if run_id is None:
        _show_run_list(20, json_output=json_output)
        return

    from difflens.jobs import get_job_status

    with reported_errors(json_output=json_output):
        store = get_store()
        try:
            st = get_job_status(run_id, store=store)
        except FileNotFoundError:
            fail_run_not_found(store, run_id, json_output=json_output)

        if json_output:
            emit_json({**st, "next_actions": run_next_actions(run_id, str(st.get("status")))})
        else:
            prog = st.get("progress") or {}
            console.print(
                f"Run [cyan]{rich_escape(run_id)}[/cyan]: status=[bold]{rich_escape(str(st.get('status')))}[/bold] "
                f"stage={rich_escape(str(prog.get('stage')))} ({prog.get('completed_prompts', 0)}/{prog.get('total_prompts', 0)}) "
                f"{rich_escape(str(prog.get('message', '')))}"
            )


def cmd_wait(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="Run ID to wait for."),
    timeout: float = typer.Option(300.0, "--timeout", help="Maximum seconds to wait."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 10 if regressions breach threshold."),
    json_output: bool = typer.Option(False, "--json", help="Emit bounded JSON summary on completion."),
) -> None:
    """Wait for an asynchronous diff job to finish."""
    from difflens.jobs import wait_for_job

    with reported_errors(json_output=json_output):
        store = get_store()
        try:
            bundle = wait_for_job(run_id, timeout_sec=timeout, store=store)
        except TimeoutError as exc:
            fail(
                StructuredError(error_code="WAIT_TIMEOUT", message=f"{exc} The job still runs. Wait again."),
                EXIT_RUNTIME_ERROR,
                json_output=json_output,
                suggested_command=replay_command(ctx),
                next_actions=[command_line("status", run_id, "--json")],
                run_id=run_id,
            )
        except FileNotFoundError:
            fail_run_not_found(store, run_id, json_output=json_output)

        job_error = bundle.error
        if job_error is None and bundle.status in {"failed", "cancelled"}:
            job_error = StructuredError(error_code=f"RUN_{bundle.status.upper()}", message=f"Run '{run_id}' {bundle.status}.")
        if json_output:
            summary = format_run_summary_json(bundle, store)
            emit_json({"ok": True, **summary} if job_error is None else {**summary, **error_payload(job_error)})
        else:
            print_run_summary(bundle, store)
            if job_error is not None:
                emit_error(job_error, json_output=False)

        if bundle.status == "failed":
            if bundle.error is not None and is_infra_error_code(bundle.error.error_code):
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            raise typer.Exit(EXIT_RUNTIME_ERROR)
        if bundle.status == "cancelled":
            raise typer.Exit(EXIT_RUNTIME_ERROR)

        if fail_on_regression and is_regression_breach(bundle):
            raise typer.Exit(EXIT_REGRESSION_BREACH)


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
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        find_prompt_or_fail(bundle, prompt_id, json_output=json_output)

        ann = Annotation(prompt_id=prompt_id, label=label, note=note, author=author)
        store.add_annotation(run_id, ann)
        if json_output:
            emit_json({"ok": True, "run_id": run_id, "annotation": ann.model_dump()})
        else:
            console.print(
                f"Annotated [cyan]{rich_escape(run_id)}/{rich_escape(prompt_id)}[/cyan] as [bold]{rich_escape(label)}[/bold]."
            )


def cmd_pin(
    run_id: str = typer.Argument(..., help="Run ID containing the prompt."),
    prompt_id: str = typer.Argument(..., help="Prompt ID to pin into a regression suite."),
    suite: Path = typer.Option(Path("difflens.yaml"), "--suite", help="Target difflens.yaml or .jsonl suite."),
    tag: Literal["target", "guard", "neutral"] | None = typer.Option(None, "--tag", help="Override prompt tag."),
    check: str | None = typer.Option(None, "--check", help="Optional check shorthand (json, no_loop, contains:..., regex:...)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Pin a prompt from a run into a suite file (difflens.yaml or JSONL)."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        p = find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
        item = prompt_item_from_result(
            p,
            tag_override=tag,
            extra_checks=check_from_shorthand(check),
        )
        dest = pin_to_suite_file(suite, item)
        if json_output:
            emit_json({"ok": True, "pinned": True, "run_id": run_id, "prompt_id": prompt_id, "suite_path": str(dest)})
        else:
            console.print(f"Pinned [cyan]{rich_escape(prompt_id)}[/cyan] to [green]{rich_escape(str(dest))}[/green].")


def cmd_export(
    run_id: str = typer.Argument(..., help="Run ID to export."),
    html: Path | None = typer.Option(None, "--html", help="Output path for self-contained offline HTML report."),
    bundle_out: Path | None = typer.Option(None, "--bundle", help="Output path for portable .difflens JSON bundle."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Export a cached run as an offline HTML report and/or portable .difflens bundle."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        if html is None and bundle_out is None:
            html = Path(f"{run_id}.html")

        result: dict[str, Any] = {"ok": True, "run_id": run_id}
        if html is not None:
            html = html.expanduser()
            export_run_html(bundle, output_path=html)
            result["html_path"] = str(html.resolve())

        if bundle_out is not None:
            exported = store.export_bundle(run_id, bundle_out)
            result["bundle_path"] = str(exported.expanduser().resolve())

        if json_output:
            emit_json(result)
        else:
            if "html_path" in result:
                console.print(f"Exported offline HTML report -> [green]{rich_escape(result['html_path'])}[/green]")
            if "bundle_path" in result:
                console.print(f"Exported portable bundle -> [green]{rich_escape(result['bundle_path'])}[/green]")


def cmd_cancel(
    run_id: str = typer.Argument(..., help="Run ID to cancel."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Cancel an active asynchronous diff job."""
    from difflens.jobs import cancel_job

    with reported_errors(json_output=json_output):
        store = get_store()
        try:
            ok = cancel_job(run_id, store=store)
        except FileNotFoundError:
            fail_run_not_found(store, run_id, json_output=json_output)
        if json_output:
            emit_json({"ok": True, "run_id": run_id, "cancelled": ok})
        else:
            console.print(f"Cancel requested for [cyan]{rich_escape(run_id)}[/cyan] (cancelled={ok}).")


def cmd_rm(
    run_id: str = typer.Argument(..., help="Run ID to delete."),
    force: bool = typer.Option(False, "--force", "-f", help="Cancel if running before deleting."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Delete a saved run from the local store."""
    from difflens.jobs import cancel_job, get_job_status

    with reported_errors(json_output=json_output):
        store = get_store()
        try:
            st = get_job_status(run_id, store=store)
        except FileNotFoundError:
            fail_run_not_found(store, run_id, json_output=json_output)
        if st.get("status") in {"queued", "running"}:
            if not force:
                fail(
                    StructuredError(
                        error_code="RUN_ACTIVE",
                        message=f"Run '{run_id}' is still running. Cancel it first or pass --force.",
                    ),
                    EXIT_RUNTIME_ERROR,
                    json_output=json_output,
                    suggested_command=command_line("cancel", run_id),
                )
            cancel_job(run_id, store=store)
            # Wait briefly for the cancelled worker to terminate so it cannot recreate run files.
            import time

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    cur = get_job_status(run_id, store=store)
                    if cur.get("status") not in {"queued", "running"}:
                        break
                except FileNotFoundError:
                    break
                time.sleep(0.1)
        deleted = store.delete_run(run_id)
        if json_output:
            emit_json({"ok": True, "run_id": run_id, "deleted": deleted})
        else:
            console.print(f"Deleted run [cyan]{rich_escape(run_id)}[/cyan] (deleted={deleted}).")
