"""`difflens` with no command, `serve`, and `open`."""

from __future__ import annotations

import os
import sys
import threading
import webbrowser

import typer
from rich.markup import escape as rich_escape

from difflens import (
    __version__,
)
from difflens.cli.errors import (
    fail,
    is_typed,
    load_run_or_fail,
    reported_errors,
)
from difflens.cli.output import (
    console,
    err_console,
)
from difflens.errors import classify_exception
from difflens.storage import get_store


def start_server(host: str, port: int, *, no_browser: bool = False, initial_hash: str = "") -> None:
    import uvicorn

    from difflens.api import create_app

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
                clean = desktop.run_desktop(run_id, port=port if is_typed(ctx, "port") else 0)
            except desktop.DesktopUnavailableError as exc:
                reason = str(exc)
            except Exception as exc:
                fail(*classify_exception(exc), json_output=False)
            else:
                desktop.finish_process(clean=clean)
                return
        err_console.print(f"[yellow]No desktop window: {rich_escape(reason)}. Using the browser instead.[/yellow]")

    start_server(host, port, no_browser=no_open, initial_hash=f"#run/{run_id}" if run_id else "")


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


def default_entry(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the web UI. Other hosts than loopback use the browser."),
    port: int = typer.Option(7842, "--port", help="Port for the web UI. The desktop window uses any free port by default."),
    browser: bool = typer.Option(False, "--browser", help="Open in the default web browser instead of a desktop window."),
    no_open: bool = typer.Option(
        False, "--no-open", "--no-browser", help="Only start the server. Open no window and no browser."
    ),
) -> None:
    """Open the DiffLens desktop app when invoked with no subcommand."""
    if ctx.invoked_subcommand is None:
        if not browser and not no_open and _stdout_is_piped():
            sys.stdout.write(_NO_TERMINAL_HINT)
            return
        _launch_ui(ctx, host, port, browser=browser, no_open=no_open)


def cmd_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(7842, "--port", help="Bind port."),
    no_open: bool = typer.Option(False, "--no-open", "--no-browser", help="Do not open browser automatically."),
) -> None:
    """Start the DiffLens REST/SSE server and web UI."""
    start_server(host, port, no_browser=no_open)


def cmd_open(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="Run ID to open in the DiffLens UI."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the web UI. Other hosts than loopback use the browser."),
    port: int = typer.Option(7842, "--port", help="Port for the web UI. The desktop window uses any free port by default."),
    browser: bool = typer.Option(False, "--browser", help="Open in the default web browser instead of a desktop window."),
    no_open: bool = typer.Option(
        False, "--no-open", "--no-browser", help="Only start the server. Open no window and no browser."
    ),
) -> None:
    """Open a cached run directly in the DiffLens desktop app."""
    with reported_errors(json_output=False):
        load_run_or_fail(get_store(), run_id, json_output=False)
    _launch_ui(ctx, host, port, browser=browser, no_open=no_open, run_id=run_id)
