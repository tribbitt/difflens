"""`install-app`, `doctor`, and `skill`."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.markup import escape as rich_escape

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
)
from difflens.cli.errors import (
    emit_error,
    error_payload,
    fail,
    reported_errors,
)
from difflens.cli.output import (
    console,
    emit_json,
)
from difflens.schemas import (
    StructuredError,
)
from difflens.skill import read_skill_text


def cmd_install_app(
    dest: Path | None = typer.Option(
        None, "--dest", help="Folder for the app (default: ~/Applications, or the application menu on Linux)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Make DiffLens an app that you can open without a terminal (macOS and Linux)."""
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        emit_error(
            StructuredError(
                error_code="UNSUPPORTED_PLATFORM",
                message="install-app works on macOS and Linux.",
            ),
            json_output=json_output,
        )
        raise typer.Exit(EXIT_USAGE_ERROR)

    from difflens.app_install import install_app

    try:
        result = install_app(dest)
    except Exception as exc:
        fail(StructuredError(error_code="APP_INSTALL_FAILED", message=str(exc)), EXIT_RUNTIME_ERROR, json_output=json_output)
    if json_output:
        emit_json({"ok": True, **result})
        return
    console.print(f"Installed [green]{rich_escape(result['app_path'])}[/green]")
    where = f"Finder or Spotlight. Log: {result['log_path']}" if sys.platform == "darwin" else "the application menu."
    console.print(f"  Start it from {where}", markup=False)


def cmd_doctor(
    host: str | None = typer.Argument(None, help="Optional SSH host alias (omit for local host)."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check Python, DiffLens, GPU, and SSH readiness on local or remote host."""
    from difflens.remote.ssh import doctor_host

    with reported_errors(json_output=json_output):
        info = doctor_host(host)
        if json_output:
            if info.get("ok") is False:
                host_err = StructuredError(
                    error_code="HOST_NOT_READY",
                    message=str(info.get("error") or "The host is not ready."),
                    details={"missing": info.get("missing") or []},
                )
                info = {**info, **error_payload(host_err)}
            emit_json(info)
        else:
            ok = info.get("ok", True)
            label = rich_escape(host or "local")
            console.print(f"Doctor ({label}): {'[green]OK[/green]' if ok else '[red]ISSUES DETECTED[/red]'}")
            for k, v in info.items():
                console.print(f"  {k}: {v}", markup=False)

        if info.get("ok") is False:
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)


def _print_skill() -> None:
    sys.stdout.write(read_skill_text())
    sys.stdout.flush()


def cmd_skill(ctx: typer.Context) -> None:
    """Print the bundled DiffLens agent SKILL.md, or install it with `install`."""
    if ctx.invoked_subcommand is None:
        _print_skill()


def cmd_skill_show() -> None:
    """Print the bundled DiffLens agent SKILL.md."""
    _print_skill()


def cmd_skill_install(
    target_dir: Path = typer.Option(Path("."), "--dir", help="Directory where SKILL.md should be copied."),
) -> None:
    """Copy the bundled SKILL.md into the target directory."""
    dest_dir = target_dir.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "SKILL.md"
    dest.write_text(read_skill_text(), encoding="utf-8")
    console.print(f"Installed DiffLens SKILL.md -> [green]{dest}[/green]")
