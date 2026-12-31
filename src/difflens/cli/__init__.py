"""The `difflens` command, built with Typer and Rich. This file lists the commands in the order of `--help`."""

from __future__ import annotations

import typer

from difflens.cli import diff, launch, measure, runs, setup, show
from difflens.cli.errors import JsonErrorGroup

app = typer.Typer(
    name="difflens",
    cls=JsonErrorGroup,
    help="DiffLens — git diff for LLM checkpoints. AI agents: run `difflens skill` first.",
    add_completion=False,
    no_args_is_help=False,
)
app.callback(invoke_without_command=True)(launch.default_entry)
app.command("serve")(launch.cmd_serve)
app.command("open")(launch.cmd_open)
app.command("install-app")(setup.cmd_install_app)
app.command("runs", hidden=True)(runs.cmd_list)
app.command("list")(runs.cmd_list)
app.command("check")(diff.cmd_check)
app.command("diff")(diff.cmd_diff)
app.command("status")(runs.cmd_status)
app.command("wait")(runs.cmd_wait)
app.command("show")(show.cmd_show)
app.command("annotate")(runs.cmd_annotate)
app.command("pin")(runs.cmd_pin)
app.command("export")(runs.cmd_export)
app.command("doctor")(setup.cmd_doctor)

measure_app = typer.Typer(
    help="Measure what matters to you in the answers of a run, by rule or by judgment.", no_args_is_help=True
)
measure_app.command("add")(measure.cmd_add)
measure_app.command("next")(measure.cmd_next)
measure_app.command("score")(measure.cmd_score)
measure_app.command("remove")(measure.cmd_remove)
app.add_typer(measure_app, name="measure")

skill_app = typer.Typer(help="Print or install the bundled DiffLens agent SKILL.md.")
skill_app.callback(invoke_without_command=True)(setup.cmd_skill)
skill_app.command("show")(setup.cmd_skill_show)
skill_app.command("install")(setup.cmd_skill_install)
app.add_typer(skill_app, name="skill")


def main() -> None:
    app()
