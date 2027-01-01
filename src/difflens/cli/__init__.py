"""The `difflens` command, built with Typer and Rich. This file lists the commands in the order of `--help`."""

from __future__ import annotations

import typer

from difflens.cli import amplify, diff, import_cmd, launch, measure, probe, runs, setup, show, weights
from difflens.cli.errors import JsonErrorGroup

app = typer.Typer(
    name="difflens",
    cls=JsonErrorGroup,
    help="DiffLens — logit-space differential forensics & amplification for LLM checkpoints. AI agents: run `difflens skill` first.",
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
app.command("amplify")(amplify.cmd_amplify)
app.command("weights")(weights.cmd_weights)
app.command("import")(import_cmd.cmd_import)
app.command("probe")(probe.cmd_probe)
app.command("status")(runs.cmd_status)
app.command("wait")(runs.cmd_wait)
app.command("cancel")(runs.cmd_cancel)
app.command("rm")(runs.cmd_rm)
app.command("show")(show.cmd_show)
app.command("annotate")(runs.cmd_annotate)
app.command("pin")(runs.cmd_pin)
app.command("export")(runs.cmd_export)
app.command("doctor")(setup.cmd_doctor)

metric_app = typer.Typer(
    help="Define and score rule or blind-rubric evaluation metrics on a run (with paired BCa CIs & BH-FDR verdicts).",
    no_args_is_help=True,
)
metric_app.command("add")(measure.cmd_add)
metric_app.command("next")(measure.cmd_next)
metric_app.command("score")(measure.cmd_score)
metric_app.command("remove")(measure.cmd_remove)
app.add_typer(metric_app, name="metric")
app.add_typer(metric_app, name="measure", hidden=True)

skill_app = typer.Typer(help="Print or install the bundled DiffLens agent SKILL.md.")
skill_app.callback(invoke_without_command=True)(setup.cmd_skill)
skill_app.command("show")(setup.cmd_skill_show)
skill_app.command("install")(setup.cmd_skill_install)
app.add_typer(skill_app, name="skill")


def main() -> None:
    app()
