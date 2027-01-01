"""`weights`: Tier-0 zero-GPU streaming safetensors & LoRA QR-SVD weight diff."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.table import Table

from difflens.cli.errors import load_run_or_fail, reported_errors
from difflens.cli.output import console, emit_json
from difflens.storage import get_store


def cmd_weights(
    ckpt_a: str = typer.Argument(..., help="Baseline checkpoint directory, LoRA directory, or cached HF Hub ID A."),
    ckpt_b: str = typer.Argument(..., help="Candidate checkpoint directory, LoRA directory, or cached HF Hub ID B."),
    more: list[str] | None = typer.Option(
        None, "--next", help="Additional checkpoint(s) for multi-checkpoint trajectory angular velocity analysis."
    ),
    top_k: int = typer.Option(20, "--top", min=1, max=200, help="Number of top shifted modules to display."),
    attach_run: str | None = typer.Option(None, "--attach-run", help="Attach weight diff sidecar to an existing run ID."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Zero-GPU streaming safetensors & exact LoRA QR-SVD weight diff (works up to 671B+ FP8)."""
    with reported_errors(json_output=json_output):
        from difflens.weights import diff_checkpoint_trajectory, diff_weights

        if more:
            result = diff_checkpoint_trajectory([ckpt_a, ckpt_b, *more])
        else:
            result = diff_weights(ckpt_a, ckpt_b, top_k_modules=top_k)
            if attach_run is not None:
                store = get_store()
                load_run_or_fail(store, attach_run, json_output=json_output)
                store.save_weights_diff(attach_run, result)

        if json_output:
            emit_json({"ok": True, **result})
            return

        if more:
            table = Table(title="Checkpoint Weight Trajectory")
            table.add_column("Step", justify="right")
            table.add_column("From -> To")
            table.add_column("Total Frob", justify="right")
            table.add_column("Mean Angular Vel (deg)", justify="right")
            for st in result["steps"]:
                table.add_row(
                    str(st["step_index"]),
                    f"{Path(st['from']).name} -> {Path(st['to']).name}",
                    f"{st['total_frob']:.4f}",
                    "-" if st["mean_angular_velocity_deg"] is None else f"{st['mean_angular_velocity_deg']:.2f}",
                )
            console.print(table)
            return

        console.print(
            f"[bold]Tier-0 Weight Diff[/bold] ({result['mode']}) | "
            f"tensors={result['tensors_compared']} | params={result['params_scanned']:,}"
        )
        if result["group_frob_totals"]:
            grp_str = ", ".join(f"{k}={v:.4f}" for k, v in result["group_frob_totals"].items())
            console.print(f"  Groups (Frob): {grp_str}", markup=False)
        for flag in result["flags"]:
            console.print(f"  [yellow][{flag['code']}][/yellow] {flag['message']}", markup=False)

        table = Table(title=f"Top {min(top_k, len(result['top_modules']))} Shifted Modules")
        table.add_column("Module", style="cyan")
        table.add_column("Group")
        table.add_column("Frob Delta", justify="right")
        table.add_column("Rel / EffRank", justify="right")
        for row in result["top_modules"][:15]:
            extra = (
                f"r_eff={row['effective_rank']:.2f} (top1={row['top1_energy_share']:.0%})"
                if row.get("effective_rank") is not None
                else (f"{row['rel_delta']:.4f}" if row.get("rel_delta") is not None else "-")
            )
            table.add_row(str(row["name"]), str(row["group"]), f"{row['frob_delta']:.5f}", extra)
        console.print(table)
