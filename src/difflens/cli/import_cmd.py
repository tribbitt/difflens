"""`import`: Ingest external eval & rollout artifacts (Inspect AI, lm-eval, Lighteval, verl/TRL, EQ-Bench, Human Gold)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

import typer

from difflens import EXIT_USAGE_ERROR
from difflens.cli.errors import fail, reported_errors
from difflens.cli.output import console, emit_json, format_run_summary_json, print_run_summary
from difflens.importers import import_eval_artifact, write_imported_as_results_jsonl
from difflens.results_diff import run_results_diff
from difflens.schemas import StructuredError
from difflens.storage import get_store


def cmd_import(
    file_a: Path = typer.Argument(
        ..., help="External eval/rollout file A (Inspect .eval, lm-eval JSONL, Lighteval, verl/TRL, EQ-Bench, Gold JSONL)."
    ),
    file_b: Path | None = typer.Argument(None, help="Optional second file B to diff immediately against A."),
    fmt: Literal["inspect_ai", "lm_eval", "lighteval", "grpo_rollout", "eq_bench", "human_gold", "generic_jsonl"]
    | None = typer.Option(None, "--format", help="Override auto-detected input format."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write normalized JSONL for single-file import."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite an existing output file."),
    suite: Path | None = typer.Option(
        None, "--suite", help="Optional suite YAML/JSONL for checks & metrics when diffing A vs B."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Auto-detect and import external eval/rollout logs, optionally running a zero-GPU diff right away."""
    with reported_errors(json_output=json_output):
        if file_b is not None and output is not None:
            fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message="`--output` is only supported for single-file import (omit file_b or omit --output).",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
            )

        fmt_a, recs_a = import_eval_artifact(file_a, fmt=fmt)

        if file_b is None:
            out_path = output or file_a.with_suffix(".difflens.jsonl")
            if out_path.exists() and not overwrite:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message=f"Output file already exists: {out_path}. Pass --overwrite to replace it.",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            dest = write_imported_as_results_jsonl(recs_a, out_path)
            payload = {
                "ok": True,
                "format": fmt_a,
                "records": len(recs_a),
                "output_path": str(dest.resolve()),
            }
            if json_output:
                emit_json(payload)
            else:
                console.print(f"Imported {len(recs_a)} record(s) ({fmt_a}) -> {dest}", markup=False)
            return

        fmt_b, recs_b = import_eval_artifact(file_b, fmt=fmt)
        resolved_a = file_a.expanduser().resolve()
        resolved_b = file_b.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="difflens_import_") as tmpdir:
            ja = write_imported_as_results_jsonl(recs_a, Path(tmpdir) / "a.jsonl")
            jb = write_imported_as_results_jsonl(recs_b, Path(tmpdir) / "b.jsonl")
            bundle = run_results_diff(ja, jb, suite_path=suite)
            bundle.model_a.raw = str(file_a)
            bundle.model_a.path = str(resolved_a)
            bundle.model_b.raw = str(file_b)
            bundle.model_b.path = str(resolved_b)
            bundle.metadata["imported_formats"] = {"a": fmt_a, "b": fmt_b}
            store = get_store()
            store.save_run(bundle)

        if json_output:
            emit_json({"ok": True, "formats": {"a": fmt_a, "b": fmt_b}, **format_run_summary_json(bundle, store)})
        else:
            console.print(f"Imported A ({fmt_a}, {len(recs_a)} rows) vs B ({fmt_b}, {len(recs_b)} rows)")
            print_run_summary(bundle, store)
