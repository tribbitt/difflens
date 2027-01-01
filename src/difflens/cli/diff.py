"""`check` and `diff`."""

from __future__ import annotations

import os
import shlex
import urllib.parse
from pathlib import Path
from typing import Any

import typer
from rich.markup import escape as rich_escape

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_REGRESSION_BREACH,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
)
from difflens.cli.errors import (
    emit_error,
    error_payload,
    fail,
    is_regression_breach,
    is_typed,
    load_run_or_fail,
    remedy_command,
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
)
from difflens.errors import classify_exception
from difflens.measures import apply_measures_to_bundle, measure_to_spec_dict, resolve_run_measures
from difflens.prompts import (
    load_suite_checked,
    prompt_item_from_result,
)
from difflens.schemas import (
    DiffLensConfig,
    ModelRef,
    PreflightReport,
    PromptItem,
    RemedyOption,
    RunBundle,
    SamplingConfig,
    StructuredError,
    ThresholdConfig,
)
from difflens.specs import parse_model_ref, validate_same_host
from difflens.storage import RunStore, get_store


def _resolve_endpoint_api_key(ref: ModelRef, *, side_env_var: str) -> str | None:
    """Resolve endpoint Bearer token safely: send `OPENAI_API_KEY` ONLY to `https://api.openai.com`."""
    explicit = os.environ.get(side_env_var) or os.environ.get("DIFFLENS_API_KEY")
    if explicit:
        return explicit
    parsed = urllib.parse.urlsplit(ref.endpoint_url or ref.path)
    if parsed.scheme.lower() == "https" and (parsed.hostname or "").lower() == "api.openai.com":
        return os.environ.get("OPENAI_API_KEY")
    return None


def _normalize_dtype(value: str) -> str:
    """Accept the common spellings of a dtype, and refuse one that the engine cannot load."""
    key = value.strip().lower().removeprefix("torch.")
    dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(key, key)
    if dtype not in {"auto", "bf16", "fp16", "fp32"}:
        raise typer.BadParameter(f"'{value}' is not supported. Use bf16, fp16, fp32, or auto.")
    return dtype


_UNVERIFIED_CODES = {"HF_HUB_UNVERIFIED_OFFLINE", "AMBIGUOUS_LOCAL_PATH_AS_HUB", "VRAM_ESTIMATE_UNKNOWN"}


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
    envelope = error_payload(
        problem,
        suggested_command=lookups[0] if lookups else remedy_command(ctx, problem),
        next_actions=[*lookups, replay_command(ctx, "--json")],
    )
    if base.get("execution_plan"):
        base["execution_plan"]["safe"] = False
    return {**envelope, **{key: value for key, value in base.items() if key not in envelope}}


def cmd_check(
    ctx: typer.Context,
    model_a: str = typer.Argument(..., help="Model A path, HF Hub ID, or host:path."),
    model_b: str = typer.Argument(..., help="Model B path, HF Hub ID, or host:path."),
    base: str | None = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    dtype: str = typer.Option("bf16", "--dtype", callback=_normalize_dtype, help="Target dtype (bf16, fp16, fp32, auto)."),
    gpu: int | None = typer.Option(None, "--gpu", help="Preferred GPU index."),
    sequential: bool = typer.Option(False, "--sequential", help="Plan sequential loading to save VRAM."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Run static preflight checks on two checkpoints before loading weights."""
    from difflens.preflight import run_preflight

    with reported_errors(json_output=json_output):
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
                payload = {**payload, "next_actions": [replay_command(ctx, "--async", "--json", command="diff")]}
            emit_json(payload)
        else:
            status_str = "[bold green]OK[/bold green]" if problem is None else "[bold red]FAILED[/bold red]"
            console.print(f"Preflight: {status_str} ({report.elapsed_sec:.2f}s)")
            for f in report.findings:
                color = {"fatal": "red", "warning": "yellow", "info": "cyan"}.get(f.severity, "white")
                console.print(
                    f"  [{color}][{rich_escape(f.severity.upper())}][/{color}] {rich_escape(f.code)}: {rich_escape(f.message)}"
                )
                if f.fix_hint:
                    console.print(f"    [dim]Fix: {rich_escape(f.fix_hint)}[/dim]")
            if report.execution_plan:
                ep = report.execution_plan
                console.print(
                    f"  Plan: strategy={rich_escape(ep.strategy)}, device={rich_escape(ep.device)}, dtype={rich_escape(ep.dtype)}, "
                    f"est_peak={ep.estimated_peak_vram_gb:.1f}GB, safe={problem is None}"
                )
            if report.vram_error:
                emit_error(report.vram_error, json_output=False, suggested_command=remedy_command(ctx, report.vram_error))

        if problem is not None:
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)


def _resolve_sampling_with_cfg(
    ctx: typer.Context,
    cfg: Any | None,
    *,
    k: int,
    temp: float,
    top_k: int | None,
    min_p: float | None,
    seed: int,
    max_tokens: int,
) -> SamplingConfig:
    """Apply YAML cfg.sampling defaults, honoring any CLI flags explicitly set by the user.

    Explicitly typing `--temp > 0` enables sampled decoding even when `k == 1`.
    """
    temp_typed = is_typed(ctx, "temp")
    top_k_typed = is_typed(ctx, "top_k") and top_k is not None and top_k > 0
    min_p_typed = is_typed(ctx, "min_p") and min_p is not None
    want_sampled = (k > 1) or (temp_typed and float(temp) > 0.0) or top_k_typed or min_p_typed
    if cfg is None:
        return SamplingConfig(
            mode="sampled" if want_sampled else "greedy",
            k=k,
            temperature=temp,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            max_new_tokens=max_tokens,
        )

    sampling = cfg.sampling.model_copy(deep=True)
    if is_typed(ctx, "k"):
        sampling.k = k
        if k > 1:
            sampling.mode = "sampled"
        elif not ((temp_typed and float(temp) > 0.0) or top_k_typed or min_p_typed):
            sampling.mode = "greedy"
    if temp_typed:
        sampling.temperature = temp
        if float(temp) > 0.0:
            sampling.mode = "sampled"
        elif sampling.k <= 1 and not (top_k_typed or min_p_typed):
            sampling.mode = "greedy"
    if is_typed(ctx, "top_k"):
        sampling.top_k = top_k
        if top_k is not None and top_k > 0 and sampling.temperature > 0.0:
            sampling.mode = "sampled"
    if is_typed(ctx, "min_p"):
        sampling.min_p = min_p
        if min_p is not None and sampling.temperature > 0.0:
            sampling.mode = "sampled"
    if is_typed(ctx, "seed"):
        sampling.seed = seed
    if is_typed(ctx, "max_tokens"):
        sampling.max_new_tokens = max_tokens
    return sampling


def _diff_saved_outputs(
    paths: tuple[Path, Path],
    suite: Path | None,
    *,
    score_better: str = "higher",
    json_output: bool,
) -> RunBundle:
    from difflens.results_diff import run_results_diff

    thresholds = ThresholdConfig()
    if suite is not None:
        _, cfg, _ = load_suite_checked(suite)
        if cfg is not None:
            thresholds = cfg.thresholds
    try:
        return run_results_diff(*paths, suite_path=suite, thresholds=thresholds, score_better=score_better)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        error_code, message = "RESULTS_FILE_NOT_FOUND", str(exc)
    except Exception as exc:
        error_code, message = "RESULTS_DIFF_ERROR", str(exc)
    fail(StructuredError(error_code=error_code, message=message), EXIT_RUNTIME_ERROR, json_output=json_output)


def _prompts_of_run(
    prev: RunBundle, suite: Path | None, *, only_regressions: bool
) -> tuple[list[PromptItem], DiffLensConfig | None, ThresholdConfig]:
    """Return the prompts of an earlier run with its settings. A suite replaces the settings, and the prompts that it also has."""
    suite_map: dict[str, PromptItem] = {}
    thresholds = prev.thresholds
    if suite is not None:
        items, cfg, _ = load_suite_checked(suite)
        suite_map = {item.id: item for item in items}
        if cfg is not None:
            thresholds = cfg.thresholds
    else:
        cfg = DiffLensConfig(sampling=prev.sampling.model_copy(deep=True), thresholds=prev.thresholds.model_copy(deep=True))
    selected = [p for p in prev.prompts if not only_regressions or p.check_delta == "pass->fail"]
    prompts = [suite_map[p.prompt_id] if p.prompt_id in suite_map else prompt_item_from_result(p) for p in selected]
    return prompts, cfg, thresholds.model_copy(deep=True)


def _show_plan(
    ctx: typer.Context,
    report: PreflightReport,
    problem: StructuredError | None,
    cached_run: RunBundle | None,
    *,
    models: tuple[str, str],
    prompt_count: int,
    suite_source: str,
    json_output: bool,
) -> None:
    if not json_output:
        console.print(f"Plan for {prompt_count} prompt(s) from {rich_escape(suite_source)}:")
        if report.execution_plan:
            console.print(report.execution_plan.model_dump())
        for f in report.findings:
            console.print(f"  {rich_escape(f'[{f.severity}]')} {rich_escape(f.code)}: {rich_escape(f.message)}")
        if cached_run is not None:
            console.print(f"  A finished run has the same inputs: {cached_run.run_id}", markup=False)
        return

    payload: dict[str, Any] = {
        "ok": problem is None,
        "model_a": models[0],
        "model_b": models[1],
        "prompt_count": prompt_count,
        "suite_source": suite_source,
        "execution_plan": report.execution_plan.model_dump() if report.execution_plan else None,
        "findings": [f.model_dump() for f in report.findings],
        "vram_error": report.vram_error.model_dump() if report.vram_error else None,
        "cached_run_id": cached_run.run_id if cached_run else None,
    }
    if problem is not None:
        payload = _preflight_error_payload(ctx, report, problem, payload)
    elif cached_run is not None:
        payload["next_actions"] = [command_line("show", cached_run.run_id, "--json")]
    else:
        payload["next_actions"] = [replay_command(ctx, "--async", "--json", drop=("plan",))]
    emit_json(payload)


def _kept_measures(names: list[str]) -> dict[str, list[str]]:
    """Name the measures that a reused run has with other settings. The run keeps its own, because they can have scores."""
    return {"measures_kept_from_reused_run": names} if names else {}


def _print_kept_measures(run_id: str, names: list[str]) -> None:
    for name in names:
        console.print(
            f"Run {run_id} already has a measure '{name}' with other settings, and keeps it. "
            "To change it, use `difflens measure add` with --replace.",
            markup=False,
            soft_wrap=True,
        )


def _start_in_background(store: RunStore, params: dict[str, Any], problem: StructuredError | None, *, json_output: bool) -> None:
    from difflens.jobs import start_async_diff_job

    bundle = start_async_diff_job(params, store=store)
    conflicts = bundle.metadata.get("measure_conflicts") or []
    if json_output:
        emit_json(
            {
                "ok": True,
                "run_id": bundle.run_id,
                "status": bundle.status,
                "eta_sec": bundle.progress.eta_sec,
                "reused_cache": bundle.status == "completed",
                "warnings": [problem.message] if problem is not None else [],
                **_kept_measures(conflicts),
                "next_actions": run_next_actions(bundle.run_id, bundle.status),
            }
        )
        return
    _print_kept_measures(bundle.run_id, conflicts)
    run_id = rich_escape(bundle.run_id)
    console.print(f"Started async run [cyan]{run_id}[/cyan] (status={rich_escape(bundle.status)})")
    console.print(f"  Check: difflens status {run_id} | Wait: difflens wait {run_id}")


_REMOTE_PARAMS = (
    "prompts",
    "suite_source",
    "sampling",
    "thresholds",
    "dtype",
    "gpu_index",
    "sequential",
    "top_n_internals",
    "trust_remote_code",
    "bidirectional",
    "parity_mode",
)


def _run_on_host(ctx: typer.Context, host: str, run_id: str, params: dict[str, Any], *, json_output: bool) -> RunBundle:
    from difflens.remote.ssh import run_remote_diff_job

    ref_a, ref_b = params["model_a"], params["model_b"]
    payload = {"run_id": run_id, "model_a": ref_a.model_dump(), "model_b": ref_b.model_dump()}
    payload |= {key: params[key] for key in _REMOTE_PARAMS}
    try:
        bundle = run_remote_diff_job(host, payload)
    except Exception as exc:
        remote_err = getattr(exc, "structured", None)  # for example OUT_OF_MEMORY with its remedies
        if not isinstance(remote_err, StructuredError):
            remote_err = StructuredError(
                error_code="REMOTE_SSH_FAILED",
                message=str(exc),
                remedies=[
                    RemedyOption(
                        flag=f"difflens doctor {host}",
                        preserves_measurement=True,
                        note="Verify SSH connectivity, Python environment, and GPU availability.",
                    )
                ],
            )
        fail(
            remote_err,
            EXIT_INFRA_OR_PREFLIGHT,
            json_output=json_output,
            suggested_command=remedy_command(ctx, remote_err) or command_line("doctor", host, "--json"),
        )
    bundle.run_id, bundle.model_a, bundle.model_b = run_id, ref_a, ref_b
    return bundle


def _run_here(
    store: RunStore,
    run_id: str,
    params: dict[str, Any],
    prompts: list[PromptItem],
    sampling: SamplingConfig,
    thresholds: ThresholdConfig,
    report: PreflightReport,
) -> RunBundle:
    from difflens.engine.diff_engine import DiffEngine
    from difflens.remote.leases import acquire_lease, release_lease, resolve_gpu_lease_key

    lease = acquire_lease(
        gpu_key=resolve_gpu_lease_key(params["gpu_index"]),
        run_id=run_id,
        owner="cli",
        lease_dir=store.home / "leases",
    )
    engine: DiffEngine | None = None
    try:
        engine = DiffEngine(
            params["model_a"],
            params["model_b"],
            dtype=params["dtype"],
            gpu_index=params["gpu_index"],
            sequential=params["sequential"],
            trust_remote_code=params["trust_remote_code"],
        )
        return engine.run_diff(
            prompts,
            sampling=sampling,
            thresholds=thresholds,
            preflight=report,
            suite_source=params["suite_source"],
            top_n_internals=params["top_n_internals"],
            run_id=run_id,
            bidirectional=bool(params.get("bidirectional", True)),
            parity_mode=bool(params.get("parity_mode", False)),
        )
    finally:
        try:
            if engine is not None:
                engine.unload()
        except Exception:
            pass
        release_lease(lease)


def cmd_diff(
    ctx: typer.Context,
    model_a: str | None = typer.Argument(None, help="Model A path, HF Hub ID, or host:path."),
    model_b: str | None = typer.Argument(None, help="Model B path, HF Hub ID, or host:path."),
    base: str | None = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    tokenizer: str | None = typer.Option(
        None, "--tokenizer", help="Tokenizer path or HF Hub ID for endpoint diffs (falls back to --base)."
    ),
    suite: Path | None = typer.Option(None, "--suite", help="Path to difflens.yaml, .jsonl, or .json suite."),
    results: tuple[Path, Path] | None = typer.Option(
        None,
        "--results",
        metavar="A.jsonl B.jsonl",
        help="Zero-GPU diff of two eval JSONL files. Separate the two paths with a space.",
    ),
    score_better: str = typer.Option(
        "higher",
        "--score-better",
        help="With --results, direction for auto-imported continuous score columns: higher, lower, or none.",
    ),
    from_run: str | None = typer.Option(None, "--from-run", help="Drill down on prompts from an earlier run ID."),
    only_regressions: bool = typer.Option(
        False, "--only-regressions", help="With --from-run, run only regressed (pass->fail) prompts."
    ),
    gpu: int | None = typer.Option(None, "--gpu", help="Preferred GPU index."),
    sequential: bool = typer.Option(False, "--sequential", help="Load models sequentially to fit lower VRAM."),
    plan: bool = typer.Option(False, "--plan", help="Run preflight and print execution plan without running inference."),
    run_async: bool = typer.Option(False, "--async", help="Start diff job in background and return run_id immediately."),
    force: bool = typer.Option(False, "--force", help="Ignore cached runs with the same fingerprint and re-run."),
    k: int = typer.Option(1, "--k", min=1, help="Number of samples per prompt."),
    temp: float = typer.Option(
        0.6, "--temp", help="Sampling temperature (explicitly passing --temp > 0 enables sampling even at k=1)."
    ),
    top_k: int | None = typer.Option(None, "--top-k", min=0, help="Top-k sampling filter (0 disables)."),
    min_p: float | None = typer.Option(None, "--min-p", min=0.0, max=1.0, help="Min-p sampling filter."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    max_tokens: int = typer.Option(256, "--max-tokens", min=1, help="Max new tokens per prompt."),
    dtype: str = typer.Option("bf16", "--dtype", callback=_normalize_dtype, help="Weight precision (bf16, fp16, fp32, auto)."),
    top_n_internals: int = typer.Option(5, "--top-n-internals", min=0, help="Precompute internals for top-N diverged tokens."),
    unidirectional: bool = typer.Option(
        False, "--unidirectional", help="Score only Model B's completion (skip reverse lockstep_a pass)."
    ),
    parity: bool = typer.Option(False, "--parity", help="Enable train-vs-inference / precision parity telemetry summary."),
    with_weights: bool = typer.Option(
        False, "--weights", help="Also run Tier-0 zero-GPU streaming weight diff and attach weights.json."
    ),
    from_corpus: Path | None = typer.Option(
        None,
        "--from-corpus",
        help="Zero-decode prefill-only lockstep diff on an imported eval/rollout/gold corpus file.",
    ),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow custom HuggingFace modeling code."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 10 if regressions breach threshold."),
    json_output: bool = typer.Option(False, "--json", help="Emit bounded agent-friendly JSON output."),
) -> None:
    """Compare two LLM checkpoints or two eval results JSONL files."""
    if results is not None and any(str(path).startswith("-") for path in results):
        raise typer.BadParameter("--results needs two paths separated by a space: --results a.jsonl b.jsonl")
    try:
        store = get_store()

        if results is not None:
            sb_norm = score_better.strip().lower()
            if sb_norm not in {"higher", "lower", "none"}:
                fail(
                    StructuredError(error_code="USAGE_ERROR", message="--score-better must be 'higher', 'lower', or 'none'."),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            bundle = _diff_saved_outputs(results, suite, score_better=sb_norm, json_output=json_output)
            # The same two files give the same run ID, and that run can have measures already.
            wanted = bundle.measures
            store.save_run(bundle)
            bundle, conflicts = store.attach_measures_on_reuse(bundle.run_id, wanted)
            if json_output:
                emit_json({"ok": True, **format_run_summary_json(bundle, store), **_kept_measures(conflicts)})
            else:
                _print_kept_measures(bundle.run_id, conflicts)
                print_run_summary(bundle, store)
            if fail_on_regression and is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        prev_bundle: RunBundle | None = None
        kept: dict[str, ModelRef] = {}
        if from_run is not None:
            from difflens.jobs import apply_from_run_settings

            prev_bundle = load_run_or_fail(store, from_run, json_output=json_output)
            dtype_explicit = is_typed(ctx, "dtype")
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
                kept = {side: ref for side in ("model_a", "model_b") if isinstance(ref := inherited[side], ModelRef)}
                model_a = kept["model_a"].raw if "model_a" in kept else model_a
                model_b = kept["model_b"].raw if "model_b" in kept else model_b
                if not dtype_explicit and inherited.get("dtype"):
                    dtype = str(inherited["dtype"])

        if not model_a or not model_b:
            fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message="Provide <model_a> and <model_b>, or use --results <a.jsonl> <b.jsonl>.",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command="difflens diff --help",
            )

        ref_a = kept["model_a"] if "model_a" in kept else parse_model_ref(model_a, base_model=base)
        ref_b = kept["model_b"] if "model_b" in kept else parse_model_ref(model_b, base_model=base)
        same_host_ok, exec_host, host_err = validate_same_host(ref_a, ref_b)
        if not same_host_ok:
            fail(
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
                EXIT_INFRA_OR_PREFLIGHT,
                json_output=json_output,
            )

        if prev_bundle is not None:
            prompts, cfg, thresholds = _prompts_of_run(prev_bundle, suite, only_regressions=only_regressions)
            suite_source = f"from_run:{from_run}{':regressions' if only_regressions else ''}"
        else:
            prompts, cfg, suite_source = load_suite_checked(suite)
            thresholds = cfg.thresholds.model_copy(deep=True) if cfg is not None else ThresholdConfig()
        measures = resolve_run_measures(suite_cfg=cfg, prev_bundle=prev_bundle)
        sampling = _resolve_sampling_with_cfg(
            ctx, cfg, k=k, temp=temp, top_k=top_k, min_p=min_p, seed=seed, max_tokens=max_tokens
        )

        # Direct dispatch for remote endpoint (SGLang/vLLM/OpenAI) or Apple Silicon MLX backends
        if ref_a.kind == "endpoint" or ref_b.kind == "endpoint":
            if from_corpus is not None:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="`--from-corpus` cannot be combined with remote endpoint URLs.",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            if plan or run_async:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="`--plan` and `--async` are not supported for remote endpoint diffs.",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            tok_source = tokenizer or base
            if not tok_source:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message=(
                            "Endpoint diffs require `--tokenizer <hf_id_or_path>` (or `--base`) so prompts can be "
                            "formatted and token IDs scored for lockstep divergence."
                        ),
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            from difflens.engine.endpoint_backend import EndpointDiffEngine
            from difflens.engine.loader import load_tokenizer

            ep_tokenizer = load_tokenizer(parse_model_ref(tok_source), trust_remote_code=trust_remote_code)
            api_key_a = _resolve_endpoint_api_key(ref_a, side_env_var="DIFFLENS_API_KEY_A")
            api_key_b = _resolve_endpoint_api_key(ref_b, side_env_var="DIFFLENS_API_KEY_B")

            ep_engine = EndpointDiffEngine(
                ref_a,
                ref_b,
                tokenizer=ep_tokenizer,
                api_key_a=api_key_a,
                api_key_b=api_key_b,
            )
            bundle = ep_engine.run_diff(
                prompts,
                sampling=sampling,
                thresholds=thresholds,
                suite_source=suite_source,
                bidirectional=not unidirectional,
                parity_mode=parity,
            )
            apply_measures_to_bundle(bundle, measures)
            store.save_run(bundle)
            if json_output:
                emit_json({"ok": True, **format_run_summary_json(bundle, store)})
            else:
                print_run_summary(bundle, store)
            if fail_on_regression and is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        if ref_a.kind == "mlx" or ref_b.kind == "mlx":
            if from_corpus is not None or plan or run_async:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="`--from-corpus`, `--plan`, and `--async` are not supported for MLX backend diffs.",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            from difflens.engine.mlx_backend import MlxDiffEngine

            mlx_engine = MlxDiffEngine(ref_a, ref_b)
            try:
                bundle = mlx_engine.run_diff(
                    prompts,
                    sampling=sampling,
                    thresholds=thresholds,
                    suite_source=suite_source,
                    bidirectional=not unidirectional,
                    parity_mode=parity,
                )
            finally:
                mlx_engine.unload()
            apply_measures_to_bundle(bundle, measures)
            store.save_run(bundle)
            if json_output:
                emit_json({"ok": True, **format_run_summary_json(bundle, store)})
            else:
                print_run_summary(bundle, store)
            if fail_on_regression and is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        # Zero-decode prefill-only mode on imported corpus / human gold JSONL
        if from_corpus is not None:
            if run_async:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="`--async` is not supported with `--from-corpus`.",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            from difflens.importers import import_eval_artifact
            from difflens.preflight import run_preflight

            _, recs = import_eval_artifact(from_corpus)
            report = run_preflight(ref_a, ref_b, base_model=base, dtype=dtype, gpu_index=gpu, sequential=sequential)
            problem = _preflight_problem(report)
            if plan:
                _show_plan(
                    ctx,
                    report,
                    problem,
                    None,
                    models=(model_a, model_b),
                    prompt_count=len(recs),
                    suite_source=str(from_corpus),
                    json_output=json_output,
                )
                if problem is not None:
                    raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
                return
            if problem is not None and problem.error_code != "PREFLIGHT_UNVERIFIED":
                if json_output:
                    emit_json(_preflight_error_payload(ctx, report, problem, {}))
                else:
                    emit_error(problem, json_output=False, suggested_command=remedy_command(ctx, problem))
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)

            from difflens.engine.diff_engine import DiffEngine
            from difflens.remote.leases import acquire_lease, release_lease, resolve_gpu_lease_key

            ep = report.execution_plan
            eff_gpu = gpu if gpu is not None or ep is None else ep.gpu_index
            eff_seq = sequential or (ep is not None and ep.strategy == "sequential")
            run_id = store.generate_run_id()
            lease = acquire_lease(
                gpu_key=resolve_gpu_lease_key(eff_gpu),
                run_id=run_id,
                owner="cli_corpus",
                lease_dir=store.home / "leases",
            )
            corpus = [(r.to_prompt_item(), r.output, None) for r in recs]
            eng: DiffEngine | None = None
            try:
                eng = DiffEngine(
                    ref_a,
                    ref_b,
                    dtype=dtype,
                    gpu_index=eff_gpu,
                    sequential=eff_seq,
                    trust_remote_code=trust_remote_code,
                )
                bundle = eng.run_prefill_diff(
                    corpus,
                    thresholds=thresholds,
                    preflight=report,
                    suite_source=str(from_corpus),
                    run_id=run_id,
                    parity_mode=parity,
                )
            finally:
                try:
                    if eng is not None:
                        eng.unload()
                except Exception:
                    pass
                release_lease(lease)
            apply_measures_to_bundle(bundle, measures)
            if with_weights and ref_a.kind in {"local", "hf_hub"} and ref_b.kind in {"local", "hf_hub"}:
                from difflens.weights import diff_weights

                bundle.weights_diff = diff_weights(ref_a.path, ref_b.path)
                bundle.has_weights_diff = True
            store.save_run(bundle)
            if json_output:
                emit_json({"ok": True, **format_run_summary_json(bundle, store)})
            else:
                print_run_summary(bundle, store)
            if fail_on_regression and is_regression_breach(bundle):
                raise typer.Exit(EXIT_REGRESSION_BREACH)
            return

        from difflens.preflight import run_preflight

        report = run_preflight(ref_a, ref_b, base_model=base, dtype=dtype, gpu_index=gpu, sequential=sequential)
        problem = _preflight_problem(report)
        # Only a plan must be proven safe. A diff can download a Hub model that is not in the cache yet.
        if problem is not None and not plan and problem.error_code != "PREFLIGHT_UNVERIFIED":
            if json_output:
                emit_json(_preflight_error_payload(ctx, report, problem, {}))
            else:
                emit_error(problem, json_output=False, suggested_command=remedy_command(ctx, problem))
            raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)

        execution_plan = report.execution_plan
        params: dict[str, Any] = {
            "model_a": ref_a,
            "model_b": ref_b,
            "base_model": base,
            "suite": str(suite) if suite else None,
            "from_run": from_run,
            "only_regressions": only_regressions,
            "prompts": [p.model_dump() for p in prompts],
            "suite_source": suite_source,
            "dtype": dtype,
            "gpu_index": gpu if gpu is not None or execution_plan is None else execution_plan.gpu_index,
            "sequential": sequential or (execution_plan is not None and execution_plan.strategy == "sequential"),
            "force": force,
            "top_n_internals": top_n_internals,
            "trust_remote_code": trust_remote_code,
            "sampling": sampling.model_dump(),
            "thresholds": thresholds.model_dump(),
            "measures": [measure_to_spec_dict(m) for m in measures],
            "bidirectional": not unidirectional,
            "parity_mode": parity,
            "with_weights": with_weights,
        }
        if report.model_a.fingerprint:
            params["fp_a"] = report.model_a.fingerprint
        if report.model_b.fingerprint:
            params["fp_b"] = report.model_b.fingerprint

        cached_run: RunBundle | None = None
        fingerprint = ""
        if problem is None or not plan:
            from difflens.jobs import _compute_job_fingerprint

            # The same fingerprint as a background job, so both kinds of run can reuse each other.
            fingerprint = _compute_job_fingerprint(params, ref_a, ref_b, prompts, sampling, thresholds=thresholds)
            if not force:
                cached_run = store.find_by_fingerprint(fingerprint)
                if cached_run is not None and cached_run.status != "completed":
                    cached_run = None

        if plan:
            _show_plan(
                ctx,
                report,
                problem,
                cached_run,
                models=(model_a, model_b),
                prompt_count=len(prompts),
                suite_source=suite_source,
                json_output=json_output,
            )
            if problem is not None:
                raise typer.Exit(EXIT_INFRA_OR_PREFLIGHT)
            return

        if run_async:
            _start_in_background(store, params, problem, json_output=json_output)
            return

        conflicts: list[str] = []
        if cached_run is not None:
            bundle, conflicts = store.attach_measures_on_reuse(cached_run.run_id, measures)
            if (
                with_weights
                and not bundle.has_weights_diff
                and ref_a.kind in {"local", "hf_hub"}
                and ref_b.kind in {"local", "hf_hub"}
            ):
                from difflens.weights import diff_weights

                wdiff = diff_weights(ref_a.path, ref_b.path)
                store.save_weights_diff(bundle.run_id, wdiff)
                bundle.weights_diff = wdiff
                bundle.has_weights_diff = True
        else:
            run_id = store.generate_run_id()
            if exec_host is not None:
                bundle = _run_on_host(ctx, exec_host, run_id, params, json_output=json_output)
                bundle.preflight = report
            else:
                bundle = _run_here(store, run_id, params, prompts, sampling, thresholds, report)
            bundle.fingerprint = fingerprint
            apply_measures_to_bundle(bundle, measures)
            if with_weights and ref_a.kind in {"local", "hf_hub"} and ref_b.kind in {"local", "hf_hub"}:
                from difflens.weights import diff_weights

                bundle.weights_diff = diff_weights(ref_a.path, ref_b.path)
                bundle.has_weights_diff = True
            store.save_run(bundle)

        if json_output:
            emit_json(
                {
                    "ok": True,
                    "reused_cache": cached_run is not None,
                    **format_run_summary_json(bundle, store),
                    **_kept_measures(conflicts),
                }
            )
        else:
            if cached_run is not None:
                console.print(f"Reused run {bundle.run_id}: same models and settings. Use --force to run again.", markup=False)
                _print_kept_measures(bundle.run_id, conflicts)
            print_run_summary(bundle, store)

        if fail_on_regression and is_regression_breach(bundle):
            raise typer.Exit(EXIT_REGRESSION_BREACH)
    except typer.Exit:
        raise
    except Exception as exc:
        err, code = classify_exception(exc)
        fail(err, code, json_output=json_output, suggested_command=remedy_command(ctx, err))
