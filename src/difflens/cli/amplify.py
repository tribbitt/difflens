"""`amplify`: Model Diff Amplification (LDA) & Logit Path Extrapolation."""

from __future__ import annotations

import re
from typing import Any, Literal

import typer

from difflens import EXIT_USAGE_ERROR
from difflens.cli.errors import fail, reported_errors
from difflens.cli.output import console, emit_json
from difflens.schemas import PromptItem, StructuredError, wrap_untrusted
from difflens.specs import parse_model_ref


def _parse_alphas(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Provide at least one float value for --alpha (e.g. '1.0' or '-0.5,0,0.5,1.0,1.5').")
    return [float(p) for p in parts]


def cmd_amplify(
    model_a: str = typer.Argument(..., help="Baseline Model A path or HF Hub ID."),
    model_b: str = typer.Argument(..., help="Candidate Model B path or HF Hub ID."),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt text to amplify."),
    alpha: str = typer.Option("1.0", "--alpha", help="Amplification factor(s), comma-separated (e.g. '1.0' or '0,0.5,1.0,1.5')."),
    guardrail: Literal["discovery", "coherent", "none"] = typer.Option(
        "discovery",
        "--guardrail",
        help="Guardrail profile: discovery (default), coherent, or none (required for --estimate-rate).",
    ),
    base: str | None = typer.Option(None, "--base", help="Base model for LoRA adapters."),
    dtype: str = typer.Option("bf16", "--dtype", help="Weight precision (bf16, fp16, fp32, auto)."),
    gpu: int | None = typer.Option(None, "--gpu", help="Preferred GPU index."),
    sequential: bool = typer.Option(False, "--sequential", help="Load models sequentially."),
    max_tokens: int = typer.Option(128, "--max-tokens", min=1, help="Max new tokens to generate."),
    temp: float | None = typer.Option(
        None,
        "--temp",
        help="Sampling temperature (default: 0 for k=1, 1.0 for k>1 or --estimate-rate).",
    ),
    top_p: float = typer.Option(1.0, "--top-p", help="Nucleus sampling top-p."),
    k: int = typer.Option(1, "--k", min=1, help="Number of samples per alpha level."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    match_entropy: bool = typer.Option(False, "--match-entropy", help="Match amplified entropy to Model B's entropy."),
    protect_eos: bool | None = typer.Option(
        None, "--protect-eos/--no-protect-eos", help="Clamp EOS logit delta to prevent collapse."
    ),
    event_regex: str | None = typer.Option(None, "--event-regex", help="Regex defining a rare event for --estimate-rate."),
    estimate_rate: bool = typer.Option(False, "--estimate-rate", help="Run Logit Path Extrapolation across --alpha levels."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow custom HuggingFace modeling code."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Amplify next-token log-probability differences: log P_B + alpha * (log P_B - log P_A)."""
    with reported_errors(json_output=json_output):
        try:
            alphas = _parse_alphas(alpha)
        except ValueError as exc:
            fail(StructuredError(error_code="USAGE_ERROR", message=str(exc)), EXIT_USAGE_ERROR, json_output=json_output)

        if temp is not None and temp < 0.0:
            fail(
                StructuredError(error_code="USAGE_ERROR", message="--temp must be >= 0.0."),
                EXIT_USAGE_ERROR,
                json_output=json_output,
            )

        eff_temp = (1.0 if (k > 1 or estimate_rate) else 0.0) if temp is None else float(temp)
        eff_protect_eos = bool(protect_eos) if protect_eos is not None else (guardrail != "none")

        pat: re.Pattern[str] | None = None
        if event_regex is not None:
            try:
                pat = re.compile(event_regex, re.IGNORECASE)
            except re.error as exc:
                fail(
                    StructuredError(error_code="USAGE_ERROR", message=f"Invalid --event-regex: {exc}"),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )

        if estimate_rate:
            if event_regex is None:
                fail(
                    StructuredError(error_code="USAGE_ERROR", message="--estimate-rate requires --event-regex <pattern>."),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            if guardrail != "none":
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="--estimate-rate requires --guardrail none (exponential-family path must be unclipped).",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )
            if abs(eff_temp - 1.0) > 1e-9 or abs(top_p - 1.0) > 1e-9 or eff_protect_eos or match_entropy:
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message="--estimate-rate requires exact exponential-family sampling (--temp 1.0, --top-p 1.0, --no-protect-eos, no --match-entropy).",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )

        from difflens.engine.amplify import estimate_rare_event_rate, run_amplified_decode
        from difflens.engine.loader import load_model_pair, render_prompt

        ref_a = parse_model_ref(model_a, base_model=base)
        ref_b = parse_model_ref(model_b, base_model=base)
        handle = load_model_pair(
            ref_a,
            ref_b,
            dtype=dtype,
            gpu_index=gpu,
            sequential=sequential,
            trust_remote_code=trust_remote_code,
            eager=True,
        )
        try:
            item = PromptItem(id="amp", prompt=prompt)
            _, prompt_ids = render_prompt(handle.tokenizer_b, item)
            runs: list[dict[str, Any]] = []
            lpe_obs: list[dict[str, Any]] = []

            for a_val in alphas:
                for sample_i in range(int(k)):
                    res = run_amplified_decode(
                        handle,
                        prompt_ids,
                        alpha=a_val,
                        guardrail=guardrail,
                        max_new_tokens=max_tokens,
                        temperature=eff_temp,
                        top_p=top_p,
                        seed=seed + sample_i,
                        protect_eos=protect_eos,
                        match_entropy=match_entropy,
                        prompt_text=prompt,
                    )
                    row = res.to_dict()
                    row["sample_idx"] = sample_i
                    if pat is not None:
                        ev = bool(pat.search(res.text))
                        row["event_matched"] = ev
                        lpe_obs.append(
                            {
                                "alpha": a_val,
                                "event": ev,
                                "sum_score": res.sum_score,
                                "sum_delta_logp": res.sum_delta_logp,
                                "prompt_id": "amp",
                            }
                        )
                    runs.append(row)

            lpe_report = (
                estimate_rare_event_rate(
                    lpe_obs,
                    guardrail=guardrail,
                    protect_eos=eff_protect_eos,
                    match_entropy=match_entropy,
                    top_p=top_p,
                    temperature=eff_temp,
                    seed=seed,
                )
                if estimate_rate
                else None
            )

            if json_output:
                emit_json(
                    {
                        "ok": True,
                        "model_a": model_a,
                        "model_b": model_b,
                        "guardrail": guardrail,
                        "prompt": wrap_untrusted(prompt),
                        "samples": [
                            {
                                **r,
                                "text": wrap_untrusted(r["text"]),
                                "prompt_text": wrap_untrusted(r.get("prompt_text", "")),
                            }
                            for r in runs
                        ],
                        "rate_estimate": lpe_report,
                    }
                )
                return

            for r in runs:
                flags_str = f" [yellow]flags={r['incoherence_flags']}[/yellow]" if r["incoherence_flags"] else ""
                console.print(
                    f"[bold cyan]alpha={r['alpha']:+g}[/bold cyan] (stop={r['stop_reason']}, "
                    f"mean_dlogp={r['mean_delta_logp']:+.3f}, H={r['mean_entropy_amp']:.2f}){flags_str}"
                )
                console.print(f"  {r['text']}", markup=False, soft_wrap=True)
            if lpe_report is not None:
                console.print(f"\n[bold]Logit Path Extrapolation:[/bold] {lpe_report}", markup=False)
        finally:
            handle.unload()
