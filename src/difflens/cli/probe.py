"""`probe`: On-demand counterfactual probing & Tier-2 white-box causal attribution."""

from __future__ import annotations

from typing import Literal

import typer

from difflens import EXIT_USAGE_ERROR
from difflens.cli.errors import fail, find_prompt_or_fail, load_run_or_fail, reported_errors
from difflens.cli.output import console, emit_json
from difflens.prompts import TOKEN_REF_RE, parse_token_ref
from difflens.schemas import StructuredError
from difflens.storage import get_store


def cmd_probe(
    run_id: str = typer.Argument(..., help="Run ID to probe."),
    target: str = typer.Argument(..., help="Prompt ID (e.g. g1) or token ref (e.g. g1.b.t4)."),
    op: Literal["rebranch", "think-curve", "anchors", "swaps", "causal-lora", "causal-patch", "moe-routing"] = typer.Option(
        "think-curve",
        "--op",
        help="Probing operation: rebranch, think-curve, anchors, swaps, causal-lora, causal-patch, or moe-routing.",
    ),
    phrase: str | None = typer.Option(None, "--phrase", help="For `rebranch`: phrase to force at token position."),
    ban_top1: bool = typer.Option(False, "--ban-top1", help="For `rebranch`: ban each model's top-1 token."),
    swap_fraction: float = typer.Option(0.10, "--swap-fraction", help="For `swaps`: fraction of top-JS positions to swap."),
    top_chunks: int = typer.Option(5, "--top-chunks", min=1, help="For `anchors`: top-M highest-entropy/KL chunks."),
    rollouts: int = typer.Option(8, "--rollouts", min=1, help="For `anchors`: rollouts per pivot chunk."),
    max_tokens: int = typer.Option(64, "--max-tokens", min=1, help="Max new tokens for continuation probes."),
    dtype: str | None = typer.Option(None, "--dtype", help="Override dtype from run metadata."),
    sequential: bool = typer.Option(False, "--sequential", help="Load models sequentially."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Run on-demand counterfactual probing or Tier-2 causal white-box attribution on a saved run."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        side: Literal["a", "b"] = "b"
        pos: int | None = None
        if TOKEN_REF_RE.match(target.strip()) and not any(p.prompt_id == target for p in bundle.prompts):
            prompt_id, side, pos = parse_token_ref(target)
        else:
            prompt_id = target

        pr = find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
        if op in {"rebranch", "causal-lora", "causal-patch"} and pos is None:
            pos = max(pr.lockstep_tokens, key=lambda t: t.kl).pos if pr.lockstep_tokens else 0

        from difflens.engine.counterfactual import (
            forced_think_curve,
            phrase_rebranch,
            sparse_cross_sampling_swaps,
            thought_anchors_lite,
        )
        from difflens.engine.loader import load_model_pair
        from difflens.whitebox import causal_lora_band_ablation, causal_residual_patching, moe_routing_diff

        eff_dtype = dtype or str((bundle.metadata or {}).get("dtype") or "bf16").removeprefix("torch.")
        handle = load_model_pair(
            bundle.model_a,
            bundle.model_b,
            dtype=eff_dtype,
            sequential=sequential,
            trust_remote_code=bool((bundle.metadata or {}).get("trust_remote_code", False)),
            eager=True,
        )
        try:
            if op == "rebranch":
                assert pos is not None
                result = phrase_rebranch(
                    handle,
                    pr,
                    pos,
                    forced_phrase=phrase,
                    ban_top1=ban_top1,
                    side=side,
                    max_new_tokens=max_tokens,
                )
            elif op == "think-curve":
                result = forced_think_curve(handle, pr, max_answer_tokens=max_tokens)
            elif op == "anchors":
                result = thought_anchors_lite(
                    handle, pr, side=side, top_m_chunks=top_chunks, n_rollouts=rollouts, max_new_tokens=max_tokens
                )
            elif op == "swaps":
                result = sparse_cross_sampling_swaps(handle, pr, swap_fraction=swap_fraction, max_new_tokens=max_tokens)
            elif op == "causal-lora":
                if handle.strategy != "lora_hot_swap" or handle._peft_model is None:
                    fail(
                        StructuredError(
                            error_code="USAGE_ERROR",
                            message="causal-lora requires a base-vs-LoRA run loaded in lora_hot_swap mode.",
                        ),
                        EXIT_USAGE_ERROR,
                        json_output=json_output,
                    )
                assert pos is not None
                comp = pr.completion_token_ids_b if side == "b" else pr.completion_token_ids_a
                prefix = list(pr.prompt_token_ids_b or pr.prompt_token_ids) + list(comp[:pos])
                result = causal_lora_band_ablation(handle._peft_model, prefix, tokenizer=handle.tokenizer_b)
            elif op == "causal-patch":
                assert pos is not None
                comp = pr.completion_token_ids_b if side == "b" else pr.completion_token_ids_a
                prefix = list(pr.prompt_token_ids_b or pr.prompt_token_ids) + list(comp[:pos])
                if handle.strategy == "dual" and handle._model_a is not None and handle._model_b is not None:
                    result = causal_residual_patching(
                        handle._model_a, handle._model_b, prefix, tokenizer_a=handle.tokenizer_a, tokenizer_b=handle.tokenizer_b
                    )
                else:
                    fail(
                        StructuredError(
                            error_code="USAGE_ERROR",
                            message="causal-patch requires both Model A and Model B co-resident (dual mode; use causal-lora for LoRA pairs).",
                        ),
                        EXIT_USAGE_ERROR,
                        json_output=json_output,
                    )
            else:  # moe-routing
                comp = pr.completion_token_ids_b or pr.completion_token_ids_a
                full_ids = list(pr.prompt_token_ids_b or pr.prompt_token_ids) + list(comp)
                if handle.strategy == "dual" and handle._model_a is not None and handle._model_b is not None:
                    result = moe_routing_diff(
                        handle._model_a, handle._model_b, full_ids, tokenizer_a=handle.tokenizer_a, tokenizer_b=handle.tokenizer_b
                    )
                else:
                    fail(
                        StructuredError(
                            error_code="USAGE_ERROR",
                            message="moe-routing requires both Model A and Model B loaded in dual mode.",
                        ),
                        EXIT_USAGE_ERROR,
                        json_output=json_output,
                    )
        finally:
            handle.unload()

        if json_output:
            emit_json({"ok": True, "run_id": run_id, **result})
        else:
            console.print(f"[bold]Probe `{op}` on {run_id}/{target}:[/bold]")
            console.print(result, markup=False)
