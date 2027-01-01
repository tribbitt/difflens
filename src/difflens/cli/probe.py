"""`probe`: On-demand counterfactual probing & Tier-2 white-box causal attribution."""

from __future__ import annotations

from typing import Any, Literal

import typer

from difflens import EXIT_USAGE_ERROR
from difflens.cli.errors import fail, find_prompt_or_fail, load_run_or_fail, reported_errors
from difflens.cli.output import console, emit_json
from difflens.prompts import TOKEN_REF_RE, parse_token_ref
from difflens.schemas import StructuredError, wrap_untrusted
from difflens.storage import get_store

_UNTRUSTED_PROBE_KEYS = frozenset(
    {
        "continuation_a",
        "continuation_b",
        "text",
        "answer",
        "answer_a",
        "answer_b",
        "prompt_text",
        "chunk_text",
        "forced_phrase",
        "sample_text",
        "token_text",
    }
)


def _wrap_probe_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (wrap_untrusted(v) if k in _UNTRUSTED_PROBE_KEYS and isinstance(v, str) else _wrap_probe_payload(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_wrap_probe_payload(v) for v in obj]
    return obj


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
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow custom HuggingFace modeling code."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Run on-demand counterfactual probing or Tier-2 causal white-box attribution on a saved run."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        if bundle.mode == "results_diff":
            fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message=f"Run '{run_id}' is a zero-GPU results_diff without model weights; `difflens probe` requires a local model diff run.",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
            )

        side: Literal["a", "b"] = "b"
        pos: int | None = None
        if TOKEN_REF_RE.match(target.strip()) and not any(p.prompt_id == target for p in bundle.prompts):
            prompt_id, side, pos = parse_token_ref(target)
        else:
            prompt_id = target

        pr = find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
        side_tokens = pr.tokens_for_side(side)
        auto_selected_token = False
        if op in {"rebranch", "causal-lora", "causal-patch"} and pos is None:
            pos = max(side_tokens, key=lambda t: t.kl).pos if side_tokens else 0
            auto_selected_token = True

        if pos is not None:
            comp_ids = pr.completion_token_ids_b if side == "b" else pr.completion_token_ids_a
            max_pos = len(comp_ids) if op == "rebranch" else max(0, len(comp_ids) - 1)
            if pos < 0 or (comp_ids and pos > max_pos):
                fail(
                    StructuredError(
                        error_code="USAGE_ERROR",
                        message=f"Token position t{pos} is out of range for prompt '{prompt_id}' side '{side}' (length {len(comp_ids)}).",
                    ),
                    EXIT_USAGE_ERROR,
                    json_output=json_output,
                )

        resolved_token_ref = f"{prompt_id}.{side}.t{pos}" if pos is not None else None
        resolved_token_text: str | None = None
        if pos is not None:
            matched_td = next((t for t in side_tokens if t.pos == pos), None)
            if matched_td is not None:
                resolved_token_text = matched_td.token_text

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
            trust_remote_code=trust_remote_code,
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
                if handle.strategy != "lora_hot_swap" or handle._lora_mode != "base_vs_lora":
                    fail(
                        StructuredError(
                            error_code="USAGE_ERROR",
                            message=(
                                "causal-lora requires a base-vs-LoRA run (Model A = base, Model B = LoRA adapter). "
                                "For LoRA-vs-LoRA runs, use `--op causal-patch`."
                            ),
                        ),
                        EXIT_USAGE_ERROR,
                        json_output=json_output,
                    )
                assert pos is not None
                comp = pr.completion_token_ids_b if side == "b" else pr.completion_token_ids_a
                prefix = list(pr.prompt_token_ids_b or pr.prompt_token_ids) + list(comp[:pos])
                with handle.use_model("b") as peft_model:
                    result = causal_lora_band_ablation(peft_model, prefix, tokenizer=handle.tokenizer_b)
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
            if pos is not None and resolved_token_text is None:
                comp_ids = pr.completion_token_ids_b if side == "b" else pr.completion_token_ids_a
                tok_obj = handle.tokenizer_b if side == "b" else handle.tokenizer_a
                if tok_obj is not None and 0 <= pos < len(comp_ids):
                    try:
                        resolved_token_text = tok_obj.decode([int(comp_ids[pos])], skip_special_tokens=False)
                    except Exception:
                        pass
            handle.unload()

        if resolved_token_ref is not None:
            result = {
                "token_ref": resolved_token_ref,
                "token_pos": pos,
                "side": side,
                "token_text": resolved_token_text,
                "auto_selected_token": auto_selected_token,
                **result,
            }

        if json_output:
            emit_json({"ok": True, "run_id": run_id, **_wrap_probe_payload(result)})
        else:
            if resolved_token_ref is not None:
                auto_tag = " (auto-selected highest KL)" if auto_selected_token else ""
                tok_part = f" token={resolved_token_text!r}" if resolved_token_text is not None else ""
                console.print(
                    f"Probe `{op}` on {run_id}/{resolved_token_ref}{tok_part}{auto_tag}:",
                    style="bold",
                    markup=False,
                )
            else:
                console.print(f"[bold]Probe `{op}` on {run_id}/{target}:[/bold]")
            console.print(result, markup=False)
