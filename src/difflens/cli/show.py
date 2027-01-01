"""`show`: a run, one prompt, or one token."""

from __future__ import annotations

import re
import sys
from typing import Any, Literal

import typer
from rich.markup import escape as rich_escape

from difflens import (
    EXIT_USAGE_ERROR,
)
from difflens.checks import normalize_token_internals_inflection
from difflens.cli.errors import (
    fail,
    fail_ref_not_found,
    find_prompt_or_fail,
    is_typed,
    load_run_or_fail,
    reported_errors,
)
from difflens.cli.output import (
    command_line,
    console,
    emit_json,
    format_run_summary_json,
    print_run_summary,
    prompt_measures,
    top_token_ref,
    truncate_words,
    wrap_bundle,
    wrap_internals,
    wrap_nmf_factors,
    wrap_shift_ledger,
)
from difflens.prompts import (
    TOKEN_REF_RE,
    parse_token_ref,
)
from difflens.schemas import (
    PromptDiffResult,
    RunBundle,
    SamplingConfig,
    StructuredError,
    TokenDiff,
    TokenInternals,
    wrap_untrusted,
)
from difflens.storage import get_store


def _describe_dla(cached: TokenInternals) -> str:
    """Return the DLA summary with the sign of its peak, because the share of the shift hides the direction."""
    totals = {pt.layer: pt.total_delta_logit or 0.0 for pt in cached.block_dla}
    band = [layer for layer in cached.peak_layer_band if layer in totals]
    if not cached.dla_available or not band or re.search(r"toward|against", cached.dla_summary):
        return cached.dla_summary
    net = sum(totals[layer] for layer in band)
    direction = "toward token_b" if net > 0 else "toward token_a, against token_b"
    band_label = f"L{band[0]}" if len(band) == 1 else f"L{band[0]}-L{band[-1]}"
    return f"{cached.dla_summary.rstrip('.')}. {band_label} block total {net:+.2f} logit: pushes model B {direction}"


def _pushing_layers(cached: TokenInternals, *, sign: int) -> list[dict[str, Any]]:
    """Return the three layers that push model B most toward token_b (`sign=1`) or token_a (`sign=-1`)."""
    ranked = sorted(cached.block_dla, key=lambda pt: -sign * (pt.total_delta_logit or 0.0))
    return [
        {"layer": pt.layer, "total": pt.total_delta_logit, "attn": pt.attn_delta_logit, "mlp": pt.mlp_delta_logit}
        for pt in ranked[:3]
        if sign * (pt.total_delta_logit or 0.0) > 0
    ]


def _layer_checkpoints(cached: TokenInternals, split: int | None) -> list[dict[str, Any]]:
    """Return the few layers that show how the gap grows from the first layer to the last."""
    gaps = {pt.layer: pt.delta_logit_diff for pt in cached.delta_logit_lens}
    if not gaps:
        return []
    shift = {pt.layer: pt for pt in cached.residual_shift}
    roles: dict[int, list[str]] = {}
    for role, layer in (
        ("first", min(gaps)),
        ("before_split", None if split is None else split - 1),
        ("split", split),
        ("peak", max(gaps, key=lambda x: abs(gaps[x]))),
        ("last", max(gaps)),
    ):
        if layer is not None and layer in gaps:
            roles.setdefault(layer, []).append(role)
    return [
        {
            "layer": layer,
            "at": roles[layer],
            "delta_logit": round(gaps[layer], 2),
            "residual_l2": round(shift[layer].l2_delta, 2) if layer in shift else None,
        }
        for layer in sorted(roles)
    ]


def _top_candidates(tok: TokenDiff | None, cached: TokenInternals | None, side: Literal["a", "b"]) -> list[dict[str, Any]]:
    if tok is not None:
        found = [(c.token_text, c.prob) for c in (tok.top_k_a if side == "a" else tok.top_k_b)]
    else:
        items = cached.top_k_delta if cached is not None else []
        found = [(i.token_text, i.prob_a if side == "a" else i.prob_b) for i in items]
    found.sort(key=lambda pair: -pair[1])
    return [{**wrap_untrusted(text), "prob": round(prob, 4)} for text, prob in found[:5]]


def _internals_rerun_command(bundle: RunBundle) -> str | None:
    """Return a command that repeats this run and saves internals for more tokens."""
    if bundle.mode != "gpu_diff":
        return None
    words: list[object] = ["diff"]
    words += [ref.path if ref.kind == "local" else ref.raw for ref in (bundle.model_a, bundle.model_b)]
    base = next((ref.base_model for ref in (bundle.model_b, bundle.model_a) if ref.is_lora and ref.base_model), None)
    if base:
        words += ["--base", base]
    if bundle.preflight is not None and bundle.preflight.execution_plan is not None:
        words += ["--dtype", bundle.preflight.execution_plan.dtype]
    default = SamplingConfig()
    for flag, field in (("--k", "k"), ("--temp", "temperature"), ("--seed", "seed"), ("--max-tokens", "max_new_tokens")):
        if getattr(bundle.sampling, field) != getattr(default, field):
            words += [flag, getattr(bundle.sampling, field)]
    return command_line(*words, "--from-run", bundle.run_id, "--top-n-internals", 20, "--async", "--json")


def _token_payload(
    bundle: RunBundle,
    p: PromptDiffResult,
    token_ref: str,
    side: Literal["a", "b"],
    pos: int,
    tok: TokenDiff | None,
    cached: TokenInternals | None,
    *,
    lens: bool,
    full: bool,
) -> dict[str, Any]:
    """Build the JSON for one token: a bounded summary, and the complete arrays only with `full`."""
    payload: dict[str, Any] = {
        "ok": True,
        "run_id": bundle.run_id,
        "token_ref": token_ref,
        "prompt_id": p.prompt_id,
        "side": side,
        "token_pos": pos,
        "evidence_type": "observational",
        "internals_cached": cached is not None,
    }
    if cached is not None:
        token_a, token_b = (cached.token_a_id, cached.token_a_text), (cached.token_b_id, cached.token_b_text)
    elif tok is not None:
        token_a, token_b = (tok.top1_id_a, tok.top1_text_a), (tok.top1_id_b, tok.top1_text_b)
    else:
        raise ValueError(f"Token '{token_ref}' has no data in run '{bundle.run_id}'.")
    payload["token_a"] = {"token_id": token_a[0], **wrap_untrusted(token_a[1])}
    payload["token_b"] = {"token_id": token_b[0], **wrap_untrusted(token_b[1])}
    payload["top_k_a"] = _top_candidates(tok, cached, "a")
    payload["top_k_b"] = _top_candidates(tok, cached, "b")
    payload["kl"] = round(tok.kl, 5) if tok is not None else None
    if tok is not None and (full or not lens):
        payload["token_diff"] = {
            "token_id": tok.token_id,
            "token_text": wrap_untrusted(tok.token_text),
            "kl": round(tok.kl, 5),
            "js": round(tok.js, 5),
            "prob_a": round(tok.prob_a, 5),
            "prob_b": round(tok.prob_b, 5),
            "top1_a": wrap_untrusted(tok.top1_text_a),
            "top1_prob_a": round(tok.top1_prob_a, 5),
            "top1_b": wrap_untrusted(tok.top1_text_b),
            "top1_prob_b": round(tok.top1_prob_b, 5),
            "is_confident_flip": tok.is_confident_flip,
            "is_rank1_flip": tok.is_rank1_flip,
        }

    show_cmd = ("show", bundle.run_id, token_ref)
    if cached is None:
        rerun = _internals_rerun_command(bundle)
        other = top_token_ref(p) if p.internals else None
        if token_ref in p.internals_errors:
            payload["internals_error"] = p.internals_errors[token_ref]
        payload["note"] = "This run has no layer data for this token." + (
            " The `difflens diff` command in next_actions computes it for the 20 most different tokens." if rerun else ""
        )
        payload["next_actions"] = [
            *([command_line("show", bundle.run_id, other, "--lens", "--json")] if other else []),
            *([rerun] if rerun else []),
        ]
        return payload

    split, largest_step, inflection_summary = normalize_token_internals_inflection(cached)
    payload["token_a_text"] = wrap_untrusted(cached.token_a_text)
    payload["token_b_text"] = wrap_untrusted(cached.token_b_text)
    payload["lens_available"] = cached.lens_available
    if not cached.lens_available:
        payload["lens_unavailable_reason"] = cached.lens_unavailable_reason
    if cached.layer_count_mismatch:
        payload["num_layers"] = {"a": cached.num_layers_a, "b": cached.num_layers_b}
    if cached.oov_input_tokens_a or cached.oov_input_tokens_b:
        payload["replaced_input_tokens"] = {"a": cached.oov_input_tokens_a, "b": cached.oov_input_tokens_b}
    payload["inflection_layer"] = split
    payload["largest_step_layer"] = largest_step
    payload["inflection_summary"] = inflection_summary
    payload["dla_available"] = cached.dla_available
    if not cached.dla_available:
        payload["dla_unavailable_reason"] = cached.dla_unavailable_reason
    payload["dla_summary"] = _describe_dla(cached)
    if lens:
        payload["layer_checkpoints"] = _layer_checkpoints(cached, split)
        payload["layers_toward_token_b"] = _pushing_layers(cached, sign=1)
        payload["layers_toward_token_a"] = _pushing_layers(cached, sign=-1)
    if full:
        arrays = wrap_internals(cached.model_dump())
        for key in ("top_k_delta", "delta_logit_lens", "residual_shift", "block_dla"):
            payload[key] = arrays[key]
        for key in ("peak_layer_band", "dla_residual_rel_error", "lens_last_layer_error"):
            payload[key] = arrays[key]

    payload["next_actions"] = [
        *([command_line(*show_cmd, "--lens", "--json")] if not lens and not full else []),
        *([command_line(*show_cmd, "--lens", "--full", "--json")] if lens and not full else []),
        command_line(*show_cmd, "--snippet"),
    ]
    return payload


def _check_token_ref(
    bundle: RunBundle,
    p: PromptDiffResult,
    token_ref: str,
    side: Literal["a", "b"],
    pos: int,
    *,
    flags: list[str],
    json_output: bool,
) -> None:
    """Stop with NOT_FOUND unless the run has data for this token."""
    side_tokens = p.tokens_for_side(side)
    has_scores = any(t.pos == pos for t in side_tokens)
    if has_scores or any(v.side == side and v.token_pos == pos for v in p.internals.values()):
        return
    completion = p.completion_token_ids_a if side == "a" else p.completion_token_ids_b
    if "--snippet" in flags and pos < len(completion):
        return  # a snippet needs only the token IDs

    other_side: Literal["a", "b"] = "b" if side == "a" else "a"
    other_tokens = p.tokens_for_side(other_side)
    top_ref = top_token_ref(p)
    if not side_tokens and not other_tokens and not p.internals:
        message = f"Run '{bundle.run_id}' has no token scores for prompt '{p.prompt_id}'."
        if bundle.mode == "results_diff":
            message += " It compares saved text only. A GPU diff gives token scores."
    elif not side_tokens and other_tokens:
        message = f"Side '{side}' of prompt '{p.prompt_id}' has no token scores in this run. They exist for side '{other_side}'."
        if any(t.pos == pos for t in other_tokens):
            top_ref = f"{p.prompt_id}.{other_side}.t{pos}"
    else:
        last = max((t.pos for t in side_tokens), default=0)
        message = f"Token '{token_ref}' is not in run '{bundle.run_id}'. Valid positions are t0 to t{last}."
    fail_ref_not_found(
        bundle,
        token_ref,
        message,
        json_output=json_output,
        prompt=p,
        suggested_command=command_line("show", bundle.run_id, top_ref or p.prompt_id, *(flags if top_ref else ["--json"])),
    )


def cmd_show(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="Run ID to inspect. `difflens list` shows the run IDs."),
    token_ref: str | None = typer.Argument(None, help="Optional prompt ID (e.g. g1) or token ref (e.g. g1.b.t4)."),
    lens: bool = typer.Option(False, "--lens", help="Add a summary of the layers for a token ref. With --full, add every layer."),
    annotations: bool = typer.Option(False, "--annotations", help="Include human annotations."),
    snippet: bool = typer.Option(False, "--snippet", help="Output minimal Python repro snippet for a token ref."),
    ledger: bool = typer.Option(
        False, "--ledger", help="Show Corpus Shift Ledger (promoted/suppressed tokens, n-grams, and NMF factors)."
    ),
    weights_view: bool = typer.Option(False, "--weights", help="Show attached Tier-0 weight diff summary."),
    status_filter: Literal["all", "broke", "fixed", "both_failed", "changed", "same", "unreliable"] = typer.Option(
        "all", "--filter", help="Filter prompts by status."
    ),
    limit: int = typer.Option(10, "--limit", min=1, max=500, help="Number of prompts to show in run summary."),
    offset: int = typer.Option(0, "--offset", min=0, help="Prompt offset for pagination."),
    full: bool = typer.Option(False, "--full", help="Include full untruncated output. For a whole run this can pass 700 KB."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Inspect a cached run, a specific prompt, or a single diverged token."""
    with reported_errors(json_output=json_output):
        store = get_store()
        bundle = load_run_or_fail(store, run_id, json_output=json_output)

        # A token ref always has the form `<prompt_id>.<a|b>.t<pos>`, but a prompt ID can look the same.
        is_token_ref = (
            token_ref is not None
            and TOKEN_REF_RE.match(token_ref.strip()) is not None
            and not any(p.prompt_id == token_ref for p in bundle.prompts)
        )
        flags = [f for f, on in (("--lens", lens), ("--snippet", snippet), ("--full", full), ("--json", json_output)) if on]
        if (lens or snippet) and not is_token_ref:
            if token_ref is None:
                candidates = sorted(bundle.prompts, key=lambda p: p.triage_score, reverse=True)
            else:
                candidates = [find_prompt_or_fail(bundle, token_ref, json_output=json_output)]
            best = next((p for p in candidates if p.internals), None) or next(iter(candidates), None)
            best_ref = top_token_ref(best) if best is not None else None
            fail(
                StructuredError(
                    error_code="USAGE_ERROR",
                    message="--lens and --snippet need a token ref: difflens show <run_id> <prompt_id>.<a|b>.t<pos>",
                ),
                EXIT_USAGE_ERROR,
                json_output=json_output,
                suggested_command=command_line("show", run_id, *([best_ref, *flags] if best_ref else ["--json"])),
            )

        # Case 1: Run-level view
        if token_ref is None:
            if weights_view:
                wdata = store.load_weights_diff(run_id) or bundle.weights_diff
                if wdata is None:
                    fail(
                        StructuredError(error_code="NOT_FOUND", message=f"Run '{run_id}' has no attached Tier-0 weight diff."),
                        EXIT_USAGE_ERROR,
                        json_output=json_output,
                    )
                if json_output:
                    emit_json({"ok": True, "run_id": run_id, "weights": wdata})
                else:
                    console.print(f"[bold]Tier-0 Weight Diff for {rich_escape(run_id)}[/bold]: mode={wdata.get('mode')}")
                    console.print(wdata.get("group_frob_totals"), markup=False)
                return

            if ledger:
                sl = bundle.summary.shift_ledger if bundle.summary else None
                nmf = bundle.summary.nmf_factors if bundle.summary else []
                payload_l = {
                    "ok": True,
                    "run_id": run_id,
                    "shift_ledger": wrap_shift_ledger(sl.model_dump()) if sl else None,
                    "nmf_factors": wrap_nmf_factors([f.model_dump() for f in nmf]),
                }
                if json_output:
                    emit_json(payload_l)
                else:
                    if sl is None:
                        console.print("No shift ledger computed for this run.")
                    else:
                        console.print("[bold]Promoted Tokens:[/bold]")
                        if not sl.promoted_tokens:
                            console.print(f"  (none cleared FDR q < {sl.evidence_threshold:g})", markup=False)
                        for e in sl.promoted_tokens[:10]:
                            q_str = f"  q={e.q_value:.4g}" if e.q_value is not None else ""
                            console.print(
                                f"  +{e.token_text!r}  EB_dlogp={e.eb_delta_logp:+.3f}  t={e.evidence_score:+.2f}{q_str}  prompts={e.n_prompts}",
                                markup=False,
                            )
                        console.print("[bold]Suppressed Tokens:[/bold]")
                        if not sl.suppressed_tokens:
                            console.print(f"  (none cleared FDR q < {sl.evidence_threshold:g})", markup=False)
                        for e in sl.suppressed_tokens[:10]:
                            q_str = f"  q={e.q_value:.4g}" if e.q_value is not None else ""
                            console.print(
                                f"  -{e.token_text!r}  EB_dlogp={e.eb_delta_logp:+.3f}  t={e.evidence_score:+.2f}{q_str}  prompts={e.n_prompts}",
                                markup=False,
                            )
                        if nmf:
                            console.print("[bold]Diff Mining NMF Factors:[/bold]")
                            for f in nmf:
                                console.print(
                                    f"  F{f.factor_id} ({f.variance_share:.0%}): {f.label} -> {f.top_prompt_ids[:5]}",
                                    markup=False,
                                )
                return

            if full:
                if json_output:
                    emit_json(wrap_bundle(bundle))
                else:
                    print_run_summary(bundle, store)
                return

            if json_output:
                eff_limit = limit if is_typed(ctx, "limit") else 5
                emit_json(
                    {
                        "ok": True,
                        **format_run_summary_json(
                            bundle,
                            store,
                            top_n=eff_limit,
                            offset=offset,
                            status_filter=status_filter,
                            include_annotations=annotations,
                        ),
                    }
                )
            else:
                print_run_summary(bundle, store, limit=limit, offset=offset, status_filter=status_filter)
                if annotations and bundle.annotations:
                    console.print("\n[bold]Annotations:[/bold]")
                    for a in bundle.annotations:
                        console.print(
                            f"  - {rich_escape(f'[{a.prompt_id}]')} ({rich_escape(a.label)}) "
                            f"{rich_escape(a.note)} [dim]by {rich_escape(a.author)}[/dim]"
                        )
            return

        # Case 2: Token-level view (`<prompt_id>.<a|b>.t<pos>`)
        if is_token_ref:
            prompt_id, side, pos = parse_token_ref(token_ref)
            token_ref = f"{prompt_id}.{side}.t{pos}"
            p = find_prompt_or_fail(bundle, prompt_id, json_output=json_output)
            _check_token_ref(bundle, p, token_ref, side, pos, flags=flags, json_output=json_output)

            if snippet:
                from difflens.engine.snippets import generate_repro_snippet  # works without torch

                code = generate_repro_snippet(bundle, p, pos, side=side)
                if json_output:
                    emit_json({"ok": True, "run_id": run_id, "token_ref": token_ref, "snippet": code})
                else:
                    sys.stdout.write(code + ("\n" if not code.endswith("\n") else ""))
                return

            # Use side-specific lockstep scores (supports bidirectional lockstep_a + lockstep_b).
            side_tokens = p.tokens_for_side(side)
            tok = next((t for t in side_tokens if t.pos == pos), None)
            cached = next((v for v in p.internals.values() if v.side == side and v.token_pos == pos), None)
            payload = _token_payload(bundle, p, token_ref, side, pos, tok, cached, lens=lens, full=full)

            if json_output:
                emit_json(payload)
            else:
                console.print(f"[bold]Token {rich_escape(token_ref)}[/bold] [yellow](evidence_type: observational)[/yellow]")
                if tok is not None:
                    console.print(
                        f"  KL={tok.kl:.4f} | A top1={tok.top1_text_a!r} ({tok.top1_prob_a:.3f}) | "
                        f"B top1={tok.top1_text_b!r} ({tok.top1_prob_b:.3f})",
                        markup=False,
                    )
                if cached is not None:
                    console.print(f"  Layers: {payload['inflection_summary']}", markup=False, soft_wrap=True)
                    if payload["dla_summary"]:
                        console.print(f"  DLA: {payload['dla_summary']}", markup=False, soft_wrap=True)
                else:
                    console.print(f"  {payload['note']}", markup=False, soft_wrap=True)
                for action in payload["next_actions"][:1]:
                    console.print(f"  Next: {action}", markup=False, soft_wrap=True)
            return

        # Case 3: Prompt-level view (`<prompt_id>`)
        p = find_prompt_or_fail(bundle, token_ref, json_output=json_output)

        top_ref = top_token_ref(p)
        token_view = [command_line("show", run_id, top_ref, *(["--lens"] if p.internals else []), "--json")] if top_ref else []
        prompt_anns = [a.model_dump() for a in bundle.annotations if a.prompt_id == p.prompt_id]
        prompt_payload: dict[str, Any] = {
            "ok": True,
            "run_id": run_id,
            "prompt_id": p.prompt_id,
            "tag": p.tag,
            "category": p.category,
            "prompt_text": wrap_untrusted(p.prompt_text if full else truncate_words(p.prompt_text, max_words=80, max_chars=480)),
            "error": p.error,
            "check_delta": p.check_delta,
            "passed_a": p.passed_a,
            "passed_b": p.passed_b,
            "checks_a": [c.model_dump() for c in p.checks_a],
            "checks_b": [c.model_dump() for c in p.checks_b],
            "measures": prompt_measures(bundle, p.prompt_id),
            "stop_reason_a": p.stop_reason_a,
            "stop_reason_b": p.stop_reason_b,
            "confident_flips": p.confident_flips,
            "rank1_flips": p.rank1_flips,
            "mean_kl": round(p.mean_kl, 4),
            "max_kl": round(p.max_kl, 4),
            "top_token_ref": top_ref,
            "cached_internals_refs": list(p.internals.keys()),
            "next_actions": [*token_view, command_line("show", run_id, "--json")],
            "output_a": wrap_untrusted(p.text_a if full else truncate_words(p.text_a, max_words=80, max_chars=480)),
            "output_b": wrap_untrusted(p.text_b if full else truncate_words(p.text_b, max_words=80, max_chars=480)),
        }
        if full:
            prompt_payload["text_a"] = wrap_untrusted(p.text_a)
            prompt_payload["text_b"] = wrap_untrusted(p.text_b)
            prompt_payload["segments_a"] = [{**seg.model_dump(), "text": wrap_untrusted(seg.text)} for seg in p.segments_a]
            prompt_payload["segments_b"] = [{**seg.model_dump(), "text": wrap_untrusted(seg.text)} for seg in p.segments_b]
        if annotations or prompt_anns:
            prompt_payload["annotations"] = prompt_anns

        if json_output:
            emit_json(prompt_payload)
        else:
            console.print(
                f"[bold]Prompt {rich_escape(p.prompt_id)}[/bold] ({rich_escape(p.tag)}) | check_delta={rich_escape(p.check_delta)}"
            )
            for name, v in prompt_measures(bundle, p.prompt_id).items():
                console.print(f"  {name}: A {v['a']}, B {v['b']} ({v['change'] or 'not compared'})", markup=False, soft_wrap=True)
            text_a_disp = p.text_a if full else p.text_a[:200]
            text_b_disp = p.text_b if full else p.text_b[:200]
            console.print(f"  Model A ({p.stop_reason_a}): {text_a_disp}", markup=False)
            console.print(f"  Model B ({p.stop_reason_b}): {text_b_disp}", markup=False)
