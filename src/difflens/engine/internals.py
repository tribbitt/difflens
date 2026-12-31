"""Layer-by-layer logit lens, residual shift, and direct logit attribution assembly."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from difflens.checks import INFLECTION_RULE_VERSION, summarize_inflection
from difflens.engine.generation import _decode_single_token
from difflens.engine.hooks import (
    ModelAccessor,
    PositionTrace,
    capture_position_trace,
    project_linear_delta_to_vocab,
    project_linear_deltas_for_tokens,
    project_to_vocab,
)
from difflens.schemas import (
    LayerDLAPoint,
    LayerLensPoint,
    LayerResidualPoint,
    TokenInternals,
    TopKDeltaItem,
)

_DLA_CONSERVATION_MAX_REL_ERR = 0.15


@dataclass
class _SideInternalsData:
    """Compact per-side activation and logit projections for one token position."""

    final_logits: torch.Tensor  # [V] float32 CPU
    layer_residuals: list[torch.Tensor]  # L x [H] float32 CPU
    layer_logits: list[torch.Tensor]  # L x [V] float32 CPU
    attn_dla_logits: list[torch.Tensor | None]  # L x [2] float32 (tok_a, tok_b)
    mlp_dla_logits: list[torch.Tensor | None]  # L x [2] float32 (tok_a, tok_b)
    dla_residual_rel_error: float = 0.0
    lens_available: bool = True
    lens_unavailable_reason: str | None = None
    lens_last_layer_error: float = 0.0
    component_kinds: list[str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.component_kinds is None:
            self.component_kinds = [None] * len(self.layer_residuals)


@dataclass
class _FullVocabSideInternals:
    """One side's trace with full-vocab DLA projections, sliceable once comparison tokens are chosen."""

    final_logits: torch.Tensor
    layer_residuals: list[torch.Tensor]
    layer_logits: list[torch.Tensor]
    attn_dla_full: list[torch.Tensor | None]
    mlp_dla_full: list[torch.Tensor | None]
    dla_residual_rel_error: float
    lens_available: bool
    lens_unavailable_reason: str | None
    lens_last_layer_error: float
    component_kinds: list[str | None]

    def select_tokens(self, token_a_id: int, token_b_id: int) -> _SideInternalsData:
        def _slice(full_list: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
            out: list[torch.Tensor | None] = []
            for vec in full_list:
                if vec is None:
                    out.append(None)
                else:
                    v = int(vec.shape[0])
                    va = float(vec[token_a_id].item()) if 0 <= token_a_id < v else 0.0
                    vb = float(vec[token_b_id].item()) if 0 <= token_b_id < v else 0.0
                    out.append(
                        torch.tensor(
                            [va if math.isfinite(va) else 0.0, vb if math.isfinite(vb) else 0.0],
                            dtype=torch.float32,
                        )
                    )
            return out

        return _SideInternalsData(
            final_logits=self.final_logits,
            layer_residuals=self.layer_residuals,
            layer_logits=self.layer_logits,
            attn_dla_logits=_slice(self.attn_dla_full),
            mlp_dla_logits=_slice(self.mlp_dla_full),
            dla_residual_rel_error=self.dla_residual_rel_error,
            lens_available=self.lens_available,
            lens_unavailable_reason=self.lens_unavailable_reason,
            lens_last_layer_error=self.lens_last_layer_error,
            component_kinds=list(self.component_kinds),
        )


def _dla_component_label(attn: float, mlp: float, direction: float, seq_label: str) -> str:
    """Name the sublayer that pushes in `direction` (+1 or -1), given signed contributions."""
    attn_push, mlp_push = attn * direction, mlp * direction
    if mlp_push > 0 and mlp_push >= 1.5 * attn_push:
        return "MLP"
    if attn_push > 0 and attn_push >= 1.5 * mlp_push:
        return seq_label
    return f"{seq_label}+MLP"


def _seq_label(points: list[LayerDLAPoint]) -> str:
    """Accurate component label for SSM / Recurrent vs Attention blocks (P2-2)."""
    kinds = {k for p in points for k in (p.component_kind_a, p.component_kind_b) if k}
    if kinds == {"ssm"}:
        return "SSM"
    if kinds == {"recurrent"}:
        return "Recurrent"
    if "ssm" in kinds or "recurrent" in kinds:
        return "SeqMixer"
    return "Attn"


def _summarize_block_dla(block_dla: list[LayerDLAPoint], *, shift: float) -> tuple[list[int], str]:
    """Name the blocks that drive the A -> B logit shift, and the strongest block that works against it.

    A positive contribution pushes toward Model B's choice, a negative one pushes against it. `shift` is
    the real shift of the final logits. Only blocks with its sign can be its cause, so the peak band
    holds only those. Returns `(peak_layer_band, summary)`.
    """
    totals = [p.total_delta_logit or 0.0 for p in block_dla]
    total_abs = sum(abs(t) for t in totals)
    if total_abs <= 1e-8:
        return [], "Identical logits across all blocks (0% shift)"

    direction = 1.0 if (shift if shift != 0.0 else sum(totals)) >= 0 else -1.0
    if not any(t * direction > 0 for t in totals):
        direction = -direction
    pushes = [t * direction for t in totals]
    peak = max(range(len(pushes)), key=lambda idx: pushes[idx])
    band = [idx for idx in (peak - 1, peak, peak + 1) if 0 <= idx < len(pushes) and pushes[idx] >= 0.35 * pushes[peak]]

    points = [block_dla[idx] for idx in band]
    comp = _dla_component_label(
        sum(p.attn_delta_logit or 0.0 for p in points),
        sum(p.mlp_delta_logit or 0.0 for p in points),
        direction,
        _seq_label(points),
    )
    band_str = f"L{band[0]}" if len(band) == 1 else f"L{band[0]}-L{band[-1]}"
    toward, against = "toward Model B's choice", "against Model B's choice"
    share_pct = sum(pushes[idx] for idx in band) / total_abs * 100.0
    summary = (
        f"Peak: {band_str} {comp} pushes {toward if direction > 0 else against} "
        f"({sum(totals[idx] for idx in band):+.2f} logit, {share_pct:.0f}% of all block movement)"
    )

    opposing = min(range(len(pushes)), key=lambda idx: pushes[idx])
    if pushes[opposing] <= -0.35 * pushes[peak]:
        p = block_dla[opposing]
        opp_comp = _dla_component_label(p.attn_delta_logit or 0.0, p.mlp_delta_logit or 0.0, -direction, _seq_label([p]))
        summary += (
            f"; opposed by L{opposing} {opp_comp}, which pushes {against if direction > 0 else toward} "
            f"({totals[opposing]:+.2f} logit)"
        )
    return band, summary


def _choose_comparison_tokens(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
) -> tuple[int, int]:
    """Select `(token_a_id, token_b_id)` — top-1 of A vs top-1 of B, or top-1 vs top-2 if tied."""
    safe_a = torch.nan_to_num(logits_a.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    safe_b = torch.nan_to_num(logits_b.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    tok_a = int(torch.argmax(safe_a).item())
    tok_b = int(torch.argmax(safe_b).item())
    if tok_a != tok_b:
        return tok_a, tok_b

    # Pick runner-up from B (or A) so Delta Logit Lens compares two distinct tokens
    k = min(2, int(safe_b.shape[0]))
    if k >= 2:
        top2 = torch.topk(safe_b, k).indices.tolist()
        for cand in top2:
            if int(cand) != tok_a:
                return tok_a, int(cand)
    return tok_a, tok_b


def _extract_side_internals(
    model: nn.Module,
    prefix_ids: list[int],
    token_a_id: int,
    token_b_id: int,
    *,
    accessor: ModelAccessor | None = None,
) -> _SideInternalsData:
    """Capture one side's trace and vocab/DLA projections at `target_pos = len(prefix_ids) - 1`."""
    acc = accessor or ModelAccessor(model)
    inp = torch.tensor([prefix_ids], dtype=torch.long)
    trace: PositionTrace = capture_position_trace(model, inp, target_pos=len(prefix_ids) - 1, accessor=acc)
    return _project_trace_data(acc, trace, token_a_id, token_b_id)


def _project_trace_data(
    accessor: ModelAccessor,
    trace: PositionTrace,
    token_a_id: int,
    token_b_id: int,
) -> _SideInternalsData:
    num_layers = len(trace.layer_residuals)
    layer_logits: list[torch.Tensor] = []
    attn_dla_logits: list[torch.Tensor | None] = [None] * num_layers
    mlp_dla_logits: list[torch.Tensor | None] = [None] * num_layers

    if trace.lens_available and num_layers > 0:
        # Keep layer logits in float32 (fp16 adds up to ~0.031 logit quantization error at |logit| ~ 32-64)
        # Batch residual logit lens across layers and reuse last_layer_logits from capture verification
        if trace.last_layer_logits is not None:
            if num_layers > 1:
                prev_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals[:-1], dim=0))
                layer_logits = [prev_proj[i] for i in range(num_layers - 1)]
            layer_logits.append(trace.last_layer_logits)
        else:
            all_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals, dim=0))
            layer_logits = [all_proj[i] for i in range(num_layers)]

        # Batch all attention and MLP deltas into a single 2-token projection
        dla_slots: list[tuple[str, int]] = []
        dla_vecs: list[torch.Tensor] = []
        for idx in range(num_layers):
            attn_delta = trace.attn_deltas[idx]
            if attn_delta is not None:
                dla_slots.append(("attn", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(attn_delta))
            mlp_delta = trace.mlp_deltas[idx]
            if mlp_delta is not None:
                dla_slots.append(("mlp", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(mlp_delta))

        if dla_vecs:
            projected = project_linear_deltas_for_tokens(
                accessor,
                torch.stack(dla_vecs, dim=0),
                (token_a_id, token_b_id),
            )
            projected = torch.where(torch.isfinite(projected), projected, torch.zeros_like(projected))
            for row_idx, (kind, layer_idx) in enumerate(dla_slots):
                if kind == "attn":
                    attn_dla_logits[layer_idx] = projected[row_idx]
                else:
                    mlp_dla_logits[layer_idx] = projected[row_idx]

    return _SideInternalsData(
        final_logits=trace.final_logits,
        layer_residuals=trace.layer_residuals,
        layer_logits=layer_logits,
        attn_dla_logits=attn_dla_logits,
        mlp_dla_logits=mlp_dla_logits,
        dla_residual_rel_error=trace.dla_residual_rel_error,
        lens_available=trace.lens_available,
        lens_unavailable_reason=trace.lens_unavailable_reason,
        lens_last_layer_error=trace.lens_last_layer_error,
        component_kinds=list(trace.component_kinds),
    )


def _project_trace_full_vocab_dla(
    accessor: ModelAccessor,
    trace: PositionTrace,
) -> _FullVocabSideInternals:
    """Project layer residuals and all sublayer DLA deltas across the full vocab without knowing token IDs."""
    num_layers = len(trace.layer_residuals)
    layer_logits: list[torch.Tensor] = []
    attn_dla_full: list[torch.Tensor | None] = [None] * num_layers
    mlp_dla_full: list[torch.Tensor | None] = [None] * num_layers

    if trace.lens_available and num_layers > 0:
        if trace.last_layer_logits is not None:
            if num_layers > 1:
                prev_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals[:-1], dim=0))
                layer_logits = [prev_proj[i] for i in range(num_layers - 1)]
            layer_logits.append(trace.last_layer_logits)
        else:
            all_proj = project_to_vocab(accessor, torch.stack(trace.layer_residuals, dim=0))
            layer_logits = [all_proj[i] for i in range(num_layers)]

        dla_slots: list[tuple[str, int]] = []
        dla_vecs: list[torch.Tensor] = []
        for idx in range(num_layers):
            attn_delta = trace.attn_deltas[idx]
            if attn_delta is not None:
                dla_slots.append(("attn", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(attn_delta))
            mlp_delta = trace.mlp_deltas[idx]
            if mlp_delta is not None:
                dla_slots.append(("mlp", idx))
                dla_vecs.append(trace.apply_frozen_final_norm(mlp_delta))

        if dla_vecs:
            projected = project_linear_delta_to_vocab(accessor, torch.stack(dla_vecs, dim=0))
            for row_idx, (kind, layer_idx) in enumerate(dla_slots):
                if kind == "attn":
                    attn_dla_full[layer_idx] = projected[row_idx]
                else:
                    mlp_dla_full[layer_idx] = projected[row_idx]

    return _FullVocabSideInternals(
        final_logits=trace.final_logits,
        layer_residuals=trace.layer_residuals,
        layer_logits=layer_logits,
        attn_dla_full=attn_dla_full,
        mlp_dla_full=mlp_dla_full,
        dla_residual_rel_error=trace.dla_residual_rel_error,
        lens_available=trace.lens_available,
        lens_unavailable_reason=trace.lens_unavailable_reason,
        lens_last_layer_error=trace.lens_last_layer_error,
        component_kinds=list(trace.component_kinds),
    )


def _assemble_token_internals(
    prompt_id: str,
    side: Literal["a", "b"],
    token_pos: int,
    token_a_id: int,
    token_b_id: int,
    data_a: _SideInternalsData,
    data_b: _SideInternalsData,
    tokenizer_a: PreTrainedTokenizerBase,
    tokenizer_b: PreTrainedTokenizerBase,
    *,
    oov_input_tokens_a: int = 0,
    oov_input_tokens_b: int = 0,
) -> TokenInternals:
    """Combine Model A and Model B side traces into a complete `TokenInternals` object."""
    la_final = torch.nan_to_num(data_a.final_logits.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    lb_final = torch.nan_to_num(data_b.final_logits.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    v_a = int(la_final.shape[0])
    v_b = int(lb_final.shape[0])
    shared_v = min(v_a, v_b)

    pa_final = F.softmax(la_final, dim=-1)
    pb_final = F.softmax(lb_final, dim=-1)

    # Top-k delta: merged union of top-6 from A and top-6 from B
    top6_a = torch.topk(pa_final, min(6, v_a)).indices.tolist()
    top6_b = torch.topk(pb_final, min(6, v_b)).indices.tolist()
    union_ids = list(dict.fromkeys([int(i) for i in top6_a] + [int(i) for i in top6_b]))

    top_k_delta: list[TopKDeltaItem] = []
    for tid in union_ids:
        in_a = tid < v_a
        in_b = tid < v_b
        pa = float(pa_final[tid].item()) if in_a else 0.0
        pb = float(pb_final[tid].item()) if in_b else 0.0
        ra = int((pa_final > pa_final[tid]).sum().item()) + 1 if in_a else None
        rb = int((pb_final > pb_final[tid]).sum().item()) + 1 if in_b else None
        loga = float(data_a.final_logits[tid].item()) if in_a else None
        logb = float(data_b.final_logits[tid].item()) if in_b else None
        if loga is not None and not math.isfinite(loga):
            loga = None
        if logb is not None and not math.isfinite(logb):
            logb = None
        dlog = round(logb - loga, 4) if (loga is not None and logb is not None) else None
        tok_text = _decode_single_token(tokenizer_b if in_b else tokenizer_a, tid)
        top_k_delta.append(
            TopKDeltaItem(
                token_id=tid,
                token_text=tok_text,
                prob_a=round(pa, 6),
                prob_b=round(pb, 6),
                rank_a=ra,
                rank_b=rb,
                logit_a=round(loga, 4) if loga is not None else None,
                logit_b=round(logb, 4) if logb is not None else None,
                delta_logit=dlog,
            )
        )
    top_k_delta.sort(key=lambda item: abs(item.delta_logit) if item.delta_logit is not None else 0.0, reverse=True)

    # Delta Logit Lens across layers (P0-1 self-verification + P1-1 layer-count tracking)
    num_layers_a = len(data_a.layer_residuals)
    num_layers_b = len(data_b.layer_residuals)
    layer_count_mismatch = num_layers_a != num_layers_b
    num_layers = min(num_layers_a, num_layers_b)

    lens_available = bool(data_a.lens_available and data_b.lens_available)
    lens_reasons = [r for r in (data_a.lens_unavailable_reason, data_b.lens_unavailable_reason) if r]
    lens_unavailable_reason = "; ".join(lens_reasons) if lens_reasons else None
    lens_last_err = round(max(data_a.lens_last_layer_error, data_b.lens_last_layer_error), 5)

    delta_logit_lens: list[LayerLensPoint] = []
    if lens_available:
        for layer_idx in range(num_layers):
            lla = torch.nan_to_num(data_a.layer_logits[layer_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            llb = torch.nan_to_num(data_b.layer_logits[layer_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            la_ta = float(lla[token_a_id].item()) if token_a_id < lla.shape[0] else 0.0
            la_tb = float(lla[token_b_id].item()) if token_b_id < lla.shape[0] else 0.0
            lb_ta = float(llb[token_a_id].item()) if token_a_id < llb.shape[0] else 0.0
            lb_tb = float(llb[token_b_id].item()) if token_b_id < llb.shape[0] else 0.0
            delta_diff = (lb_tb - lb_ta) - (la_tb - la_ta)

            # Mean-centered logit diff over shared vocab for top promoted/demoted tokens
            ca = lla[:shared_v] - lla[:shared_v].mean()
            cb = llb[:shared_v] - llb[:shared_v].mean()
            diff_vec = cb - ca
            promo_id = int(torch.argmax(diff_vec).item())
            demo_id = int(torch.argmin(diff_vec).item())

            delta_logit_lens.append(
                LayerLensPoint(
                    layer=layer_idx,
                    logit_a_token_a=round(la_ta, 4),
                    logit_a_token_b=round(la_tb, 4),
                    logit_b_token_a=round(lb_ta, 4),
                    logit_b_token_b=round(lb_tb, 4),
                    delta_logit_diff=round(delta_diff, 4),
                    top_promoted_token=_decode_single_token(tokenizer_b, promo_id),
                    top_promoted_delta=round(float(diff_vec[promo_id].item()), 4),
                    top_demoted_token=_decode_single_token(tokenizer_a, demo_id),
                    top_demoted_delta=round(float(diff_vec[demo_id].item()), 4),
                )
            )

    # Compared tokens that one side has no logit for: their logit counts as 0 on that side
    missing_note = "".join(
        f" (Model {name} has no logit for token ID {tid}; it counts as 0)"
        for name, size in (("A", v_a), ("B", v_b))
        for tid in dict.fromkeys((token_a_id, token_b_id))
        if tid >= size
    )

    inflection_layer: int | None = None
    largest_step_layer: int | None = None
    inflection_summary = ""
    if not lens_available:
        inflection_summary = lens_unavailable_reason or "Logit lens unavailable on this architecture"
    elif delta_logit_lens:
        inflection_layer, largest_step_layer, inflection_summary = summarize_inflection(
            delta_logit_lens,
            num_layers_a=num_layers_a,
            num_layers_b=num_layers_b,
            layer_count_mismatch=layer_count_mismatch,
        )
        if inflection_summary and missing_note and (largest_step_layer is not None or layer_count_mismatch):
            inflection_summary += missing_note

    # Residual stream shift (cosine_sim is None when hidden dimensions differ)
    residual_shift: list[LayerResidualPoint] = []
    for layer_idx in range(num_layers):
        ra_vec = torch.nan_to_num(data_a.layer_residuals[layer_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        rb_vec = torch.nan_to_num(data_b.layer_residuals[layer_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        na = float(ra_vec.norm().item())
        nb = float(rb_vec.norm().item())
        if ra_vec.shape == rb_vec.shape:
            l2_d = float((rb_vec - ra_vec).norm().item())
            cos_val = float(F.cosine_similarity(ra_vec.unsqueeze(0), rb_vec.unsqueeze(0), eps=1e-8).item())
            cos_sim: float | None = round(cos_val if math.isfinite(cos_val) else 0.0, 6)
        else:
            l2_d = abs(nb - na)
            cos_sim = None
        residual_shift.append(
            LayerResidualPoint(
                layer=layer_idx,
                norm_a=round(na if math.isfinite(na) else 0.0, 4),
                norm_b=round(nb if math.isfinite(nb) else 0.0, 4),
                l2_delta=round(l2_d if math.isfinite(l2_d) else 0.0, 4),
                cosine_sim=cos_sim,
            )
        )

    # Residual conservation & lens validity check for Block DLA
    rel_err = max(data_a.dla_residual_rel_error, data_b.dla_residual_rel_error)
    if (not lens_available) or rel_err > _DLA_CONSERVATION_MAX_REL_ERR:
        dla_reason = (
            "Block DLA disabled because last-layer logit lens verification failed."
            if not lens_available
            else (
                f"Block DLA disabled: attn+mlp does not conserve layer residual delta "
                f"(rel_err={rel_err:.2f}) on this architecture."
            )
        )
        return TokenInternals(
            token_ref=f"{prompt_id}.{side}.t{token_pos}",
            prompt_id=prompt_id,
            side=side,
            token_pos=token_pos,
            evidence_type="observational",
            token_a_id=token_a_id,
            token_a_text=_decode_single_token(tokenizer_a, token_a_id),
            token_b_id=token_b_id,
            token_b_text=_decode_single_token(tokenizer_b, token_b_id),
            num_layers_a=num_layers_a,
            num_layers_b=num_layers_b,
            layer_count_mismatch=layer_count_mismatch,
            lens_available=lens_available,
            lens_unavailable_reason=lens_unavailable_reason,
            lens_last_layer_error=lens_last_err,
            top_k_delta=top_k_delta,
            delta_logit_lens=delta_logit_lens,
            inflection_layer=inflection_layer,
            largest_step_layer=largest_step_layer,
            inflection_summary=inflection_summary,
            inflection_rule_version=INFLECTION_RULE_VERSION,
            residual_shift=residual_shift,
            block_dla=[],
            dla_available=False,
            dla_unavailable_reason=dla_reason,
            dla_residual_rel_error=round(rel_err, 4),
            dla_summary="DLA unavailable (lens/conservation check failed)",
            peak_layer_band=[],
            oov_input_tokens_a=oov_input_tokens_a,
            oov_input_tokens_b=oov_input_tokens_b,
        )

    # Block DLA (Attention/Mixer + MLP delta logit contribution to tok_B - tok_A).
    # P1-2: If a sublayer is missing on ONE side only (e.g. Mamba vs Llama MLP), treat the
    # missing side as 0.0 so the present side's contribution is NOT erased; None only if both missing.
    block_dla: list[LayerDLAPoint] = []
    for layer_idx in range(num_layers):
        aa = data_a.attn_dla_logits[layer_idx]
        ab = data_b.attn_dla_logits[layer_idx]
        if aa is None and ab is None:
            attn_delta: float | None = None
        else:
            va = float((aa[1] - aa[0]).item()) if aa is not None else 0.0
            vb = float((ab[1] - ab[0]).item()) if ab is not None else 0.0
            attn_delta = round(vb - va, 4)

        ma = data_a.mlp_dla_logits[layer_idx]
        mb = data_b.mlp_dla_logits[layer_idx]
        if ma is None and mb is None:
            mlp_delta: float | None = None
        else:
            va = float((ma[1] - ma[0]).item()) if ma is not None else 0.0
            vb = float((mb[1] - mb[0]).item()) if mb is not None else 0.0
            mlp_delta = round(vb - va, 4)

        if attn_delta is None and mlp_delta is None:
            tot_delta: float | None = None
        else:
            tot_delta = round((attn_delta or 0.0) + (mlp_delta or 0.0), 4)

        kind_a = data_a.component_kinds[layer_idx] if layer_idx < len(data_a.component_kinds) else None
        kind_b = data_b.component_kinds[layer_idx] if layer_idx < len(data_b.component_kinds) else None

        block_dla.append(
            LayerDLAPoint(
                layer=layer_idx,
                attn_delta_logit=attn_delta,
                mlp_delta_logit=mlp_delta,
                total_delta_logit=tot_delta,
                component_kind_a=kind_a,
                component_kind_b=kind_b,
            )
        )

    peak_layer_band: list[int] = []
    dla_summary = ""
    if block_dla:
        if layer_count_mismatch:
            dla_summary = (
                f"Layer counts differ (A={num_layers_a}L vs B={num_layers_b}L); "
                f"showing unaligned shared prefix L0-L{num_layers - 1} without peak share."
            )
        else:
            peak_layer_band, dla_summary = _summarize_block_dla(block_dla, shift=delta_logit_lens[-1].delta_logit_diff)
            if peak_layer_band:
                dla_summary += missing_note

    return TokenInternals(
        token_ref=f"{prompt_id}.{side}.t{token_pos}",
        prompt_id=prompt_id,
        side=side,
        token_pos=token_pos,
        evidence_type="observational",
        token_a_id=token_a_id,
        token_a_text=_decode_single_token(tokenizer_a, token_a_id),
        token_b_id=token_b_id,
        token_b_text=_decode_single_token(tokenizer_b, token_b_id),
        num_layers_a=num_layers_a,
        num_layers_b=num_layers_b,
        layer_count_mismatch=layer_count_mismatch,
        lens_available=lens_available,
        lens_unavailable_reason=lens_unavailable_reason,
        lens_last_layer_error=lens_last_err,
        top_k_delta=top_k_delta,
        delta_logit_lens=delta_logit_lens,
        inflection_layer=inflection_layer,
        largest_step_layer=largest_step_layer,
        inflection_summary=inflection_summary,
        inflection_rule_version=INFLECTION_RULE_VERSION,
        residual_shift=residual_shift,
        block_dla=block_dla,
        dla_available=True,
        dla_unavailable_reason=None,
        dla_residual_rel_error=round(rel_err, 4),
        dla_summary=dla_summary,
        peak_layer_band=peak_layer_band,
        oov_input_tokens_a=oov_input_tokens_a,
        oov_input_tokens_b=oov_input_tokens_b,
    )
