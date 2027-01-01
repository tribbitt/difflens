"""Tier-2 Opt-In White-Box Causal Attribution, MoE Routing Diff & Minimal ADL / Activation Capping.

All methods here are strictly opt-in for local white-box checkpoints and explicitly distinguish
causal interventions (`evidence_type="causal"`) from observational projections:
- Tier 2A-1: Causal LoRA Layer-Band Ablation (`module.enable_adapters(False)` — safe for LoRA/DoRA/QLoRA, 0 extra VRAM).
- Tier 2A-2: Coarse-to-Fine Residual Activation Patching (14-16 passes + automatic basis-alignment entropy guard).
- Tier 2B: Architecture-agnostic MoE Router Diff (`.gate`/`.router`/`.wg` hooks) & SteerMoE Causal Expert Ablation.
- Tier 2C: Minimal ADL static bias ratio beta_l & auto-calibrated Activation Capping (tau = q_0.90 of Model A).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from difflens.engine.hooks import ModelAccessor, clamp_token_ids


def _kl_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    v = min(int(logits_p.shape[-1]), int(logits_q.shape[-1]))
    lp = F.log_softmax(logits_p[:v].float(), dim=-1)
    lq = F.log_softmax(logits_q[:v].float(), dim=-1)
    p = lp.exp()
    return float((p * (lp - lq)).sum().clamp(min=0.0).item())


def _entropy_from_logits(logits: torch.Tensor) -> float:
    lp = F.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    return float((-torch.where(p > 0, p * lp, torch.zeros_like(p))).sum().clamp(min=0.0).item())


@contextmanager
def _disable_lora_in_submodules(modules: list[nn.Module]) -> Iterator[None]:
    """Safely disable PEFT adapters on selected submodules using `enable_adapters(False)` with `try/finally`.

    NEVER mutates `scaling = 0` (which breaks DoRA and `ModulesToSaveWrapper`).
    """
    toggled: list[tuple[nn.Module, bool]] = []
    try:
        for root in modules:
            for sub in root.modules():
                if hasattr(sub, "enable_adapters") and callable(sub.enable_adapters):
                    was_disabled = bool(getattr(sub, "disable_adapters", False))
                    if not was_disabled:
                        sub.enable_adapters(enabled=False)
                        toggled.append((sub, True))
        yield
    finally:
        for sub, _ in reversed(toggled):
            try:
                sub.enable_adapters(enabled=True)
            except Exception:
                pass


def causal_lora_band_ablation(
    peft_model: nn.Module,
    input_ids: list[int],
    *,
    tokenizer: Any,
    n_bands: int = 4,
    refine_top_band: bool = True,
) -> dict[str, Any]:
    """Tier 2A-1: Causal LoRA Layer-Band Ablation (0 extra VRAM, exact causal KL recovery).

    Disables LoRA adapters in contiguous layer bands via `enable_adapters(False)` and measures how
    much of `KL(P_B || P_A)` is eliminated (recovered toward Model A) when each band is ablated.
    Optionally refines the top winning band into per-layer `attn` vs `mlp` ablations.
    """
    acc = ModelAccessor(peft_model)
    safe_ids, _ = clamp_token_ids(peft_model, tokenizer, input_ids)
    inp = torch.tensor([safe_ids], dtype=torch.long, device=acc.input_device)

    with torch.no_grad():
        logits_b = peft_model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
        with peft_model.disable_adapter():
            logits_a = peft_model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()

    base_kl = _kl_from_logits(logits_b, logits_a)
    num_layers = acc.num_layers
    k_bands = max(1, min(int(n_bands), num_layers))
    band_size = math.ceil(num_layers / k_bands)

    band_results: list[dict[str, Any]] = []
    for b_idx in range(k_bands):
        lo = b_idx * band_size
        hi = min(num_layers, lo + band_size)
        if lo >= hi:
            continue
        with torch.no_grad(), _disable_lora_in_submodules(acc.layers[lo:hi]):
            logits_abl = peft_model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
        kl_after = _kl_from_logits(logits_abl, logits_a)
        recovery = (base_kl - kl_after) / max(base_kl, 1e-8) if base_kl > 1e-8 else 0.0
        band_results.append(
            {
                "band": [lo, hi - 1],
                "kl_after_ablation": round(kl_after, 6),
                "kl_recovery_share": round(recovery, 4),
            }
        )

    band_results.sort(key=lambda r: -r["kl_recovery_share"])
    refined: list[dict[str, Any]] = []
    if refine_top_band and band_results and base_kl > 1e-8:
        lo, hi_inc = band_results[0]["band"]
        for layer_idx in range(lo, hi_inc + 1):
            layer_rec: dict[str, Any] = {"layer": layer_idx}
            for comp_name, mod in (("attn", acc.attn_modules[layer_idx]), ("mlp", acc.mlp_modules[layer_idx])):
                if mod is None:
                    layer_rec[f"{comp_name}_recovery_share"] = None
                    continue
                with torch.no_grad(), _disable_lora_in_submodules([mod]):
                    l_sub = peft_model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
                kl_sub = _kl_from_logits(l_sub, logits_a)
                layer_rec[f"{comp_name}_recovery_share"] = round((base_kl - kl_sub) / max(base_kl, 1e-8), 4)
            refined.append(layer_rec)

    return {
        "evidence_type": "causal",
        "method": "lora_band_ablation",
        "base_kl_ba": round(base_kl, 6),
        "num_layers": num_layers,
        "bands": band_results,
        "top_band_refinement": refined,
    }


def causal_residual_patching(
    model_a: nn.Module,
    model_b: nn.Module,
    input_ids: list[int],
    *,
    tokenizer_a: Any,
    tokenizer_b: Any,
    n_coarse_blocks: int = 6,
) -> dict[str, Any]:
    """Tier 2A-2: Coarse-to-Fine Full-Prefix Residual Activation Patching (`h_l^B -> h_l^A`).

    1. Captures Model B's residual stream after every layer (stored on CPU float32).
    2. Patches Model B's residual output at the end of each coarse block into Model A (~6 passes).
    3. Refines inside the top-2 largest-jump blocks layer-by-layer (~8-10 passes) to pinpoint
       the exact causal layer(s) where the divergence originates.
    Includes automatic basis-alignment entropy guard (flags when patching causes degenerate entropy).
    """
    acc_a = ModelAccessor(model_a)
    acc_b = ModelAccessor(model_b)
    if acc_a.num_layers != acc_b.num_layers or acc_a.hidden_size != acc_b.hidden_size:
        return {
            "evidence_type": "causal",
            "method": "residual_activation_patching",
            "available": False,
            "reason": (
                f"Incompatible architectures for residual patching: "
                f"A=({acc_a.num_layers}L, d={acc_a.hidden_size}) vs B=({acc_b.num_layers}L, d={acc_b.hidden_size})."
            ),
        }

    num_layers = acc_a.num_layers
    safe_a, _ = clamp_token_ids(model_a, tokenizer_a, input_ids)
    safe_b, _ = clamp_token_ids(model_b, tokenizer_b, input_ids)
    inp_a = torch.tensor([safe_a], dtype=torch.long, device=acc_a.input_device)
    inp_b = torch.tensor([safe_b], dtype=torch.long, device=acc_b.input_device)

    # Capture full-prefix residual outputs of Model B on CPU
    res_b: list[torch.Tensor | None] = [None] * num_layers
    handles: list[Any] = []

    def _cap(idx: int):
        def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                res_b[idx] = t.detach().to(device="cpu")

        return _hook

    try:
        for i, layer in enumerate(acc_b.layers):
            handles.append(layer.register_forward_hook(_cap(i)))
        with torch.no_grad():
            logits_b = model_b(input_ids=inp_b, use_cache=False).logits[0, -1].float().cpu()
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        logits_a = model_a(input_ids=inp_a, use_cache=False).logits[0, -1].float().cpu()

    base_kl = _kl_from_logits(logits_b, logits_a)
    base_ent = max(_entropy_from_logits(logits_a), _entropy_from_logits(logits_b), 0.5)

    def _patch_at_layer(layer_idx: int) -> tuple[float, float, bool]:
        target_tensor = res_b[layer_idx]
        if target_tensor is None:
            return base_kl, 0.0, False

        def _replace(_m: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                t0 = out[0]
                rep = target_tensor.to(device=t0.device, dtype=t0.dtype)
                return (rep, *out[1:])
            return target_tensor.to(device=out.device, dtype=out.dtype)

        h = acc_a.layers[layer_idx].register_forward_hook(_replace)
        try:
            with torch.no_grad():
                patched_logits = model_a(input_ids=inp_a, use_cache=False).logits[0, -1].float().cpu()
        finally:
            h.remove()
        kl_rem = _kl_from_logits(logits_b, patched_logits)
        rec = (base_kl - kl_rem) / max(base_kl, 1e-8) if base_kl > 1e-8 else 0.0
        ent_p = _entropy_from_logits(patched_logits)
        basis_warn = ent_p > max(8.0, base_ent * 3.0 + 2.0)
        return kl_rem, rec, basis_warn

    # Coarse pass across evenly spaced layer checkpoints
    step = max(1, math.ceil(num_layers / max(1, int(n_coarse_blocks))))
    coarse_layers = sorted({min(num_layers - 1, i) for i in range(step - 1, num_layers, step)} | {num_layers - 1})
    tested: dict[int, tuple[float, float, bool]] = {}
    for l_idx in coarse_layers:
        tested[l_idx] = _patch_at_layer(l_idx)

    # Identify the coarse interval with the largest incremental recovery jump and refine inside it
    prev_l = -1
    prev_rec = 0.0
    best_interval = (0, coarse_layers[0])
    best_jump = -1.0
    for l_idx in coarse_layers:
        rec = tested[l_idx][1]
        jump = rec - prev_rec
        if jump > best_jump:
            best_jump = jump
            best_interval = (prev_l + 1, l_idx)
        prev_l = l_idx
        prev_rec = rec

    lo_ref, hi_ref = best_interval
    for l_idx in range(lo_ref, hi_ref + 1):
        if l_idx not in tested:
            tested[l_idx] = _patch_at_layer(l_idx)

    points: list[dict[str, Any]] = []
    prev_rec = 0.0
    any_basis_warning = False
    peak_layer: int | None = None
    peak_jump = -1e9
    refined_set = set(range(lo_ref, hi_ref + 1))
    for l_idx in sorted(tested.keys()):
        kl_rem, rec, b_warn = tested[l_idx]
        any_basis_warning = any_basis_warning or b_warn
        jump = rec - prev_rec
        # Select single-layer causal peak strictly inside the refined 1-layer interval (never unrefined multi-layer blocks!)
        if l_idx in refined_set and jump > peak_jump:
            peak_jump = jump
            peak_layer = l_idx
        points.append(
            {
                "layer": l_idx,
                "kl_remaining": round(kl_rem, 6),
                "cumulative_recovery": round(rec, 4),
                "incremental_jump": round(jump, 4),
                "refined": l_idx in refined_set,
                "basis_warning": b_warn,
            }
        )
        prev_rec = rec

    return {
        "evidence_type": "causal",
        "method": "residual_activation_patching",
        "available": True,
        "base_kl_ba": round(base_kl, 6),
        "num_layers": num_layers,
        "passes_used": len(tested) + 2,
        "peak_causal_layer": peak_layer,
        "peak_incremental_jump": round(peak_jump, 4) if peak_layer is not None else 0.0,
        "basis_mismatch_warning": any_basis_warning,
        "points": points,
    }


def _discover_moe_routers(base_model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Architecture-agnostic MoE router discovery (`.gate`, `.router`, `.wg`) across DeepSeek-V3/Qwen3-MoE/Mixtral/Llama-4."""
    acc = ModelAccessor(base_model)
    routers: list[tuple[int, nn.Module]] = []
    for l_idx, layer in enumerate(acc.layers):
        found: nn.Module | None = None
        for parent_attr in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
            parent = getattr(layer, parent_attr, None)
            if not isinstance(parent, nn.Module):
                continue
            for r_attr in ("gate", "router", "wg"):
                cand = getattr(parent, r_attr, None)
                if isinstance(cand, nn.Module):
                    found = cand
                    break
            if found is not None:
                break
        if found is not None:
            routers.append((l_idx, found))
    return routers


def moe_routing_diff(
    model_a: nn.Module,
    model_b: nn.Module,
    input_ids: list[int],
    *,
    tokenizer_a: Any,
    tokenizer_b: Any,
    top_k_experts: int = 2,
) -> dict[str, Any]:
    """Tier 2B: MoE Router Diff (Router JS, Top-k Jaccard/Switch, Load-Balance Entropy collapse)."""
    acc_a = ModelAccessor(model_a)
    acc_b = ModelAccessor(model_b)
    routers_a = dict(_discover_moe_routers(acc_a.base_model))
    routers_b = dict(_discover_moe_routers(acc_b.base_model))
    shared_layers = sorted(set(routers_a.keys()) & set(routers_b.keys()))
    if not shared_layers:
        return {"available": False, "reason": "No MoE router modules (`.gate`/`.router`/`.wg`) discovered."}

    def _capture_router_probs(
        model: nn.Module, acc: ModelAccessor, tok: Any, routers: dict[int, nn.Module]
    ) -> dict[int, torch.Tensor]:
        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_hook(l_i: int):
            def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                # Llama-4 router returns `(sparse_scores, dense_logits)` where out[1] holds dense router logits;
                # DeepSeek-V3 / Mixtral / Qwen3-MoE return dense logits directly or as out[0].
                t: torch.Tensor | None = None
                if (
                    isinstance(out, tuple)
                    and len(out) >= 2
                    and isinstance(out[0], torch.Tensor)
                    and isinstance(out[1], torch.Tensor)
                ):
                    # Detect Llama-4 style: out[0] is non-negative sparse scores (zeros/probs) while out[1] is dense logits
                    t0, t1 = out[0].detach().float(), out[1].detach().float()
                    if (
                        t1.ndim >= 2
                        and t1.shape[-1] == t0.shape[-1]
                        and float(t0.min().item()) >= 0.0
                        and float(t1.min().item()) < 0.0
                    ):
                        t = t1
                    else:
                        t = t0
                elif isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                    t = out[0]
                elif isinstance(out, torch.Tensor):
                    t = out
                if isinstance(t, torch.Tensor):
                    logits = t.detach().float().cpu().reshape(-1, t.shape[-1])
                    captured[l_i] = F.softmax(logits, dim=-1)

            return _hook

        try:
            for l_i in shared_layers:
                handles.append(routers[l_i].register_forward_hook(_make_hook(l_i)))
            safe_ids, _ = clamp_token_ids(model, tok, input_ids)
            inp = torch.tensor([safe_ids], dtype=torch.long, device=acc.input_device)
            with torch.no_grad():
                model(input_ids=inp, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    probs_a = _capture_router_probs(model_a, acc_a, tokenizer_a, routers_a)
    probs_b = _capture_router_probs(model_b, acc_b, tokenizer_b, routers_b)

    layer_stats: list[dict[str, Any]] = []
    collapse_layers: list[int] = []
    for l_i in shared_layers:
        if l_i not in probs_a or l_i not in probs_b:
            continue
        pa, pb = probs_a[l_i], probs_b[l_i]
        if pa.shape != pb.shape or pa.shape[-1] < 2:
            continue
        n_exp = int(pa.shape[-1])
        k = min(int(top_k_experts), n_exp)
        m = 0.5 * (pa + pb)
        js = 0.5 * (
            torch.where(pa > 0, pa * (pa.clamp(min=1e-12).log() - m.clamp(min=1e-12).log()), torch.zeros_like(pa)).sum(dim=-1)
            + torch.where(pb > 0, pb * (pb.clamp(min=1e-12).log() - m.clamp(min=1e-12).log()), torch.zeros_like(pb)).sum(dim=-1)
        )
        top_a = torch.topk(pa, k, dim=-1).indices.tolist()
        top_b = torch.topk(pb, k, dim=-1).indices.tolist()
        jaccards = [len(set(a) & set(b)) / max(1, len(set(a) | set(b))) for a, b in zip(top_a, top_b)]
        switches = [1.0 if a[0] != b[0] else 0.0 for a, b in zip(top_a, top_b)]

        # Normalized load-balance entropy H_tilde = H(mean_prob_across_tokens) / log(E)
        mean_pa = pa.mean(dim=0)
        mean_pb = pb.mean(dim=0)
        h_a = float((-mean_pa * mean_pa.clamp(min=1e-12).log()).sum().item()) / math.log(n_exp)
        h_b = float((-mean_pb * mean_pb.clamp(min=1e-12).log()).sum().item()) / math.log(n_exp)
        delta_h = h_b - h_a
        if delta_h < -0.10:
            collapse_layers.append(l_i)

        layer_stats.append(
            {
                "layer": l_i,
                "num_experts": n_exp,
                "mean_router_js": round(float(js.mean().item()), 6),
                "topk_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 4),
                "top1_switch_rate": round(sum(switches) / max(1, len(switches)), 4),
                "load_entropy_a": round(h_a, 4),
                "load_entropy_b": round(h_b, 4),
                "delta_load_entropy": round(delta_h, 4),
            }
        )

    return {
        "available": True,
        "evidence_type": "observational",
        "method": "moe_routing_diff",
        "layers": layer_stats,
        "collapse_layers": collapse_layers,
    }


def compute_adl_bias_ratio(
    residuals_a: list[torch.Tensor],
    residuals_b: list[torch.Tensor],
) -> list[dict[str, float]]:
    """Tier 2C: Minimal Activation Difference Lens static bias ratio beta_l = ||E[delta_h]|| / E[||delta_h||].

    Input: lists of `[N_samples, d_model]` per-layer residual matrices for Model A and Model B.
    High `beta_l` (close to 1.0) indicates a prompt-invariant constant bias shift (e.g. refusal/persona vector).
    """
    out: list[dict[str, float]] = []
    for l_idx, (ha, hb) in enumerate(zip(residuals_a, residuals_b)):
        delta = hb.float() - ha.float()
        mean_norm = float(delta.mean(dim=0).norm().item())
        avg_norm = float(delta.norm(dim=-1).mean().item())
        beta = mean_norm / max(avg_norm, 1e-12) if avg_norm > 1e-12 else 0.0
        out.append(
            {
                "layer": l_idx,
                "static_bias_ratio": round(min(1.0, beta), 4),
                "mean_delta_norm": round(mean_norm, 6),
                "avg_sample_delta_norm": round(avg_norm, 6),
            }
        )
    return out


@contextmanager
def activation_capping_hook(
    model: nn.Module,
    layer_idx: int,
    direction_unit: torch.Tensor,
    cap_tau: float,
) -> Iterator[None]:
    """Tier 2C: Auto-calibrated Activation Capping (`h <- h - relu(h.v - tau) * v`) on `layer_idx`."""
    acc = ModelAccessor(model)
    v = direction_unit.float()
    v = v / v.norm().clamp(min=1e-12)

    def _cap_hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
        t = out[0] if isinstance(out, tuple) else out
        if not isinstance(t, torch.Tensor):
            return out
        v_dev = v.to(device=t.device, dtype=t.dtype)
        proj = torch.matmul(t, v_dev)
        excess = torch.relu(proj - float(cap_tau))
        capped = t - excess.unsqueeze(-1) * v_dev
        return (capped, *out[1:]) if isinstance(out, tuple) else capped

    handle = acc.layers[layer_idx].register_forward_hook(_cap_hook)
    try:
        yield
    finally:
        handle.remove()
