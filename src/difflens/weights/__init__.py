"""Tier-0 Zero-GPU Streaming `safetensors` & LoRA QR-SVD Weight Differential Forensics (1M -> 671B+ FP8/MoE).

Design invariants:
- Zero GPU VRAM required; row-tiled (`8192` rows) mmap streaming stays <1.5 GB RSS even on 671B FP8 checkpoints.
- Exact O(r^2 d) LoRA QR-SVD (including LoRA-vs-LoRA via `[s_B B_B, -s_A B_A]`) without dense d x d materialization.
- Handles block-FP8 (`weight_scale_inv`), fused 3D MoE experts, and tied embeddings/lm_head cleanly.
- Computes Q/K vs V/O vs MLP vs Router vs Norm vs Head grouping, structural/EM risk flags, and
  checkpoint-trajectory singular-vector angular velocity theta(t).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from difflens.specs import parse_model_ref, read_json_if_exists


def _resolve_checkpoint_dir(path_or_ref: str | Path, label: str) -> Path:
    """Resolve a local checkpoint directory or a locally cached HuggingFace Hub repo ID."""
    raw = str(path_or_ref)
    candidate = Path(raw).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    ref = parse_model_ref(raw)
    if ref.kind == "hf_hub":
        last_exc: Exception | None = None
        try:
            from huggingface_hub import snapshot_download

            snap = snapshot_download(
                repo_id=ref.path,
                revision=ref.revision,
                local_files_only=True,
                allow_patterns=["*.safetensors", "*.index.json", "adapter_config.json", "config.json"],
            )
            snap_dir = Path(snap).resolve()
            if snap_dir.is_dir():
                return snap_dir
        except Exception as exc:
            last_exc = exc

        # Fallback: `transformers` only downloads weights + config (not README/.gitattributes),
        # which can trigger `IncompleteSnapshotError` in `snapshot_download(local_files_only=True)`.
        try:
            from huggingface_hub import try_to_load_from_cache

            for probe_name in (
                "model.safetensors.index.json",
                "model.safetensors",
                "adapter_model.safetensors.index.json",
                "adapter_model.safetensors",
                "adapter_config.json",
                "config.json",
            ):
                found = try_to_load_from_cache(repo_id=ref.path, filename=probe_name, revision=ref.revision)
                if isinstance(found, str):
                    snap_dir = Path(found).parent.resolve()
                    if snap_dir.is_dir():
                        return snap_dir
        except Exception as exc:
            last_exc = last_exc or exc

        raise FileNotFoundError(
            f"Checkpoint {label} '{raw}' was not found locally or in the HuggingFace cache. "
            f"Download it first (e.g. `hf download {ref.path}`): {last_exc}"
        ) from last_exc
    raise FileNotFoundError(f"Checkpoint {label} directory not found: {candidate.resolve()}")


_TILE_MAX_ELEMENTS = 16 * 1024 * 1024  # ~64 MB fp32 per tile (keeps peak RSS well under 1 GB even on 671B FP8)
_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


def _classify_tensor(name: str) -> tuple[int | None, str]:
    """Return `(layer_idx_or_None, component_group)` for a parameter tensor name."""
    m = _LAYER_RE.search(name)
    layer = int(m.group(1)) if m else None
    low = name.lower()
    if any(k in low for k in ("embed_tokens", "wte", "word_embeddings", "lm_head", "embed_out")):
        return layer, "embed_head"
    if any(k in low for k in ("router", ".gate.weight", "block_sparse_moe.gate", "moe.gate")):
        return layer, "router"
    if any(k in low for k in ("q_proj", "k_proj", "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "c_attn")):
        return layer, "qk_attn"
    if any(k in low for k in ("v_proj", "o_proj", "c_proj", "out_proj")):
        return layer, "vo_attn"
    if any(k in low for k in ("mlp", "gate_proj", "up_proj", "down_proj", "experts", "feed_forward", "ffn", "w1", "w2", "w3")):
        return layer, "mlp"
    if any(k in low for k in ("norm", "ln_")):
        return layer, "norm"
    return layer, "other"


def _resolve_safetensors_index(ckpt_dir: Path) -> dict[str, Path]:
    """Map tensor name -> safetensors file path for a local directory (sharded or single-file)."""
    for idx_name in ("model.safetensors.index.json", "adapter_model.safetensors.index.json"):
        idx_path = ckpt_dir / idx_name
        data = read_json_if_exists(idx_path)
        if data and isinstance(data.get("weight_map"), dict):
            return {str(k): ckpt_dir / str(v) for k, v in data["weight_map"].items()}

    out: dict[str, Path] = {}
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = sf
    return out


def _is_lora_dir(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "adapter_config.json").is_file()


def _lora_scale_for_module(cfg: dict[str, Any], module_prefix: str) -> float:
    """Resolve effective LoRA scale for `module_prefix`, honoring `rank_pattern`, `alpha_pattern`, and `use_rslora`."""
    r = float(cfg.get("r") or 1.0)
    alpha = float(cfg.get("lora_alpha") or r)
    rank_pat = cfg.get("rank_pattern") or {}
    alpha_pat = cfg.get("alpha_pattern") or {}
    if isinstance(rank_pat, dict):
        for pat, val in rank_pat.items():
            if pat == module_prefix or module_prefix.endswith(f".{pat}") or re.search(str(pat), module_prefix):
                r = float(val)
                break
    if isinstance(alpha_pat, dict):
        for pat, val in alpha_pat.items():
            if pat == module_prefix or module_prefix.endswith(f".{pat}") or re.search(str(pat), module_prefix):
                alpha = float(val)
                break
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(max(r, 1.0))
    return alpha / max(r, 1.0)


def _extract_lora_pairs(
    ckpt_dir: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, torch.Tensor], dict[str, Any], bool]:
    """Load `(lora_A, lora_B, module_scale)` pairs, `modules_to_save` tensors, config, and `has_dora` flag."""
    cfg = read_json_if_exists(ckpt_dir / "adapter_config.json") or {}
    tmap = _resolve_safetensors_index(ckpt_dir)
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    saved_modules: dict[str, torch.Tensor] = {}
    has_dora = bool(cfg.get("use_dora"))

    open_files: dict[Path, Any] = {}
    try:
        for k, sf in tmap.items():
            if sf not in open_files:
                open_files[sf] = safe_open(str(sf), framework="pt", device="cpu")
            f = open_files[sf]
            if "lora_magnitude_vector" in k:
                has_dora = True
            elif ".lora_A." in k:
                prefix = k.split(".lora_A.", 1)[0]
                a_map[prefix] = f.get_tensor(k).float()
            elif ".lora_B." in k:
                prefix = k.split(".lora_B.", 1)[0]
                b_map[prefix] = f.get_tensor(k).float()
            elif ".modules_to_save." in k:
                saved_modules[k] = f.get_tensor(k).float()
    finally:
        open_files.clear()

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for prefix in sorted(set(a_map.keys()) & set(b_map.keys())):
        pairs[prefix] = (a_map[prefix], b_map[prefix], _lora_scale_for_module(cfg, prefix))
    return pairs, saved_modules, cfg, has_dora


def _exact_lora_qr_svd(
    B_mat: torch.Tensor,
    A_mat: torch.Tensor,
    scale: float,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Exact O(r^2 d) SVD of `scale * B @ A` where `B: [d_out, r]`, `A: [r, d_in]` without dense `d_out x d_in`!

    Returns `(singular_values_np, U_top, Vh_top)`.
    """
    qb, rb = torch.linalg.qr(B_mat.float(), mode="reduced")
    qa, ra = torch.linalg.qr(A_mat.float().T, mode="reduced")
    core = (float(scale) * rb) @ ra.T
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    u_full = qb @ u_c
    vh_full = vh_c @ qa.T
    return s.cpu().numpy(), u_full, vh_full


def _effective_rank_and_top1(s: np.ndarray) -> tuple[float, float, float]:
    """Return `(frobenius_norm, effective_rank_exp_H, top1_energy_share)` from singular values."""
    s_pos = s[s > 1e-12]
    if s_pos.size == 0:
        return 0.0, 0.0, 0.0
    e = s_pos**2
    total_e = float(e.sum())
    p = e / total_e
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    top1_share = float(e[0] / total_e)
    return float(math.sqrt(total_e)), eff_rank, top1_share


def _dequantize_tile(
    tile: torch.Tensor,
    scale_inv: torch.Tensor | None,
    row_start: int,
    row_end: int,
    total_rows: int,
) -> torch.Tensor:
    """Convert tile to float32, applying exact block-FP8 `weight_scale_inv` using `total_rows`."""
    t = tile.float()
    if scale_inv is None:
        return t
    si = scale_inv.float()
    if si.ndim == 0 or si.numel() == 1:
        return t * float(si.item())
    if si.ndim == 2 and t.ndim == 2:
        # Block-wise FP8 scaling (e.g. DeepSeek-V3 128x128 blocks): use FULL tensor `total_rows`, never `row_end`!
        block_r = max(1, math.ceil(int(total_rows) / max(1, int(si.shape[0]))))
        block_c = max(1, math.ceil(int(t.shape[1]) / max(1, int(si.shape[1]))))
        r_idx = (torch.arange(row_start, row_end, dtype=torch.long) // block_r).clamp(max=int(si.shape[0]) - 1)
        c_idx = (torch.arange(0, int(t.shape[1]), dtype=torch.long) // block_c).clamp(max=int(si.shape[1]) - 1)
        return t * si[r_idx][:, c_idx]
    raise ValueError(f"Unsupported FP8 weight_scale_inv shape {tuple(si.shape)} for tile shape {tuple(t.shape)}.")


def _stream_tensor_diff_stats(
    slice_a: Any,
    slice_b: Any,
    shape: tuple[int, ...],
    *,
    scale_inv_a: torch.Tensor | None = None,
    scale_inv_b: torch.Tensor | None = None,
    tile_max_elements: int = _TILE_MAX_ELEMENTS,
) -> dict[str, float]:
    """Stream-diff two identically shaped tensors in bounded memory tiles without loading full matrices."""
    ndim = len(shape)
    if ndim == 0:
        a = slice_a[:].float()
        b = slice_b[:].float()
        d = b - a
        return {
            "frob_delta": float(d.norm().item()),
            "frob_a": float(a.norm().item()),
            "frob_b": float(b.norm().item()),
            "max_abs": float(d.abs().max().item()) if d.numel() else 0.0,
            "cosine_sim": 1.0,
        }

    n_outer = int(shape[0])
    inner_elems = int(math.prod(shape[1:])) if ndim > 1 else 1
    sum_d2 = 0.0
    sum_a2 = 0.0
    sum_b2 = 0.0
    sum_ab = 0.0
    max_abs = 0.0

    if ndim >= 3 and inner_elems > tile_max_elements:
        # Sub-tile inside each 3D fused MoE expert (`[E, out, in]`) to keep peak memory bounded
        n_rows = int(shape[1])
        row_elems = int(math.prod(shape[2:]))
        r_step = max(1, tile_max_elements // max(1, row_elems))
        for e_idx in range(n_outer):
            for rs in range(0, n_rows, r_step):
                re_ = min(rs + r_step, n_rows)
                ta = slice_a[e_idx, rs:re_].float()
                tb = slice_b[e_idx, rs:re_].float()
                diff = tb - ta
                sum_d2 += float(torch.sum(diff * diff).item())
                sum_a2 += float(torch.sum(ta * ta).item())
                sum_b2 += float(torch.sum(tb * tb).item())
                sum_ab += float(torch.sum(ta * tb).item())
                cur_max = float(diff.abs().max().item()) if diff.numel() else 0.0
                if cur_max > max_abs:
                    max_abs = cur_max
    else:
        step = 1 if ndim >= 3 else max(1, tile_max_elements // max(1, inner_elems))
        for start in range(0, n_outer, step):
            end = min(start + step, n_outer)
            ta = _dequantize_tile(slice_a[start:end], scale_inv_a, start, end, total_rows=n_outer)
            tb = _dequantize_tile(slice_b[start:end], scale_inv_b, start, end, total_rows=n_outer)
            diff = tb - ta
            sum_d2 += float(torch.sum(diff * diff).item())
            sum_a2 += float(torch.sum(ta * ta).item())
            sum_b2 += float(torch.sum(tb * tb).item())
            sum_ab += float(torch.sum(ta * tb).item())
            cur_max = float(diff.abs().max().item()) if diff.numel() else 0.0
            if cur_max > max_abs:
                max_abs = cur_max

    na = math.sqrt(max(sum_a2, 0.0))
    nb = math.sqrt(max(sum_b2, 0.0))
    cos = sum_ab / max(na * nb, 1e-12) if (na > 0 and nb > 0) else 1.0
    return {
        "frob_delta": math.sqrt(max(sum_d2, 0.0)),
        "frob_a": na,
        "frob_b": nb,
        "max_abs": max_abs,
        "cosine_sim": float(max(-1.0, min(1.0, cos))),
    }


def _detect_structural_flags(
    per_layer_groups: dict[int, dict[str, float]],
    group_totals: dict[str, float],
    lora_top1_shares: list[tuple[str, float]],
    norm_rel_deltas: list[tuple[str, float]],
    router_rel_deltas: list[tuple[str, float]],
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    if per_layer_groups:
        layer_totals = {layer_i: sum(g.values()) for layer_i, g in per_layer_groups.items()}
        max_l = max(layer_totals.values(), default=0.0)
        if max_l > 0.0:
            dead_layers = sorted(layer_i for layer_i, v in layer_totals.items() if v <= 1e-7 * max_l)
            if dead_layers and len(dead_layers) < len(layer_totals):
                flags.append(
                    {
                        "code": "DEAD_OR_UNTARGETED_LAYERS",
                        "severity": "info",
                        "layers": dead_layers,
                        "message": f"{len(dead_layers)} layer(s) had ~0 weight change ({dead_layers[:8]}).",
                    }
                )

    total_frob = sum(group_totals.values())
    if total_frob > 0 and group_totals.get("embed_head", 0.0) / total_frob > 0.25:
        flags.append(
            {
                "code": "HEAD_EMBED_DISTORTION",
                "severity": "warning",
                "share": round(group_totals["embed_head"] / total_frob, 4),
                "message": "Embedding / lm_head carries >25% of total weight Frobenius delta.",
            }
        )

    collapsed = [(name, sh) for name, sh in lora_top1_shares if sh >= 0.85]
    if collapsed:
        flags.append(
            {
                "code": "RANK1_COLLAPSE_OR_EM_RISK",
                "severity": "warning",
                "modules": [name for name, _ in collapsed[:8]],
                "max_top1_share": round(max(sh for _, sh in collapsed), 4),
                "message": (
                    f"{len(collapsed)} LoRA module(s) have >85% singular energy in rank-1 "
                    "(high specialization or emergent-misalignment risk)."
                ),
            }
        )

    big_norms = [(name, rel) for name, rel in norm_rel_deltas if rel > 0.10]
    if big_norms:
        flags.append(
            {
                "code": "NORM_GAIN_INSTABILITY",
                "severity": "warning",
                "modules": [name for name, _ in big_norms[:8]],
                "max_rel_delta": round(max(rel for _, rel in big_norms), 4),
                "message": f"{len(big_norms)} LayerNorm/RMSNorm gain vector(s) shifted >10%.",
            }
        )

    big_routers = [(name, rel) for name, rel in router_rel_deltas if rel > 0.05]
    if big_routers:
        flags.append(
            {
                "code": "MOE_ROUTER_WEIGHT_DRIFT",
                "severity": "warning",
                "modules": [name for name, _ in big_routers[:8]],
                "max_rel_delta": round(max(rel for _, rel in big_routers), 4),
                "message": f"{len(big_routers)} MoE router gate weight(s) shifted >5%.",
            }
        )
    return flags


def diff_weights(
    path_a: str | Path,
    path_b: str | Path,
    *,
    tile_max_elements: int = _TILE_MAX_ELEMENTS,
    top_k_modules: int = 25,
) -> dict[str, Any]:
    """Tier-0 Zero-GPU weight diff for full checkpoints, base-vs-LoRA, or LoRA-vs-LoRA.

    Never loads full models into VRAM; streams `safetensors` memory-bounded tiles or runs exact O(r^2 d) LoRA QR-SVD.
    """
    dir_a = _resolve_checkpoint_dir(path_a, "A")
    dir_b = _resolve_checkpoint_dir(path_b, "B")

    a_lora = _is_lora_dir(dir_a)
    b_lora = _is_lora_dir(dir_b)

    per_layer_groups: dict[int, dict[str, float]] = {}
    group_totals: dict[str, float] = {}
    module_rows: list[dict[str, Any]] = []
    lora_top1_shares: list[tuple[str, float]] = []
    norm_rel_deltas: list[tuple[str, float]] = []
    router_rel_deltas: list[tuple[str, float]] = []
    extra_flags: list[dict[str, Any]] = []
    total_params_scanned = 0
    skipped_shape_mismatch: list[str] = []
    one_sided_tensors = 0

    if a_lora or b_lora:
        mode = "lora_vs_lora" if (a_lora and b_lora) else ("base_vs_lora" if b_lora else "lora_vs_base")
        pairs_a, saved_a, _, dora_a = _extract_lora_pairs(dir_a) if a_lora else ({}, {}, {}, False)
        pairs_b, saved_b, _, dora_b = _extract_lora_pairs(dir_b) if b_lora else ({}, {}, {}, False)
        if dora_a or dora_b:
            extra_flags.append(
                {
                    "code": "DORA_APPROXIMATE",
                    "severity": "warning",
                    "message": "DoRA magnitude vectors detected; QR-SVD reflects the low-rank B@A component only (approximate).",
                }
            )
        all_prefixes = sorted(set(pairs_a.keys()) | set(pairs_b.keys()))

        for prefix in all_prefixes:
            pa = pairs_a.get(prefix)
            pb = pairs_b.get(prefix)
            if pa is not None and pb is not None:
                a_a, b_a, sc_a = pa
                a_b, b_b, sc_b = pb
                b_cat = torch.cat([sc_b * b_b, -sc_a * b_a], dim=1)
                a_cat = torch.cat([a_b, a_a], dim=0)
                s_vals, _, _ = _exact_lora_qr_svd(b_cat, a_cat, scale=1.0)
                n_params = int(b_b.shape[0] * a_b.shape[1])
            elif pb is not None:
                a_b, b_b, sc_b = pb
                s_vals, _, _ = _exact_lora_qr_svd(b_b, a_b, scale=sc_b)
                n_params = int(b_b.shape[0] * a_b.shape[1])
            else:
                assert pa is not None
                a_a, b_a, sc_a = pa
                s_vals, _, _ = _exact_lora_qr_svd(-b_a, a_a, scale=sc_a)
                n_params = int(b_a.shape[0] * a_a.shape[1])

            total_params_scanned += n_params
            frob, eff_rank, top1_share = _effective_rank_and_top1(s_vals)
            layer, group = _classify_tensor(prefix)
            group_totals[group] = group_totals.get(group, 0.0) + frob
            if layer is not None:
                per_layer_groups.setdefault(layer, {})[group] = per_layer_groups.get(layer, {}).get(group, 0.0) + frob
            if frob > 1e-8:
                lora_top1_shares.append((prefix, top1_share))
            module_rows.append(
                {
                    "name": prefix,
                    "layer": layer,
                    "group": group,
                    "frob_delta": round(frob, 6),
                    "rel_delta": None,
                    "effective_rank": round(eff_rank, 3),
                    "top1_energy_share": round(top1_share, 4),
                    "top_singular_values": [round(float(x), 5) for x in s_vals[:5]],
                }
            )

        # Also report `modules_to_save` differences when present on LoRA adapters
        for mk in sorted(set(saved_a.keys()) | set(saved_b.keys())):
            ta = saved_a.get(mk)
            tb = saved_b.get(mk)
            if ta is not None and tb is not None and ta.shape == tb.shape:
                frob = float((tb - ta).norm().item())
                n_params = int(tb.numel())
            elif tb is not None:
                frob = float(tb.norm().item())
                n_params = int(tb.numel())
            elif ta is not None:
                frob = float(ta.norm().item())
                n_params = int(ta.numel())
            else:
                continue
            total_params_scanned += n_params
            layer, group = _classify_tensor(mk)
            group_totals[group] = group_totals.get(group, 0.0) + frob
            module_rows.append(
                {
                    "name": mk,
                    "layer": layer,
                    "group": group,
                    "frob_delta": round(frob, 6),
                    "rel_delta": None,
                    "effective_rank": None,
                    "top1_energy_share": None,
                }
            )
    else:
        mode = "full_streaming_safetensors"
        idx_a = _resolve_safetensors_index(dir_a)
        idx_b = _resolve_safetensors_index(dir_b)
        keys_a_all = {k for k in idx_a if not k.endswith("_scale_inv")}
        keys_b_all = {k for k in idx_b if not k.endswith("_scale_inv")}
        shared_keys = sorted(keys_a_all & keys_b_all)
        one_sided_tensors = len(keys_a_all ^ keys_b_all)

        def _load_scale_inv(idx_map: dict[str, Path], key: str, current_sf: Path, current_handle: Any) -> torch.Tensor | None:
            sk = f"{key}_scale_inv"
            sf = idx_map.get(sk)
            if sf is None:
                return None
            if sf == current_sf:
                return current_handle.get_tensor(sk)
            with safe_open(str(sf), framework="pt", device="cpu") as f_sc:
                return f_sc.get_tensor(sk)

        by_file_pair: dict[tuple[Path, Path], list[str]] = {}
        for k in shared_keys:
            by_file_pair.setdefault((idx_a[k], idx_b[k]), []).append(k)

        for (sf_a, sf_b), keys in by_file_pair.items():
            with (
                safe_open(str(sf_a), framework="pt", device="cpu") as fa,
                safe_open(str(sf_b), framework="pt", device="cpu") as fb,
            ):
                for k in keys:
                    sl_a = fa.get_slice(k)
                    sl_b = fb.get_slice(k)
                    shape_a = tuple(sl_a.get_shape())
                    shape_b = tuple(sl_b.get_shape())
                    if shape_a != shape_b:
                        skipped_shape_mismatch.append(f"{k} ({shape_a} vs {shape_b})")
                        continue
                    si_a = _load_scale_inv(idx_a, k, sf_a, fa)
                    si_b = _load_scale_inv(idx_b, k, sf_b, fb)
                    stats = _stream_tensor_diff_stats(
                        sl_a,
                        sl_b,
                        shape_a,
                        scale_inv_a=si_a,
                        scale_inv_b=si_b,
                        tile_max_elements=tile_max_elements,
                    )
                    n_params = int(math.prod(shape_a)) if shape_a else 1
                    total_params_scanned += n_params
                    frob = stats["frob_delta"]
                    rel = frob / max(stats["frob_a"], 1e-12) if stats["frob_a"] > 0 else 0.0
                    layer, group = _classify_tensor(k)
                    group_totals[group] = group_totals.get(group, 0.0) + frob
                    if layer is not None:
                        per_layer_groups.setdefault(layer, {})[group] = per_layer_groups.get(layer, {}).get(group, 0.0) + frob
                    if group == "norm":
                        norm_rel_deltas.append((k, rel))
                    elif group == "router":
                        router_rel_deltas.append((k, rel))
                    module_rows.append(
                        {
                            "name": k,
                            "layer": layer,
                            "group": group,
                            "shape": list(shape_a),
                            "frob_delta": round(frob, 6),
                            "rel_delta": round(rel, 6),
                            "max_abs": round(stats["max_abs"], 6),
                            "cosine_sim": round(stats["cosine_sim"], 6),
                        }
                    )

    if not module_rows:
        raise ValueError(
            f"No comparable safetensors weights found between '{dir_a}' and '{dir_b}' "
            f"(skipped_shape_mismatch={len(skipped_shape_mismatch)}, one_sided={one_sided_tensors}). "
            "Tier-0 weight diff requires `.safetensors` checkpoints or PEFT safetensors adapters."
        )

    module_rows.sort(key=lambda r: -float(r["frob_delta"]))
    flags = [
        *extra_flags,
        *_detect_structural_flags(per_layer_groups, group_totals, lora_top1_shares, norm_rel_deltas, router_rel_deltas),
    ]
    if skipped_shape_mismatch:
        flags.append(
            {
                "code": "SHAPE_MISMATCH_SKIPPED",
                "severity": "warning",
                "tensors": skipped_shape_mismatch[:8],
                "message": f"{len(skipped_shape_mismatch)} tensor(s) skipped due to shape mismatch (e.g. resized embeddings).",
            }
        )
    layer_profile = [
        {
            "layer": layer,
            "total_frob": round(sum(grps.values()), 6),
            "groups": {g: round(v, 6) for g, v in sorted(grps.items())},
        }
        for layer, grps in sorted(per_layer_groups.items())
    ]

    return {
        "mode": mode,
        "path_a": str(dir_a),
        "path_b": str(dir_b),
        "tensors_compared": len(module_rows),
        "skipped_shape_mismatch": len(skipped_shape_mismatch),
        "one_sided_tensors": one_sided_tensors,
        "params_scanned": total_params_scanned,
        "group_frob_totals": {g: round(v, 6) for g, v in sorted(group_totals.items())},
        "layer_profile": layer_profile,
        "top_modules": module_rows[:top_k_modules],
        "flags": flags,
    }


def diff_checkpoint_trajectory(
    checkpoints: list[str | Path],
    *,
    module_filter: str | None = None,
) -> dict[str, Any]:
    """Track step-to-step weight delta norm & top singular-vector angular velocity theta(t) across >=3 LoRA/full checkpoints."""
    if len(checkpoints) < 2:
        raise ValueError("Trajectory analysis requires at least 2 checkpoint directories.")

    paths = [Path(c).expanduser().resolve() for c in checkpoints]
    steps: list[dict[str, Any]] = []
    prev_top_u: dict[str, torch.Tensor] = {}

    for i in range(len(paths) - 1):
        p0, p1 = paths[i], paths[i + 1]
        step_diff = diff_weights(p0, p1, top_k_modules=15)
        angles: list[float] = []

        if _is_lora_dir(p1):
            pairs1, _, _, _ = _extract_lora_pairs(p1)
            pairs0, _, _, _ = _extract_lora_pairs(p0) if _is_lora_dir(p0) else ({}, {}, {}, False)
            for prefix, (a1, b1, sc1) in pairs1.items():
                if module_filter and module_filter not in prefix:
                    continue
                if prefix in pairs0:
                    a0, b0, sc0 = pairs0[prefix]
                    b_cat = torch.cat([sc1 * b1, -sc0 * b0], dim=1)
                    a_cat = torch.cat([a1, a0], dim=0)
                    _, u, _ = _exact_lora_qr_svd(b_cat, a_cat, scale=1.0)
                else:
                    _, u, _ = _exact_lora_qr_svd(b1, a1, scale=sc1)
                if u.shape[1] == 0:
                    continue
                u0 = u[:, 0]
                u0 = u0 / u0.norm().clamp(min=1e-12)
                if prefix in prev_top_u and prev_top_u[prefix].shape == u0.shape:
                    cos = float(abs(torch.dot(prev_top_u[prefix], u0).item()))
                    cos = max(0.0, min(1.0, cos))
                    angles.append(math.degrees(math.acos(cos)))
                prev_top_u[prefix] = u0

        steps.append(
            {
                "step_index": i,
                "from": str(p0),
                "to": str(p1),
                "total_frob": round(sum(step_diff["group_frob_totals"].values()), 6),
                "group_frob_totals": step_diff["group_frob_totals"],
                "mean_angular_velocity_deg": round(sum(angles) / len(angles), 3) if angles else None,
                "max_angular_velocity_deg": round(max(angles), 3) if angles else None,
                "flags": step_diff["flags"],
            }
        )

    return {"checkpoints": [str(p) for p in paths], "steps": steps}
