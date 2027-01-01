"""Architecture-agnostic PyTorch module discovery and activation tracing hooks."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_LAYER_LIST_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "layers"),
    ("language_model", "model", "layers"),
    ("language_model", "layers"),
    ("model", "decoder", "layers"),
    ("transformer", "h"),
    ("gpt_neox", "layers"),
    ("transformer", "blocks"),
    ("backbone", "layers"),
    ("rwkv", "blocks"),
    ("decoder", "layers"),
    ("layers",),
)

_FINAL_NORM_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "norm"),
    ("language_model", "model", "norm"),
    ("language_model", "norm"),
    ("model", "norm_f"),
    ("model", "embedding_norm"),
    ("model", "final_norm"),
    ("model", "final_layernorm"),
    ("model", "decoder", "final_layer_norm"),
    ("transformer", "ln_f"),
    ("transformer", "norm_f"),
    ("gpt_neox", "final_layer_norm"),
    ("backbone", "norm_f"),
    ("rwkv", "ln_out"),
    ("decoder", "final_layer_norm"),
    ("norm",),
    ("ln_f",),
)

_ATTN_ATTRS: tuple[str, ...] = (
    "self_attn",
    "attn",
    "attention",
    "self_attention",
    "mixer",
    "mamba",
    "temporal_block",
)
_MLP_ATTRS: tuple[str, ...] = (
    "mlp",
    "mlp_block",
    "feed_forward",
    "ffn",
    "block_sparse_moe",
    "moe",
)
_LINEAR_FP32_CHUNK_ROWS = 8192


def _get_nested_attr(root: Any, path: tuple[str, ...]) -> Any | None:
    cur = root
    for attr in path:
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def _unwrap_peft_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT wrappers to the underlying HuggingFace CausalLM module.

    The returned module still contains in-place LoRA layers, so hooks attached to
    its submodules fire with active adapters when calling the outer `model(...)`.
    """
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "peft_config") and hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            cur = cur.get_base_model()
            continue
        cls_name = type(cur).__name__
        if cls_name in {"LoraModel", "BaseTuner"} and hasattr(cur, "model"):
            cur = cur.model
            continue
        break
    return cur


def input_vocab_size(model: nn.Module) -> int | None:
    """Return the number of rows in the input embedding, or None when it cannot be found.

    This is the real limit for input token IDs. `config.vocab_size` can differ from it.
    """
    base = _unwrap_peft_model(model)
    getter = getattr(base, "get_input_embeddings", None)
    if not callable(getter):
        return None
    try:
        weight = getattr(getter(), "weight", None)
    except NotImplementedError:
        return None
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) and weight.ndim == 2 else None


def clamp_token_ids(model: nn.Module, tokenizer: Any, token_ids: list[int]) -> tuple[list[int], int]:
    """Replace token IDs that `model` has no embedding for, and count them.

    Without this, an ID that only the other model has (for example an added `<|im_end|>`) raises
    `IndexError` on CPU, and on CUDA it breaks the device context for the whole process.
    The substitute is the unknown token of `tokenizer`, else its end token, else ID 0.
    """
    limit = input_vocab_size(model)
    if limit is None or all(0 <= t < limit for t in token_ids):
        return list(token_ids), 0
    substitute = next(
        (
            t
            for t in (getattr(tokenizer, "unk_token_id", None), getattr(tokenizer, "eos_token_id", None))
            if isinstance(t, int) and 0 <= t < limit
        ),
        0,
    )
    clamped = [t if 0 <= t < limit else substitute for t in token_ids]
    return clamped, sum(1 for t in token_ids if not 0 <= t < limit)


def _discover_layers(base_model: nn.Module) -> list[nn.Module]:
    for path in _LAYER_LIST_PATHS:
        candidate = _get_nested_attr(base_model, path)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            return list(candidate)

    # Fallback: pick the longest ModuleList in the module tree
    best: list[nn.Module] = []
    for _, module in base_model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > len(best):
            best = list(module)
    if best:
        return best

    raise ValueError(f"Could not discover transformer layer list on model of type '{type(base_model).__name__}'.")


def _discover_final_norm(base_model: nn.Module) -> nn.Module | None:
    for path in _FINAL_NORM_PATHS:
        candidate = _get_nested_attr(base_model, path)
        if isinstance(candidate, nn.Module):
            return candidate
    return None


def _discover_lm_head(base_model: nn.Module) -> nn.Module:
    if hasattr(base_model, "get_output_embeddings") and callable(base_model.get_output_embeddings):
        out = base_model.get_output_embeddings()
        if isinstance(out, nn.Module):
            return out
    for attr in ("lm_head", "head", "embed_out", "output"):
        candidate = getattr(base_model, attr, None)
        if isinstance(candidate, nn.Module):
            return candidate
    raise ValueError(f"Could not discover output projection (`lm_head`) on model of type '{type(base_model).__name__}'.")


def _discover_submodule_with_name(layer: nn.Module, attrs: tuple[str, ...]) -> tuple[nn.Module | None, str | None]:
    for attr in attrs:
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            return sub, attr
    return None, None


def _discover_submodule(layer: nn.Module, attrs: tuple[str, ...]) -> nn.Module | None:
    mod, _ = _discover_submodule_with_name(layer, attrs)
    return mod


def _component_kind_from_attr(attr: str | None) -> str | None:
    if attr is None:
        return None
    if attr in {"mixer", "mamba"}:
        return "ssm"
    if attr == "temporal_block":
        return "recurrent"
    return "attn"


def _discover_project_out(base_model: nn.Module) -> nn.Module | None:
    """Discover optional post-norm hidden->vocab projection (e.g. OPT-350M `model.decoder.project_out`)."""
    for path in (("model", "decoder", "project_out"), ("decoder", "project_out"), ("project_out",)):
        cand = _get_nested_attr(base_model, path)
        if isinstance(cand, nn.Module):
            return cand
    return None


def _discover_post_sublayer_norms(layer: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Detect post-sublayer norms applied AFTER attn/mlp outputs (Gemma2/3, OLMo2).

    Note: on Llama/Qwen/Mistral/Granite, `post_attention_layernorm` is a PRE-MLP
    input norm and `post_feedforward_layernorm` does NOT exist. On Gemma2/3 and
    OLMo2, `post_feedforward_layernorm` (or `post_mlp_layernorm`) is present and
    BOTH `post_attention_layernorm` and `post_feedforward_layernorm` are applied
    directly to the sublayer outputs before residual addition.
    """
    post_ff = getattr(layer, "post_feedforward_layernorm", None) or getattr(layer, "post_mlp_layernorm", None)
    if isinstance(post_ff, nn.Module):
        post_attn = getattr(layer, "post_attention_layernorm", None)
        return (post_attn if isinstance(post_attn, nn.Module) else None), post_ff
    return None, None


def _discover_residual_multiplier(layer: nn.Module, config: Any | None) -> float:
    for candidate in (
        getattr(layer, "residual_multiplier", None),
        getattr(config, "residual_multiplier", None) if config is not None else None,
    ):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return float(candidate)
    return 1.0


def _module_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    for param in module.parameters():
        return param.device, param.dtype
    for buf in module.buffers():
        return buf.device, buf.dtype
    return torch.device("cpu"), torch.float32


class ModelAccessor:
    """Unified, architecture-agnostic accessor for transformer layers, norms, and lm_head."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.base_model = _unwrap_peft_model(model)
        self.layers: list[nn.Module] = _discover_layers(self.base_model)
        self.final_norm: nn.Module | None = _discover_final_norm(self.base_model)
        self.project_out: nn.Module | None = _discover_project_out(self.base_model)
        self.lm_head: nn.Module = _discover_lm_head(self.base_model)
        attn_pairs = [_discover_submodule_with_name(layer, _ATTN_ATTRS) for layer in self.layers]
        self.attn_modules: list[nn.Module | None] = [p[0] for p in attn_pairs]
        self.attn_component_kinds: list[str | None] = [_component_kind_from_attr(p[1]) for p in attn_pairs]
        self.mlp_modules: list[nn.Module | None] = [_discover_submodule(layer, _MLP_ATTRS) for layer in self.layers]
        post_norms = [_discover_post_sublayer_norms(layer) for layer in self.layers]
        self.attn_post_norms: list[nn.Module | None] = [p[0] for p in post_norms]
        self.mlp_post_norms: list[nn.Module | None] = [p[1] for p in post_norms]

        cfg = getattr(self.base_model, "config", None)
        self.residual_multipliers: list[float] = [_discover_residual_multiplier(layer, cfg) for layer in self.layers]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        dev, _ = _module_device_dtype(self.lm_head)
        return dev

    @property
    def input_device(self) -> torch.device:
        """Device where `input_ids` must live (embed_tokens, NOT lm_head, for multi-GPU device_map='auto')."""
        getter = getattr(self.base_model, "get_input_embeddings", None)
        if callable(getter):
            try:
                emb = getter()
                if isinstance(emb, nn.Module):
                    dev, _ = _module_device_dtype(emb)
                    if dev.type != "meta":
                        return dev
            except Exception:
                pass
        if self.layers:
            dev, _ = _module_device_dtype(self.layers[0])
            if dev.type != "meta":
                return dev
        return self.device

    @property
    def dtype(self) -> torch.dtype:
        _, dt = _module_device_dtype(self.lm_head)
        return dt

    @property
    def vocab_size(self) -> int:
        cfg = getattr(self.base_model, "config", None)
        if cfg is not None and getattr(cfg, "vocab_size", None) is not None:
            return int(cfg.vocab_size)
        weight = getattr(self.lm_head, "weight", None)
        if isinstance(weight, torch.Tensor):
            return int(weight.shape[0])
        raise ValueError("Unable to infer vocab_size from model.")

    @property
    def hidden_size(self) -> int:
        cfg = getattr(self.base_model, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            if cfg is not None and getattr(cfg, attr, None) is not None:
                return int(getattr(cfg, attr))
        weight = getattr(self.lm_head, "weight", None)
        if isinstance(weight, torch.Tensor):
            return int(weight.shape[1])
        raise ValueError("Unable to infer hidden_size from model.")


@dataclass
class PositionTrace:
    """Single-position activation trace detached onto float32 CPU tensors."""

    target_pos: int
    layer_residuals: list[torch.Tensor]
    attn_deltas: list[torch.Tensor | None]
    mlp_deltas: list[torch.Tensor | None]
    final_hidden: torch.Tensor
    pre_norm_final: torch.Tensor
    norm_scale: float
    final_logits: torch.Tensor
    norm_gain_vec: torch.Tensor | None = None
    norm_center_mean: bool = False
    embed_residual: torch.Tensor | None = None
    dla_residual_rel_error: float = 0.0
    lens_available: bool = True
    lens_unavailable_reason: str | None = None
    lens_last_layer_error: float = 0.0
    component_kinds: list[str | None] = None  # type: ignore[assignment]
    last_layer_logits: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.component_kinds is None:
            self.component_kinds = [None] * len(self.layer_residuals)

    def apply_frozen_final_norm(self, delta: torch.Tensor) -> torch.Tensor:
        """Apply the linearized final-norm Jacobian at `pre_norm_final` to an additive delta."""
        x = delta.float()
        if self.norm_center_mean:
            x = x - x.mean(dim=-1, keepdim=True)
        if self.norm_gain_vec is not None and self.norm_gain_vec.shape == x.shape:
            return x * self.norm_gain_vec
        return x * self.norm_scale


def _extract_hidden_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(output, dict):
        for key in ("last_hidden_state", "hidden_states"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    return None


def _slice_position_device(tensor: torch.Tensor, pos: int) -> torch.Tensor:
    if tensor.ndim == 3:
        vec = tensor[0, pos, :]
    elif tensor.ndim == 2:
        vec = tensor[pos, :]
    elif tensor.ndim == 1:
        vec = tensor
    else:
        vec = tensor.reshape(-1, tensor.shape[-1])[pos]
    return vec.detach().clone()


def _transfer_captured_to_cpu(
    slots: list[torch.Tensor | None],
) -> list[torch.Tensor | None]:
    """Transfer captured 1D device vectors to float32 CPU in one batched transfer per (device, dtype, shape)."""
    groups: dict[tuple[torch.device, torch.dtype, tuple[int, ...]], list[int]] = {}
    for i, t in enumerate(slots):
        if t is not None:
            key = (t.device, t.dtype, tuple(t.shape))
            groups.setdefault(key, []).append(i)

    out: list[torch.Tensor | None] = [None] * len(slots)
    for idxs in groups.values():
        if len(idxs) == 1:
            t = slots[idxs[0]]
            assert t is not None
            out[idxs[0]] = t.to(device="cpu", dtype=torch.float32)
        else:
            stacked = torch.stack([slots[i] for i in idxs], dim=0)  # type: ignore[arg-type]
            cpu_batch = stacked.to(device="cpu", dtype=torch.float32)
            for row, slot_idx in enumerate(idxs):
                out[slot_idx] = cpu_batch[row]
    return out


def _estimate_frozen_norm_params(
    final_norm: nn.Module | None,
    pre_norm: torch.Tensor,
    post_norm: torch.Tensor,
) -> tuple[float, torch.Tensor | None, bool]:
    """Compute scalar scale and per-channel frozen-denominator Jacobian for RMSNorm/LayerNorm."""
    pre = pre_norm.float()
    post = post_norm.float()
    scalar_scale = float(post.norm().item() / (pre.norm().item() + 1e-8))

    if final_norm is None:
        return 1.0, torch.ones_like(pre), False

    weight = getattr(final_norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.shape != pre.shape:
        return scalar_scale, None, False

    w = weight.detach().to(device="cpu", dtype=torch.float32)
    bias = getattr(final_norm, "bias", None)
    b = bias.detach().to(device="cpu", dtype=torch.float32) if isinstance(bias, torch.Tensor) else None
    eps = float(getattr(final_norm, "eps", getattr(final_norm, "variance_epsilon", 1e-6)))

    is_layernorm = isinstance(final_norm, nn.LayerNorm) or b is not None
    if is_layernorm:
        centered = pre - pre.mean()
        var = centered.pow(2).mean()
        inv_std = torch.rsqrt(var + eps)
        gain = w * inv_std
        approx = centered * gain + (b if b is not None else 0.0)
        if torch.allclose(approx, post, atol=1e-2, rtol=5e-2):
            return scalar_scale, gain, True
        return scalar_scale, None, False

    # RMSNorm (Llama, Qwen, Mistral, Gemma, etc.)
    inv_rms = torch.rsqrt(pre.pow(2).mean() + eps)
    gain_std = w * inv_rms
    if torch.allclose(pre * gain_std, post, atol=1e-2, rtol=5e-2):
        return scalar_scale, gain_std, False

    # Gemma-style RMSNorm uses (1 + weight)
    gain_gemma = (1.0 + w) * inv_rms
    if torch.allclose(pre * gain_gemma, post, atol=1e-2, rtol=5e-2):
        return scalar_scale, gain_gemma, False

    return scalar_scale, None, False


def _compute_residual_conservation_error(
    embed_residual: torch.Tensor | None,
    layer_residuals: list[torch.Tensor],
    attn_deltas: list[torch.Tensor | None],
    mlp_deltas: list[torch.Tensor | None],
) -> float:
    """Measure max relative error between `attn_delta + mlp_delta` and true `residual_delta`."""
    errors: list[float] = []
    for idx, res in enumerate(layer_residuals):
        prev = embed_residual if idx == 0 else layer_residuals[idx - 1]
        if prev is None:
            continue
        attn_d = attn_deltas[idx]
        mlp_d = mlp_deltas[idx]
        if attn_d is None and mlp_d is None:
            errors.append(1.0)
            continue
        delta_h = res.float() - prev.float()
        reconstructed = torch.zeros_like(delta_h)
        if attn_d is not None:
            reconstructed = reconstructed + attn_d.float()
        if mlp_d is not None:
            reconstructed = reconstructed + mlp_d.float()
        rel_err = float((reconstructed - delta_h).norm().item() / (delta_h.norm().item() + 1e-6))
        if not torch.isfinite(torch.tensor(rel_err)):
            rel_err = 1.0
        errors.append(rel_err)

    if not errors:
        return 1.0
    return max(errors)


def capture_position_trace(
    model: nn.Module,
    input_ids: torch.Tensor,
    target_pos: int,
    *,
    accessor: ModelAccessor | None = None,
) -> PositionTrace:
    """Run a single forward pass with hooks to capture activations at `target_pos`.

    All captured tensors are detached to float32 CPU immediately to avoid VRAM bloat,
    and every hook handle is guaranteed to be removed in a `finally:` block.
    """
    acc = accessor or ModelAccessor(model)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    seq_len = int(input_ids.shape[1])
    pos = target_pos if target_pos >= 0 else seq_len + target_pos
    if pos < 0 or pos >= seq_len:
        raise IndexError(f"target_pos={target_pos} (resolved {pos}) out of range for seq_len={seq_len}")

    num_layers = acc.num_layers
    embed_residual_box: list[torch.Tensor | None] = [None]
    layer_residuals: list[torch.Tensor | None] = [None] * num_layers
    attn_deltas: list[torch.Tensor | None] = [None] * num_layers
    mlp_deltas: list[torch.Tensor | None] = [None] * num_layers
    final_hidden_box: list[torch.Tensor | None] = [None]

    handles: list[Any] = []

    def _embed_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        t = _extract_hidden_tensor(args[0]) if args else None
        if t is None and kwargs:
            t = _extract_hidden_tensor(kwargs.get("hidden_states"))
        if t is not None:
            embed_residual_box[0] = _slice_position_device(t, pos)

    def _make_layer_hook(idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = _extract_hidden_tensor(out)
            if t is not None:
                layer_residuals[idx] = _slice_position_device(t, pos)

        return _hook

    def _make_sub_hook(store: list[torch.Tensor | None], idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = _extract_hidden_tensor(out)
            if t is not None:
                store[idx] = _slice_position_device(t, pos)

        return _hook

    def _final_norm_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        t = _extract_hidden_tensor(out)
        if t is not None:
            final_hidden_box[0] = _slice_position_device(t, pos)

    try:
        if acc.layers:
            handles.append(acc.layers[0].register_forward_pre_hook(_embed_pre_hook, with_kwargs=True))

        for idx, layer in enumerate(acc.layers):
            handles.append(layer.register_forward_hook(_make_layer_hook(idx)))
            attn_target = acc.attn_post_norms[idx] or acc.attn_modules[idx]
            if attn_target is not None:
                handles.append(attn_target.register_forward_hook(_make_sub_hook(attn_deltas, idx)))
            mlp_target = acc.mlp_post_norms[idx] or acc.mlp_modules[idx]
            if mlp_target is not None:
                handles.append(mlp_target.register_forward_hook(_make_sub_hook(mlp_deltas, idx)))

        if acc.final_norm is not None:
            handles.append(acc.final_norm.register_forward_hook(_final_norm_hook))

        dev = acc.input_device
        inp = input_ids.to(dev)
        with torch.no_grad():
            try:
                outputs = model(input_ids=inp, use_cache=False)
            except TypeError:
                outputs = model(input_ids=inp)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            final_logits_dev = _slice_position_device(logits, pos)
    finally:
        for h in handles:
            h.remove()

    # Single batched transfer to float32 CPU after hooks finish (avoids 3L+2 device syncs per forward)
    packed = [embed_residual_box[0], final_hidden_box[0], *layer_residuals, *attn_deltas, *mlp_deltas]
    cpu_packed = _transfer_captured_to_cpu(packed)
    embed_residual_cpu = cpu_packed[0]
    final_hidden_cpu = cpu_packed[1]
    off = 2
    layer_residuals_cpu = cpu_packed[off : off + num_layers]
    off += num_layers
    attn_deltas_cpu = cpu_packed[off : off + num_layers]
    off += num_layers
    mlp_deltas_cpu = cpu_packed[off : off + num_layers]
    final_logits = final_logits_dev.to(device="cpu", dtype=torch.float32)

    for idx in range(num_layers):
        scale = acc.residual_multipliers[idx]
        if scale != 1.0:
            if attn_deltas_cpu[idx] is not None:
                attn_deltas_cpu[idx] = attn_deltas_cpu[idx] * scale  # type: ignore[operator]
            if mlp_deltas_cpu[idx] is not None:
                mlp_deltas_cpu[idx] = mlp_deltas_cpu[idx] * scale  # type: ignore[operator]

    captured_residuals: list[torch.Tensor] = []
    for idx, r in enumerate(layer_residuals_cpu):
        if r is None:
            raise RuntimeError(f"Forward hook failed to capture residual stream at layer {idx}.")
        captured_residuals.append(r)

    pre_norm_final = captured_residuals[-1]
    final_hidden = final_hidden_cpu if final_hidden_cpu is not None else pre_norm_final.clone()
    norm_scale, norm_gain_vec, norm_center_mean = _estimate_frozen_norm_params(acc.final_norm, pre_norm_final, final_hidden)
    rel_err = _compute_residual_conservation_error(
        embed_residual_cpu,
        captured_residuals,
        attn_deltas_cpu,
        mlp_deltas_cpu,
    )

    # Self-verify last-layer logit lens against true final_logits
    lens_available = True
    lens_unavailable_reason: str | None = None
    lens_last_err = 0.0
    last_layer_logits: torch.Tensor | None = None
    if captured_residuals and torch.isfinite(final_logits).all():
        try:
            last_proj = project_to_vocab(acc, captured_residuals[-1])
            if last_proj.shape == final_logits.shape and torch.isfinite(last_proj).all():
                last_layer_logits = last_proj
                lens_last_err = float((last_proj - final_logits).abs().max().item())
                logit_range = float((final_logits.max() - final_logits.min()).item())
                tol = max(0.05, 0.02 * logit_range)
                if lens_last_err > tol:
                    lens_available = False
                    lens_unavailable_reason = (
                        f"Logit lens disabled: last-layer projection disagrees with true logits "
                        f"(max_err={lens_last_err:.3f} > tol={tol:.3f}, logit_range={logit_range:.2f})."
                    )
            else:
                lens_available = False
                lens_unavailable_reason = (
                    f"Logit lens disabled: projected shape {tuple(last_proj.shape)} does not match "
                    f"final logits shape {tuple(final_logits.shape)} or produced non-finite values."
                )
        except Exception as exc:
            lens_available = False
            lens_unavailable_reason = f"Logit lens disabled: projection failed ({type(exc).__name__}: {exc})."

    return PositionTrace(
        target_pos=pos,
        layer_residuals=captured_residuals,
        attn_deltas=attn_deltas_cpu,
        mlp_deltas=mlp_deltas_cpu,
        final_hidden=final_hidden,
        pre_norm_final=pre_norm_final,
        norm_scale=norm_scale,
        final_logits=final_logits,
        norm_gain_vec=norm_gain_vec,
        norm_center_mean=norm_center_mean,
        embed_residual=embed_residual_cpu,
        dla_residual_rel_error=rel_err,
        lens_available=lens_available,
        lens_unavailable_reason=lens_unavailable_reason,
        lens_last_layer_error=lens_last_err,
        component_kinds=list(acc.attn_component_kinds),
        last_layer_logits=last_layer_logits,
    )


def _apply_final_norm_fp32(final_norm: nn.Module, x_f32: torch.Tensor) -> torch.Tensor:
    """Apply `final_norm` in float32 using the real module's forward() without mutating weights.

    Avoids fragile class-name heuristics (e.g. Qwen3-Next / Qwen3.5 / Qwen4 RMSNorm uses `1 + w`
    instead of `w`, NemotronLayerNorm uses `1 + w`, etc.).
    """
    # Exact nn.LayerNorm fast path (standard PyTorch op, guaranteed identical)
    if type(final_norm) is nn.LayerNorm:
        weight = getattr(final_norm, "weight", None)
        bias = getattr(final_norm, "bias", None)
        w = weight.detach().to(device=x_f32.device, dtype=torch.float32) if isinstance(weight, torch.Tensor) else None
        b = bias.detach().to(device=x_f32.device, dtype=torch.float32) if isinstance(bias, torch.Tensor) else None
        return F.layer_norm(x_f32, final_norm.normalized_shape, w, b, float(final_norm.eps))

    # Execute a detached float32 clone of the exact norm module so every custom forward() is exact.
    # Skip deepcopy when Accelerate offload hooks (`_hf_hook`) are attached to avoid copying meta tensors.
    if not hasattr(final_norm, "_hf_hook"):
        try:
            norm_f32 = copy.deepcopy(final_norm).to(device=x_f32.device, dtype=torch.float32)
            norm_f32.eval()
            with torch.no_grad():
                out = norm_f32(x_f32)
                if isinstance(out, tuple):
                    out = out[0]
                return out.to(device=x_f32.device, dtype=torch.float32)
        except Exception:
            pass
    norm_dev, norm_dt = _module_device_dtype(final_norm)
    out = final_norm(x_f32.to(device=norm_dev, dtype=norm_dt))
    if isinstance(out, tuple):
        out = out[0]
    return out.to(device=x_f32.device, dtype=torch.float32)


def _is_plain_float_linear(module: nn.Module) -> bool:
    """True only for exact unquantized `nn.Linear` with fp16/bf16/fp32 non-meta weights.

    Prevents direct `weight` matmul from corrupting bitsandbytes (Linear4bit/8bit),
    TorchAO, FP8 (`weight_scale_inv`), or PEFT-wrapped `lm_head` layers.
    """
    if type(module) is not nn.Linear:
        return False
    if hasattr(module, "lora_A") or hasattr(module, "weight_scale_inv") or hasattr(module, "_hf_hook"):
        return False
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False
    if weight.device.type == "meta":
        return False
    return weight.dtype in {torch.float16, torch.bfloat16, torch.float32}


def _apply_lm_head_fp32(lm_head: nn.Module, x_f32: torch.Tensor, *, include_bias: bool) -> torch.Tensor:
    """Compute `lm_head(x)` in float32 using chunked matmul to avoid VRAM spikes on large vocabs."""
    if _is_plain_float_linear(lm_head):
        weight = lm_head.weight
        bias = lm_head.bias if include_bias else None
        dev = weight.device
        x_dev = x_f32.to(device=dev, dtype=torch.float32)
        vocab_size = int(weight.shape[0])
        if vocab_size <= _LINEAR_FP32_CHUNK_ROWS:
            w_f32 = weight.detach().to(dtype=torch.float32)
            b_f32 = bias.detach().to(dtype=torch.float32) if isinstance(bias, torch.Tensor) else None
            return F.linear(x_dev, w_f32, b_f32)

        chunks: list[torch.Tensor] = []
        for start in range(0, vocab_size, _LINEAR_FP32_CHUNK_ROWS):
            end = min(start + _LINEAR_FP32_CHUNK_ROWS, vocab_size)
            w_chunk = weight[start:end].detach().to(dtype=torch.float32)
            b_chunk = bias[start:end].detach().to(dtype=torch.float32) if isinstance(bias, torch.Tensor) else None
            chunks.append(F.linear(x_dev, w_chunk, b_chunk))
        return torch.cat(chunks, dim=-1)

    # Non-standard, quantized, or PEFT-wrapped lm_head fallback.
    # Only cast activations to the weight's dtype when it is a real float (fp16/bf16/fp32);
    # casting activations to int8/uint8 on a quantized lm_head zeroes them out!
    dev, dt = _module_device_dtype(lm_head)
    act_dt = dt if dt in {torch.float16, torch.bfloat16, torch.float32} else torch.float32
    x_in = x_f32.to(device=dev, dtype=act_dt)
    out = lm_head(x_in).to(dtype=torch.float32)
    if not include_bias and getattr(lm_head, "bias", None) is not None:
        zero_out = lm_head(torch.zeros_like(x_in)).to(dtype=torch.float32)
        out = out - zero_out
    return out


def _apply_logit_postprocess(
    accessor: ModelAccessor,
    logits: torch.Tensor,
    *,
    linear_only: bool = False,
) -> torch.Tensor:
    """Apply architecture-specific logit scaling and softcapping (Cohere, Granite, Gemma2/3)."""
    cfg = getattr(accessor.base_model, "config", None)

    logit_scale = getattr(accessor.base_model, "logit_scale", None)
    if logit_scale is None and cfg is not None:
        logit_scale = getattr(cfg, "logit_scale", None)
    if isinstance(logit_scale, (int, float)) and not isinstance(logit_scale, bool) and float(logit_scale) != 1.0:
        logits = logits * float(logit_scale)

    logits_scaling = getattr(cfg, "logits_scaling", None) if cfg is not None else None
    if (
        isinstance(logits_scaling, (int, float))
        and not isinstance(logits_scaling, bool)
        and float(logits_scaling) not in (0.0, 1.0)
    ):
        logits = logits / float(logits_scaling)

    if not linear_only and cfg is not None:
        softcap = getattr(cfg, "final_logit_softcapping", None) or getattr(cfg, "logits_soft_cap", None)
        if isinstance(softcap, (int, float)) and not isinstance(softcap, bool) and float(softcap) > 0.0:
            cap = float(softcap)
            logits = cap * torch.tanh(logits / cap)

    return logits


def project_to_vocab(accessor: ModelAccessor, hidden_vec: torch.Tensor) -> torch.Tensor:
    """Apply `final_norm`, optional `project_out`, `lm_head`, and logit scaling/softcapping in float32.

    Supports 1D `[H]` (returns `[V]`) or batched 2D `[L, H]` (returns `[L, V]`).
    """
    dev, _ = _module_device_dtype(accessor.lm_head)
    was_1d = hidden_vec.ndim == 1
    with torch.no_grad():
        x = hidden_vec.to(device=dev, dtype=torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        if accessor.final_norm is not None:
            x = _apply_final_norm_fp32(accessor.final_norm, x)
        if accessor.project_out is not None:
            x = _apply_lm_head_fp32(accessor.project_out, x, include_bias=True)
        logits = _apply_lm_head_fp32(accessor.lm_head, x, include_bias=True)
        logits = _apply_logit_postprocess(accessor, logits, linear_only=False)
        if was_1d:
            logits = logits.squeeze(0)
        return logits.detach().to(device="cpu", dtype=torch.float32)


def project_linear_delta_to_vocab(accessor: ModelAccessor, scaled_delta: torch.Tensor) -> torch.Tensor:
    """Project an already norm-scaled delta vector (or `[N, H]` batch) through optional `project_out` + `lm_head` in float32 without bias."""
    dev, _ = _module_device_dtype(accessor.lm_head)
    was_1d = scaled_delta.ndim == 1
    with torch.no_grad():
        x = scaled_delta.to(device=dev, dtype=torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        if accessor.project_out is not None:
            x = _apply_lm_head_fp32(accessor.project_out, x, include_bias=False)
        out = _apply_lm_head_fp32(accessor.lm_head, x, include_bias=False)
        out = _apply_logit_postprocess(accessor, out, linear_only=True)
        if was_1d:
            out = out.squeeze(0)
        return out.detach().to(device="cpu", dtype=torch.float32)


def project_linear_deltas_for_tokens(
    accessor: ModelAccessor,
    scaled_deltas: torch.Tensor,
    token_ids: list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Project `[N, H]` (or `[H]`) norm-scaled deltas onto only `token_ids` in float32 without bias.

    For plain `nn.Linear` `lm_head` modules, selects only the requested vocabulary rows instead of
    materializing the full `[N, V]` projection. Out-of-range token IDs return `0.0`.
    """
    dev, _ = _module_device_dtype(accessor.lm_head)
    was_1d = scaled_deltas.ndim == 1
    n_toks = len(token_ids)
    with torch.no_grad():
        x = scaled_deltas.to(device=dev, dtype=torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        n_rows = int(x.shape[0])
        if n_rows == 0 or n_toks == 0:
            empty = torch.zeros((n_rows, n_toks), dtype=torch.float32)
            return empty.squeeze(0) if was_1d else empty

        if accessor.project_out is not None:
            x = _apply_lm_head_fp32(accessor.project_out, x, include_bias=False)

        lm_head = accessor.lm_head
        if _is_plain_float_linear(lm_head):
            weight = lm_head.weight
            vocab_size = int(weight.shape[0])
            valid_positions = [i for i, tid in enumerate(token_ids) if 0 <= int(tid) < vocab_size]
            result = torch.zeros((n_rows, n_toks), dtype=torch.float32)
            if valid_positions:
                idx = torch.tensor([int(token_ids[i]) for i in valid_positions], dtype=torch.long, device=weight.device)
                w_rows = weight.index_select(0, idx).detach().to(dtype=torch.float32)
                proj = F.linear(x.to(device=weight.device, dtype=torch.float32), w_rows)
                proj = _apply_logit_postprocess(accessor, proj, linear_only=True).detach().to(device="cpu", dtype=torch.float32)
                for col_idx, out_pos in enumerate(valid_positions):
                    result[:, out_pos] = proj[:, col_idx]
            return result.squeeze(0) if was_1d else result

        full = _apply_lm_head_fp32(lm_head, x, include_bias=False)
        full = _apply_logit_postprocess(accessor, full, linear_only=True).detach().to(device="cpu", dtype=torch.float32)
        vocab_size = int(full.shape[-1])
        result = torch.zeros((n_rows, n_toks), dtype=torch.float32)
        for out_pos, tid in enumerate(token_ids):
            t_int = int(tid)
            if 0 <= t_int < vocab_size:
                result[:, out_pos] = full[:, t_int]
        return result.squeeze(0) if was_1d else result
