"""Zero-VRAM static inspection of local and Hugging Face Hub checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from difflens.schemas import CheckpointInspectInfo, ModelRef
from difflens.specs import TOKENIZER_FILES as _TOKENIZER_FILES
from difflens.specs import (
    extract_adapter_base,
    fingerprint_hub_model,
    fingerprint_local_checkpoint,
    read_weight_map_files,
    safe_path_exists,
    safe_path_is_dir,
    safe_path_is_file,
    safe_path_resolve,
)
from difflens.specs import read_json_if_exists as _read_json_if_exists
from difflens.specs import read_json_with_error as _read_json_with_error

_DEEPSPEED_RE = re.compile(r"^(bf16_|fp32_|fp16_)?zero_pp_rank_|^mp_rank_", re.IGNORECASE)
_FSDP_RE = re.compile(r"fsdp|^model_rank_\d+\.pt$|^optim_states", re.IGNORECASE)
_DOUBLE_BOS_TEMPLATE_TOKENS = (
    "<|begin_of_text|>",
    "<s>",
    "<bos>",
    "<|startoftext|>",
)
_BOS_JINJA_RE = re.compile(r"\{\{[^}]*\bbos_token\b[^}]*\}\}")
_DTYPE_BYTES_PER_PARAM: dict[str, float] = {
    "bf16": 2.2,
    "bfloat16": 2.2,
    "fp16": 2.2,
    "float16": 2.2,
    "fp32": 4.4,
    "float32": 4.4,
    "int8": 1.2,
    "8bit": 1.2,
    "int4": 0.7,
    "4bit": 0.7,
    "nf4": 0.7,
}
_NON_GATED_MLP_MODEL_TYPES = {
    "gpt2",
    "gpt_neo",
    "gptj",
    "opt",
    "bloom",
    "bert",
    "roberta",
    "electra",
    "t5",
}


def _read_hf_json(repo_id: str, filename: str, revision: str | None = None) -> dict[str, Any] | None:
    """Dispatch through `difflens.preflight._try_read_hf_cached_json` so tests can patch it."""
    pkg = sys.modules.get("difflens.preflight")
    fn = getattr(pkg, "_try_read_hf_cached_json", _try_read_hf_cached_json)
    return fn(repo_id, filename, revision)


@dataclass
class _LocalInspectExtras:
    corrupt_safetensors: list[tuple[str, str]] = field(default_factory=list)
    missing_shards: list[str] = field(default_factory=list)
    add_bos_token: bool | None = None
    chat_template_text: str | None = None
    bos_token_str: str | None = None
    eos_token_str: str | None = None
    pad_token_str: str | None = None
    hf_hub_cached: bool = False
    lora_bias: str | None = None
    adapter_base_revision: str | None = None
    path_is_file: bool = False
    has_valid_config: bool = False
    config_errors: list[tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Static checkpoint inspection helpers
# ---------------------------------------------------------------------------


def _try_read_hf_cached_json(
    repo_id: str,
    filename: str,
    revision: str | None = None,
) -> dict[str, Any] | None:
    """Read a JSON file from the local HuggingFace cache only (never hits the network)."""
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
    except Exception:
        return None
    if isinstance(cached, str):
        return _read_json_if_exists(Path(cached))
    return None


def _read_hf_cached_chat_template(repo_id: str, revision: str | None = None) -> tuple[str | None, bool]:
    """Read `chat_template.jinja` from the local HuggingFace cache only.

    Returns `(template, known)`. `known` is False when the cache cannot tell whether the repo has the file.
    """
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore[import-not-found]

        cached = try_to_load_from_cache(repo_id=repo_id, filename="chat_template.jinja", revision=revision)
    except Exception:
        return None, False
    if cached is None:
        return None, False
    if not isinstance(cached, str):
        return None, True  # The cache recorded that the repo does not have this file
    try:
        return Path(cached).read_text(encoding="utf-8"), True
    except OSError:
        return None, False


def _extract_token_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        content = val.get("content")
        return content if isinstance(content, str) else None
    return None


def _validate_safetensors_file(sf_path: Path) -> tuple[bool, str | None, dict[str, Any] | None, int]:
    """Validate safetensors 8-byte header length, JSON parse, and tensor data_offsets bounds.

    Returns (valid, error_message, header_dict, header_len).
    """
    try:
        file_size = sf_path.stat().st_size
    except OSError as exc:
        return False, f"cannot stat file: {exc}", None, 0

    if file_size < 8:
        return False, f"file too small ({file_size} bytes < 8-byte header length)", None, 0

    try:
        with sf_path.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            if hdr_len <= 0:
                return False, f"invalid safetensors header length ({hdr_len})", None, hdr_len
            if 8 + hdr_len > file_size:
                return (
                    False,
                    f"truncated header: header requires {8 + hdr_len} bytes but file is {file_size} bytes",
                    None,
                    hdr_len,
                )
            if hdr_len > 128 * 1024 * 1024:
                return False, f"safetensors header suspiciously large ({hdr_len} bytes)", None, hdr_len
            hdr_bytes = f.read(hdr_len)
    except OSError as exc:
        return False, f"read error: {exc}", None, 0

    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        return False, f"corrupt JSON header: {exc}", None, hdr_len

    if not isinstance(header, dict):
        return False, "safetensors header is not a JSON object", None, hdr_len

    data_start = 8 + hdr_len
    max_end = 0
    for tensor_name, meta in header.items():
        if tensor_name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            return False, f"tensor '{tensor_name}' missing data_offsets metadata", None, hdr_len
        offsets = meta["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(x, int) for x in offsets):
            return False, f"tensor '{tensor_name}' has invalid data_offsets {offsets!r}", None, hdr_len
        start_off, end_off = offsets
        if start_off < 0 or end_off < start_off:
            return False, f"tensor '{tensor_name}' has negative/inverted data_offsets {offsets!r}", None, hdr_len
        if end_off > max_end:
            max_end = end_off

    if data_start + max_end > file_size:
        return (
            False,
            f"truncated tensor payload: requires {data_start + max_end} bytes but file is {file_size} bytes",
            None,
            hdr_len,
        )

    return True, None, header, hdr_len


def _load_tensor_as_f32_cpu(
    sf_path: Path,
    tensor_name: str,
    meta: dict[str, Any],
    data_start: int,
) -> np.ndarray | None:
    """Load a single safetensors tensor onto CPU as float32 without needing PyTorch."""
    dtype_str = str(meta.get("dtype", "")).upper()
    offsets = meta.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        return None
    start_off, end_off = int(offsets[0]), int(offsets[1])
    nbytes = end_off - start_off
    if nbytes <= 0:
        return np.array([], dtype=np.float32)

    if dtype_str == "BF16":
        with sf_path.open("rb") as f:
            f.seek(data_start + start_off)
            raw = f.read(nbytes)
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32)

    try:
        from safetensors import safe_open

        with safe_open(str(sf_path), framework="numpy") as sf:
            arr = sf.get_tensor(tensor_name)
        return np.asarray(arr, dtype=np.float32).ravel()
    except Exception:
        dtype_map = {
            "F32": "<f4",
            "F16": "<f2",
            "F64": "<f8",
            "I32": "<i4",
            "I64": "<i8",
            "I16": "<i2",
            "I8": "<i1",
            "U8": "<u1",
        }
        np_dt = dtype_map.get(dtype_str)
        if np_dt is None:
            return None
        with sf_path.open("rb") as f:
            f.seek(data_start + start_off)
            raw = f.read(nbytes)
        return np.frombuffer(raw, dtype=np_dt).astype(np.float32)


def _inspect_lora_b_weights(
    sf_files: list[tuple[Path, dict[str, Any], int]],
) -> tuple[float | None, float | None, bool]:
    """Compute `(max_abs, l2_norm, has_non_finite)` across all `lora_B` tensors on CPU (zero VRAM)."""
    found = False
    has_non_finite = False
    max_abs = 0.0
    sum_sq = 0.0

    for sf_path, header, hdr_len in sf_files:
        data_start = 8 + hdr_len
        for tensor_name, meta in header.items():
            if tensor_name == "__metadata__" or not isinstance(meta, dict):
                continue
            if "lora_b" not in tensor_name.lower():
                continue
            arr = _load_tensor_as_f32_cpu(sf_path, tensor_name, meta, data_start)
            if arr is None:
                continue
            found = True
            if arr.size > 0:
                if not bool(np.all(np.isfinite(arr))):
                    has_non_finite = True
                    finite = arr[np.isfinite(arr)]
                    if finite.size > 0:
                        t_max = float(np.max(np.abs(finite)))
                        if t_max > max_abs:
                            max_abs = t_max
                        sum_sq += float(np.dot(finite.astype(np.float64), finite.astype(np.float64)))
                    continue
                t_max = float(np.max(np.abs(arr)))
                if t_max > max_abs:
                    max_abs = t_max
                sum_sq += float(np.dot(arr.astype(np.float64), arr.astype(np.float64)))

    if not found:
        return None, None, False
    safe_max = round(max_abs, 8) if math.isfinite(max_abs) else None
    safe_l2 = round(math.sqrt(sum_sq), 8) if math.isfinite(sum_sq) else None
    return safe_max, safe_l2, has_non_finite


def _estimate_params_and_vram(
    cfg: dict[str, Any] | None,
    dtype: str,
    weight_bytes: int = 0,
) -> tuple[float | None, float | None]:
    """Estimate parameter count (billions) and VRAM footprint (GB) from config.json and on-disk weight size.

    Accounts for MoE expert counts (`num_local_experts` / `n_routed_experts` / `num_experts`),
    explicit `head_dim`, and takes the conservative maximum against on-disk weight bytes so
    MoE models (e.g. Mixtral-8x7B, Qwen3-30B-A3B) are never severely underestimated.
    """
    bpp = _DTYPE_BYTES_PER_PARAM.get(dtype.lower(), 2.2)

    cfg_params_b: float | None = None
    cfg_vram_gb: float | None = None
    if cfg:
        num_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
        hidden = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        vocab = cfg.get("vocab_size") or 32000
        if isinstance(num_layers, int) and isinstance(hidden, int) and num_layers > 0 and hidden > 0:
            n_heads = cfg.get("num_attention_heads") or cfg.get("n_head")
            n_kv_heads = cfg.get("num_key_value_heads") or n_heads
            head_dim = cfg.get("head_dim")
            if isinstance(n_heads, int) and n_heads > 0:
                eff_head_dim = int(head_dim) if isinstance(head_dim, int) and head_dim > 0 else (hidden // n_heads)
                q_dim = n_heads * eff_head_dim
                kv_dim = (int(n_kv_heads) if isinstance(n_kv_heads, int) and n_kv_heads > 0 else n_heads) * eff_head_dim
                attn_per_layer = 2.0 * hidden * q_dim + 2.0 * hidden * kv_dim
            else:
                attn_per_layer = 4.0 * hidden * hidden

            model_type = str(cfg.get("model_type") or "").lower()
            mlp_mult = 2.0 if model_type in _NON_GATED_MLP_MODEL_TYPES else 3.0

            # Mixture-of-Experts accounting (Mixtral, Qwen MoE, DeepSeek, Jamba, etc.)
            num_experts = cfg.get("num_local_experts") or cfg.get("n_routed_experts") or cfg.get("num_experts") or 1
            num_experts = int(num_experts) if isinstance(num_experts, int) and num_experts > 1 else 1
            moe_inter = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * hidden)
            dense_inter = cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * hidden)
            if num_experts > 1:
                shared_inter = cfg.get("shared_expert_intermediate_size") or 0
                n_shared = cfg.get("n_shared_experts") or (1 if shared_inter else 0)
                expert_step = cfg.get("decoder_sparse_step") or cfg.get("expert_layer_period") or 1
                expert_step = int(expert_step) if isinstance(expert_step, int) and expert_step >= 1 else 1
                moe_layers = max(1, num_layers // expert_step)
                dense_layers = max(0, num_layers - moe_layers)
                moe_mlp = num_experts * mlp_mult * hidden * moe_inter + hidden * num_experts
                if shared_inter:
                    moe_mlp += int(n_shared) * mlp_mult * hidden * int(shared_inter)
                total_mlp = moe_layers * moe_mlp + dense_layers * (mlp_mult * hidden * dense_inter)
            else:
                total_mlp = num_layers * (mlp_mult * hidden * dense_inter)

            tie_emb = bool(cfg.get("tie_word_embeddings", False))
            embed_params = vocab * hidden if tie_emb else 2 * vocab * hidden
            total_params = num_layers * (attn_per_layer + 2 * hidden) + total_mlp + embed_params
            cfg_params_b = total_params / 1e9
            cfg_vram_gb = (total_params * bpp) / (1024**3) + (0.25 if cfg_params_b >= 0.05 else 0.05)

    disk_params_b: float | None = None
    disk_vram_gb: float | None = None
    if weight_bytes > 0:
        disk_gb = weight_bytes / (1024**3)
        disk_params_b = disk_gb / 2.0
        disk_vram_gb = disk_gb * (bpp / 2.0) + 0.1

    if cfg_vram_gb is not None and disk_vram_gb is not None:
        if disk_vram_gb > cfg_vram_gb * 1.15:
            return round(max(cfg_params_b or 0.0, disk_params_b or 0.0), 4), round(disk_vram_gb, 2)
        return round(cfg_params_b or 0.0, 4), round(cfg_vram_gb, 2)
    if cfg_vram_gb is not None:
        return round(cfg_params_b or 0.0, 4), round(cfg_vram_gb, 2)
    if disk_vram_gb is not None:
        return round(disk_params_b or 0.0, 4), round(disk_vram_gb, 2)
    return None, None


def _resolve_local_base_dir(ref: ModelRef, adapter_cfg: dict[str, Any] | None) -> Path | None:
    candidates: list[str] = []
    if ref.base_model:
        candidates.append(ref.base_model)
    if adapter_cfg and isinstance(adapter_cfg.get("base_model_name_or_path"), str):
        candidates.append(adapter_cfg["base_model_name_or_path"])

    for cand in candidates:
        p = Path(os.path.expanduser(cand))
        if safe_path_is_dir(p):
            return safe_path_resolve(p)
    return None


def _normalize_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, dict):
        out: list[str] = []
        for v in val.values():
            tok = _extract_token_str(v)
            if tok is not None:
                out.append(tok)
        return out
    if isinstance(val, list):
        out = []
        for x in val:
            tok = _extract_token_str(x)
            out.append(tok if tok is not None else str(x))
        return out
    return []


def _collect_added_tokens(
    tok_cfg: dict[str, Any] | None,
    special_map: dict[str, Any] | None,
    added_tokens_json: dict[str, Any] | None,
    tok_json: dict[str, Any] | None,
) -> list[str]:
    """Extract added/special tokens across both transformers 4.x and 5.x tokenizer files."""
    added_set: set[str] = set()
    if added_tokens_json:
        added_set.update(str(k) for k in added_tokens_json.keys())
    if tok_cfg:
        atd = tok_cfg.get("added_tokens_decoder")
        if isinstance(atd, dict):
            for entry in atd.values():
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    added_set.add(entry["content"])
        for t in _normalize_str_list(tok_cfg.get("additional_special_tokens")):
            added_set.add(t)
        for t in _normalize_str_list(tok_cfg.get("extra_special_tokens")):
            added_set.add(t)
    if special_map:
        for t in _normalize_str_list(special_map.get("additional_special_tokens")):
            added_set.add(t)
    if tok_json:
        raw_added = tok_json.get("added_tokens")
        if isinstance(raw_added, list):
            for entry in raw_added:
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    added_set.add(entry["content"])
    return sorted(added_set)


def _is_tokenizer_inspected(info: CheckpointInspectInfo) -> bool:
    if info.tokenizer_inspected is not None:
        return info.tokenizer_inspected
    return bool(info.added_tokens) or info.has_chat_template is not None


def _extract_model_config_fields(
    cfg: dict[str, Any] | None,
    gen_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract architecture, dimensions, vocab size, and special token IDs from config/generation_config."""
    fields: dict[str, Any] = {
        "architecture": None,
        "model_type": None,
        "num_hidden_layers": None,
        "hidden_size": None,
        "vocab_size": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
    }
    if cfg:
        archs = cfg.get("architectures")
        if isinstance(archs, list) and archs:
            fields["architecture"] = str(archs[0])
        elif isinstance(archs, str):
            fields["architecture"] = archs
        fields["model_type"] = str(cfg["model_type"]) if cfg.get("model_type") is not None else None
        raw_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
        if isinstance(raw_layers, int):
            fields["num_hidden_layers"] = raw_layers
        raw_hidden = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        if isinstance(raw_hidden, int):
            fields["hidden_size"] = raw_hidden
        raw_vocab = cfg.get("vocab_size")
        if isinstance(raw_vocab, int):
            fields["vocab_size"] = raw_vocab
        fields["bos_token_id"] = cfg.get("bos_token_id")
        fields["eos_token_id"] = cfg.get("eos_token_id")
        fields["pad_token_id"] = cfg.get("pad_token_id") if isinstance(cfg.get("pad_token_id"), int) else None

    if gen_cfg:
        if fields["bos_token_id"] is None:
            fields["bos_token_id"] = gen_cfg.get("bos_token_id")
        if fields["eos_token_id"] is None:
            fields["eos_token_id"] = gen_cfg.get("eos_token_id")
        if fields["pad_token_id"] is None and isinstance(gen_cfg.get("pad_token_id"), int):
            fields["pad_token_id"] = gen_cfg.get("pad_token_id")
    return fields


def _inspect_hf_hub_checkpoint(
    ref: ModelRef,
    dtype: str,
    extras: _LocalInspectExtras,
) -> tuple[CheckpointInspectInfo, _LocalInspectExtras]:
    """Inspect an HF Hub reference from the local HF cache only (zero network)."""
    fp = fingerprint_hub_model(ref.path, ref.revision)
    cfg = _read_hf_json(ref.path, "config.json", ref.revision)
    tok_cfg = _read_hf_json(ref.path, "tokenizer_config.json", ref.revision)
    special_map = _read_hf_json(ref.path, "special_tokens_map.json", ref.revision)
    added_tokens_json = _read_hf_json(ref.path, "added_tokens.json", ref.revision)
    tok_json = _read_hf_json(ref.path, "tokenizer.json", ref.revision)
    tokenizer_inspected = any(x is not None for x in (tok_cfg, special_map, added_tokens_json, tok_json))
    if tokenizer_inspected:
        extras.hf_hub_cached = True

    est_params_b: float | None = None
    est_vram_gb: float | None = None
    if cfg is not None:
        extras.hf_hub_cached = True
        est_params_b, est_vram_gb = _estimate_params_and_vram(cfg, dtype, weight_bytes=0)

    cfg_fields = _extract_model_config_fields(cfg)

    has_chat_template: bool | None = None
    chat_template_hash: str | None = None
    if tok_cfg is not None:
        extras.hf_hub_cached = True
        raw_ct = tok_cfg.get("chat_template")
        if raw_ct:
            ct_str = raw_ct if isinstance(raw_ct, str) else json.dumps(raw_ct, sort_keys=True)
            has_chat_template = True
            chat_template_hash = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
            extras.chat_template_text = ct_str
        else:
            jinja, jinja_known = _read_hf_cached_chat_template(ref.path, ref.revision)
            if jinja and jinja.strip():
                has_chat_template = True
                chat_template_hash = hashlib.sha256(jinja.encode("utf-8")).hexdigest()[:16]
                extras.chat_template_text = jinja
            elif jinja_known:
                has_chat_template = False
        if "add_bos_token" in tok_cfg and isinstance(tok_cfg["add_bos_token"], bool):
            extras.add_bos_token = tok_cfg["add_bos_token"]
        extras.bos_token_str = _extract_token_str(tok_cfg.get("bos_token"))
        extras.eos_token_str = _extract_token_str(tok_cfg.get("eos_token"))
        extras.pad_token_str = _extract_token_str(tok_cfg.get("pad_token"))

    added_tokens_hub = _collect_added_tokens(tok_cfg, special_map, added_tokens_json, tok_json)

    return (
        CheckpointInspectInfo(
            ref=ref,
            exists=True,
            format="hf_hub",
            estimated_params_b=est_params_b,
            estimated_vram_gb=est_vram_gb,
            has_chat_template=has_chat_template,
            chat_template_hash=chat_template_hash,
            added_tokens=added_tokens_hub,
            tokenizer_inspected=tokenizer_inspected,
            base_model_name_or_path=ref.base_model,
            fingerprint=fp,
            **cfg_fields,
        ),
        extras,
    )


def _detect_local_format_and_validate_weights(
    p: Path,
    extras: _LocalInspectExtras,
) -> tuple[str, bool, list[Path], list[tuple[Path, dict[str, Any], int]]]:
    """Classify checkpoint directory format and validate safetensors headers and shard indices."""
    p_is_dir = safe_path_is_dir(p)
    try:
        entries = list(p.iterdir()) if p_is_dir else [p]
    except (OSError, ValueError):
        entries = []
    entry_names = [e.name for e in entries]
    file_entries = [e for e in entries if safe_path_is_file(e)]

    is_lora = p_is_dir and safe_path_is_file(p / "adapter_config.json")
    has_deepspeed = any(_DEEPSPEED_RE.search(name) for name in entry_names)
    has_fsdp = any(_FSDP_RE.search(name) for name in entry_names)
    sf_paths = sorted(e for e in file_entries if e.suffix == ".safetensors")
    has_safetensors = bool(sf_paths) or (p_is_dir and safe_path_is_file(p / "model.safetensors.index.json"))
    has_pytorch = any(e.suffix == ".bin" for e in file_entries) or (
        p_is_dir and safe_path_is_file(p / "pytorch_model.bin.index.json")
    )

    if is_lora:
        fmt = "lora_adapter"
    elif has_safetensors:
        fmt = "hf_safetensors"
    elif has_pytorch:
        fmt = "hf_pytorch"
    elif has_deepspeed:
        fmt = "deepspeed_unmerged"
    elif has_fsdp:
        fmt = "fsdp_unmerged"
    else:
        fmt = "unknown"

    valid_sf_headers: list[tuple[Path, dict[str, Any], int]] = []
    for sf_path in sf_paths:
        ok, err, header, hdr_len = _validate_safetensors_file(sf_path)
        if not ok:
            extras.corrupt_safetensors.append((sf_path.name, err or "invalid safetensors file"))
        elif header is not None:
            valid_sf_headers.append((sf_path, header, hdr_len))

    if p.is_dir():
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            referenced = read_weight_map_files(p / idx_name)
            if referenced:
                for shard_name in referenced:
                    if not (p / shard_name).is_file():
                        extras.missing_shards.append(shard_name)

    return fmt, is_lora, file_entries, valid_sf_headers


def _inspect_local_tokenizer_and_template(
    p: Path,
    *,
    is_lora: bool,
    local_base_dir: Path | None,
    ref: ModelRef,
    adapter_cfg: dict[str, Any] | None,
    extras: _LocalInspectExtras,
) -> tuple[bool, bool | None, str | None, list[str]]:
    """Inspect tokenizer files, chat template, special tokens, and added tokens for a local checkpoint."""
    tok_dir = p if p.is_dir() else p.parent
    has_own_tokenizer = not is_lora or any((p / name).is_file() for name in _TOKENIZER_FILES)
    tok_cfg: dict[str, Any] | None = None
    special_map: dict[str, Any] | None = None
    added_tokens_json: dict[str, Any] | None = None
    tok_json: dict[str, Any] | None = None
    template_dir: Path | None = tok_dir
    hub_template: str | None = None
    template_known = True

    if has_own_tokenizer:
        tok_cfg = _read_json_if_exists(tok_dir / "tokenizer_config.json")
        special_map = _read_json_if_exists(tok_dir / "special_tokens_map.json")
        added_tokens_json = _read_json_if_exists(tok_dir / "added_tokens.json")
        tok_json = _read_json_if_exists(tok_dir / "tokenizer.json")
    else:
        template_dir = local_base_dir
        if local_base_dir is not None:
            tok_cfg = _read_json_if_exists(local_base_dir / "tokenizer_config.json")
            special_map = _read_json_if_exists(local_base_dir / "special_tokens_map.json")
            added_tokens_json = _read_json_if_exists(local_base_dir / "added_tokens.json")
            tok_json = _read_json_if_exists(local_base_dir / "tokenizer.json")
        else:
            hub_base, base_revision = extract_adapter_base(adapter_cfg, explicit_base=ref.base_model)
            if isinstance(hub_base, str) and "/" in hub_base:
                tok_cfg = _read_hf_json(hub_base, "tokenizer_config.json", base_revision)
                special_map = _read_hf_json(hub_base, "special_tokens_map.json", base_revision)
                added_tokens_json = _read_hf_json(hub_base, "added_tokens.json", base_revision)
                tok_json = _read_hf_json(hub_base, "tokenizer.json", base_revision)
                hub_template, template_known = _read_hf_cached_chat_template(hub_base, base_revision)

    tokenizer_inspected = any(x is not None for x in (tok_cfg, special_map, added_tokens_json, tok_json))

    has_chat_template: bool | None = None
    chat_template_hash: str | None = None
    if tok_cfg is not None:
        raw_ct = tok_cfg.get("chat_template")
        if raw_ct:
            ct_str = raw_ct if isinstance(raw_ct, str) else json.dumps(raw_ct, sort_keys=True)
            has_chat_template = True
            chat_template_hash = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
            extras.chat_template_text = ct_str
        elif template_known:
            has_chat_template = False

        if "add_bos_token" in tok_cfg and isinstance(tok_cfg["add_bos_token"], bool):
            extras.add_bos_token = tok_cfg["add_bos_token"]
        extras.bos_token_str = _extract_token_str(tok_cfg.get("bos_token"))
        extras.eos_token_str = _extract_token_str(tok_cfg.get("eos_token"))
        extras.pad_token_str = _extract_token_str(tok_cfg.get("pad_token"))

    if special_map is not None:
        extras.bos_token_str = extras.bos_token_str or _extract_token_str(special_map.get("bos_token"))
        extras.eos_token_str = extras.eos_token_str or _extract_token_str(special_map.get("eos_token"))
        extras.pad_token_str = extras.pad_token_str or _extract_token_str(special_map.get("pad_token"))

    if not has_chat_template:
        jinja_path = template_dir / "chat_template.jinja" if template_dir is not None else None
        ct_str = hub_template or ""
        if jinja_path is not None and jinja_path.is_file():
            ct_str = jinja_path.read_text(encoding="utf-8")
        if ct_str.strip():
            has_chat_template = True
            chat_template_hash = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
            extras.chat_template_text = ct_str

    added_tokens_list = _collect_added_tokens(tok_cfg, special_map, added_tokens_json, tok_json)
    return tokenizer_inspected, has_chat_template, chat_template_hash, added_tokens_list


def _extract_lora_fields(
    ref: ModelRef,
    adapter_cfg: dict[str, Any] | None,
    valid_sf_headers: list[tuple[Path, dict[str, Any], int]],
    extras: _LocalInspectExtras,
) -> dict[str, Any]:
    """Extract LoRA metadata and inspect lora_B norms without GPU allocation."""
    fields: dict[str, Any] = {
        "base_model_name_or_path": ref.base_model,
        "lora_r": None,
        "lora_alpha": None,
        "lora_target_modules": [],
        "lora_modules_to_save": [],
        "lora_b_max_abs": None,
        "lora_b_l2_norm": None,
    }
    if not adapter_cfg:
        return fields

    base_model, extras.adapter_base_revision = extract_adapter_base(adapter_cfg, explicit_base=ref.base_model)
    fields["base_model_name_or_path"] = base_model
    if adapter_cfg.get("r") is not None:
        try:
            fields["lora_r"] = int(adapter_cfg["r"])
        except (TypeError, ValueError):
            pass
    if adapter_cfg.get("lora_alpha") is not None:
        try:
            fields["lora_alpha"] = float(adapter_cfg["lora_alpha"])
        except (TypeError, ValueError):
            pass
    fields["lora_target_modules"] = _normalize_str_list(adapter_cfg.get("target_modules"))
    fields["lora_modules_to_save"] = _normalize_str_list(adapter_cfg.get("modules_to_save"))
    raw_bias = adapter_cfg.get("bias")
    extras.lora_bias = str(raw_bias).strip().lower() if raw_bias is not None else "none"
    if valid_sf_headers:
        lora_b_max_abs, lora_b_l2_norm, has_non_finite_lora = _inspect_lora_b_weights(valid_sf_headers)
        fields["lora_b_max_abs"] = lora_b_max_abs
        fields["lora_b_l2_norm"] = lora_b_l2_norm
        if has_non_finite_lora:
            extras.corrupt_safetensors.append(("adapter_model.safetensors", "LoRA adapter contains NaN/Inf weights"))
    return fields


def _inspect_local_checkpoint_detailed(
    ref: ModelRef,
    dtype: str = "bf16",
) -> tuple[CheckpointInspectInfo, _LocalInspectExtras]:
    extras = _LocalInspectExtras()

    if ref.kind == "hf_hub":
        return _inspect_hf_hub_checkpoint(ref, dtype, extras)

    p = Path(os.path.expanduser(ref.path))
    if not safe_path_exists(p):
        return (
            CheckpointInspectInfo(
                ref=ref,
                exists=False,
                format="unknown",
                fingerprint=fingerprint_local_checkpoint(p),
            ),
            extras,
        )

    if safe_path_is_file(p):
        extras.path_is_file = True
        return (
            CheckpointInspectInfo(
                ref=ref,
                exists=True,
                format="unknown",
                fingerprint=fingerprint_local_checkpoint(p),
            ),
            extras,
        )

    fmt, is_lora, file_entries, valid_sf_headers = _detect_local_format_and_validate_weights(p, extras)

    adapter_cfg: dict[str, Any] | None = None
    if is_lora:
        adapter_cfg, adapter_err = _read_json_with_error(p / "adapter_config.json")
        if adapter_err is not None:
            extras.config_errors.append(("adapter_config.json", adapter_err))
    local_base_dir = _resolve_local_base_dir(ref, adapter_cfg) if is_lora else None

    cfg: dict[str, Any] | None = None
    if p.is_dir():
        cfg, cfg_err = _read_json_with_error(p / "config.json")
        if cfg_err is not None:
            extras.config_errors.append(("config.json", cfg_err))
        elif cfg is not None:
            extras.has_valid_config = True
    if cfg is None and local_base_dir is not None:
        cfg = _read_json_if_exists(local_base_dir / "config.json")
    if cfg is None and is_lora:
        base_candidate, _ = extract_adapter_base(adapter_cfg, explicit_base=ref.base_model)
        if (
            isinstance(base_candidate, str)
            and "/" in base_candidate
            and not safe_path_exists(Path(os.path.expanduser(base_candidate)))
        ):
            cfg = _read_hf_json(base_candidate, "config.json")

    gen_cfg = _read_json_if_exists(p / "generation_config.json") if p.is_dir() else None
    if gen_cfg is None and local_base_dir is not None:
        gen_cfg = _read_json_if_exists(local_base_dir / "generation_config.json")

    tokenizer_inspected, has_chat_template, chat_template_hash, added_tokens_list = _inspect_local_tokenizer_and_template(
        p,
        is_lora=is_lora,
        local_base_dir=local_base_dir,
        ref=ref,
        adapter_cfg=adapter_cfg,
        extras=extras,
    )
    cfg_fields = _extract_model_config_fields(cfg, gen_cfg)
    weight_bytes = 0 if is_lora else sum(e.stat().st_size for e in file_entries if e.suffix in {".safetensors", ".bin"})
    est_params_b, est_vram_gb = _estimate_params_and_vram(cfg, dtype, weight_bytes=weight_bytes)
    lora_fields = _extract_lora_fields(ref, adapter_cfg, valid_sf_headers, extras)

    info = CheckpointInspectInfo(
        ref=ref,
        exists=True,
        format=fmt,  # type: ignore[arg-type]
        estimated_params_b=est_params_b,
        estimated_vram_gb=est_vram_gb,
        has_chat_template=has_chat_template,
        chat_template_hash=chat_template_hash,
        added_tokens=added_tokens_list,
        tokenizer_inspected=tokenizer_inspected,
        lora_bias=extras.lora_bias,
        adapter_base_revision=extras.adapter_base_revision,
        fingerprint=fingerprint_local_checkpoint(p, base_model=lora_fields["base_model_name_or_path"]),
        **cfg_fields,
        **lora_fields,
    )
    return info, extras


def inspect_local_checkpoint(ref: ModelRef, dtype: str = "bf16") -> CheckpointInspectInfo:
    """Zero-VRAM static inspection of a local (or HF Hub) checkpoint."""
    info, _ = _inspect_local_checkpoint_detailed(ref, dtype=dtype)
    return info


def _extract_attached_integrity_issues(
    info: CheckpointInspectInfo,
    extras: _LocalInspectExtras,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Collect corruption and missing-shard issues from both local extras and remote probe metadata."""
    corrupt: list[tuple[str, str]] = list(extras.corrupt_safetensors)
    missing: list[str] = list(extras.missing_shards)

    attached_corrupt = getattr(info, "corruption_errors", None)
    if isinstance(attached_corrupt, (list, tuple)):
        for item in attached_corrupt:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pair = (str(item[0]), str(item[1]))
            elif isinstance(item, dict):
                pair = (
                    str(item.get("file", "checkpoint")),
                    str(item.get("reason", item.get("error", str(item)))),
                )
            else:
                pair = ("checkpoint", str(item))
            if pair not in corrupt:
                corrupt.append(pair)

    attached_missing = getattr(info, "missing_shards", None)
    if isinstance(attached_missing, (list, tuple)):
        for shard in attached_missing:
            s = str(shard)
            if s not in missing:
                missing.append(s)

    return corrupt, missing


def _normalize_token_id_set(val: int | list[int] | None) -> list[int] | None:
    if val is None:
        return None
    if isinstance(val, list):
        return sorted({int(x) for x in val})
    return [int(val)]


def _has_double_bos_hazard(extras: _LocalInspectExtras) -> bool:
    if extras.add_bos_token is not True or not extras.chat_template_text:
        return False
    ct = extras.chat_template_text
    if _BOS_JINJA_RE.search(ct):
        return True
    for tok in _DOUBLE_BOS_TEMPLATE_TOKENS:
        if tok in ct:
            return True
    if extras.bos_token_str and extras.bos_token_str in ct:
        return True
    return False
