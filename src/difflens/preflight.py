"""Pillar 1: Zero-VRAM static checkpoint preflight, GPU detection, and execution planning."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from difflens.schemas import (
    CheckpointInspectInfo,
    ExecutionPlan,
    GpuInfo,
    ModelRef,
    PreflightFinding,
    PreflightReport,
    RemedyOption,
    StructuredError,
    compute_usable_vram_gb,
)
from difflens.specs import (
    absolute_if_local_dir,
    compare_model_identities,
    fingerprint_hub_model,
    fingerprint_local_checkpoint,
    parse_model_ref,
    safe_path_exists,
    safe_path_is_dir,
    safe_path_is_file,
    safe_path_resolve,
    validate_same_host,
)

_DEEPSPEED_RE = re.compile(r"^(bf16_|fp32_|fp16_)?zero_pp_rank_|^mp_rank_", re.IGNORECASE)
_FSDP_RE = re.compile(r"fsdp|^model_rank_\d+\.pt$|^optim_states", re.IGNORECASE)
_LOCAL_DIR_PREFIXES = frozenset(
    {
        "runs",
        "checkpoints",
        "ckpt",
        "models",
        "outputs",
        "tmp",
        "data",
        "weights",
        "lora",
    }
)
# Must match `_TOKENIZER_FILES` in engine/loader.py: these decide which tokenizer a LoRA adapter loads.
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "spiece.model",
)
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
# GPU detection
# ---------------------------------------------------------------------------


def _detect_cuda_via_torch() -> list[GpuInfo] | None:
    if sys.platform == "darwin":
        return []
    if "torch" not in sys.modules and not (
        shutil.which("nvidia-smi")
        or shutil.which("rocm-smi")
        or Path("/dev/kfd").exists()
        or Path("/dev/nvidiactl").exists()
    ):
        return []
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        if not torch.cuda.is_available():
            return []
        gpus: list[GpuInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            try:
                free_b, total_b = torch.cuda.mem_get_info(idx)
            except Exception:
                total_b = int(getattr(props, "total_memory", 0))
                free_b = total_b
            total_gb = round(total_b / (1024**3), 2)
            free_gb = round(free_b / (1024**3), 2)
            used_gb = round(max(0.0, total_gb - free_gb), 2)
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=str(getattr(props, "name", f"CUDA GPU {idx}")),
                    total_vram_gb=total_gb,
                    free_vram_gb=free_gb,
                    used_vram_gb=used_gb,
                    usable_vram_gb=compute_usable_vram_gb(free_gb),
                    backend="cuda",
                )
            )
        return gpus
    except Exception:
        return None


def _detect_cuda_via_nvidia_smi() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: list[GpuInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            idx = int(parts[0])
            name = parts[1]
            total_gb = round(float(parts[2]) / 1024.0, 2)
            free_gb = round(float(parts[3]) / 1024.0, 2)
            used_gb = round(float(parts[4]) / 1024.0, 2)
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=name,
                    total_vram_gb=total_gb,
                    free_vram_gb=free_gb,
                    used_vram_gb=used_gb,
                    usable_vram_gb=compute_usable_vram_gb(free_gb),
                    backend="cuda",
                )
            )
        return gpus
    except Exception:
        return []


def _estimate_macos_unified_memory_gb() -> tuple[float, float]:
    """Estimate (total_budget_gb, free_budget_gb) for Apple Silicon MPS."""
    total_ram_bytes = 0
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            total_ram_bytes = int(proc.stdout.strip())
    except Exception:
        pass

    if total_ram_bytes <= 0:
        try:
            total_ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            total_ram_bytes = 16 * (1024**3)

    total_ram_gb = total_ram_bytes / (1024**3)
    # macOS Metal/MPS recommended working set is typically ~75% of unified memory.
    mps_total_gb = round(total_ram_gb * 0.75, 2)

    free_ram_gb: float | None = None
    try:
        proc = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            page_size = 16384
            first_line = proc.stdout.splitlines()[0]
            m_ps = re.search(r"page size of (\d+) bytes", first_line)
            if m_ps:
                page_size = int(m_ps.group(1))
            counts: dict[str, int] = {}
            for ln in proc.stdout.splitlines()[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    digits = v.strip().rstrip(".")
                    if digits.isdigit():
                        counts[k.strip()] = int(digits)
            avail_pages = (
                counts.get("Pages free", 0)
                + counts.get("Pages inactive", 0)
                + counts.get("Pages speculative", 0)
                + counts.get("Pages purgeable", 0)
            )
            free_ram_gb = (avail_pages * page_size) / (1024**3)
    except Exception:
        pass

    if free_ram_gb is None:
        mps_free_gb = round(mps_total_gb * 0.75, 2)
    else:
        mps_free_gb = round(min(mps_total_gb, max(0.0, free_ram_gb)), 2)

    return mps_total_gb, mps_free_gb


def _detect_mps_via_torch() -> list[GpuInfo]:
    if sys.platform != "darwin":
        return []

    torch = sys.modules.get("torch")
    if torch is None:
        # Avoid importing 500MB of PyTorch (1.3s+) just to report Apple Silicon MPS on startup or preflight.
        if platform.machine().lower() != "arm64" or importlib.util.find_spec("torch") is None:
            return []
        total_gb, vm_free_gb = _estimate_macos_unified_memory_gb()
        avail_gb = vm_free_gb
        try:
            import psutil

            ps_avail = float(psutil.virtual_memory().available) / (1024**3)
            avail_gb = max(vm_free_gb, ps_avail)
        except Exception:
            pass
        free_gb = round(min(total_gb, max(avail_gb, min(total_gb * 0.25, avail_gb + 1.5))), 2)
        used_gb = round(max(0.0, total_gb - free_gb), 2)
        return [
            GpuInfo(
                index=0,
                name="Apple Silicon (MPS)",
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="mps",
            )
        ]

    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return []
        total_gb, vm_free_gb = _estimate_macos_unified_memory_gb()
        # Use Metal's recommended working set for total_gb, while keeping free_gb grounded
        # in actual OS available/reclaimable memory (capped at rec_gb - current_allocated).
        rec_fn = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        alloc_fn = getattr(getattr(torch, "mps", None), "current_allocated_memory", None)
        avail_gb = vm_free_gb
        try:
            import psutil

            ps_avail = float(psutil.virtual_memory().available) / (1024**3)
            avail_gb = max(vm_free_gb, ps_avail)
        except Exception:
            pass
        if callable(rec_fn):
            try:
                rec_gb = round(float(rec_fn()) / (1024**3), 2)
                alloc_gb = round(float(alloc_fn()) / (1024**3), 2) if callable(alloc_fn) else 0.0
                if rec_gb > 0:
                    total_gb = rec_gb
                    headroom = max(0.0, rec_gb - alloc_gb)
                    # On macOS unified memory, allow modest reclaimable file-cache headroom
                    # without fabricating memory when OS availability is genuinely tight.
                    free_gb = round(min(headroom, max(avail_gb, min(headroom * 0.25, avail_gb + 1.5))), 2)
                else:
                    free_gb = round(min(total_gb, avail_gb), 2)
            except Exception:
                free_gb = round(min(total_gb, avail_gb), 2)
        else:
            free_gb = round(min(total_gb, avail_gb), 2)
        used_gb = round(max(0.0, total_gb - free_gb), 2)
        return [
            GpuInfo(
                index=0,
                name="Apple Silicon (MPS)",
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="mps",
            )
        ]
    except Exception:
        return []


def detect_local_gpus() -> list[GpuInfo]:
    """Detect local CUDA GPUs (nvidia-smi or torch.cuda), Apple Silicon MPS, or CPU ([])."""
    if sys.platform != "darwin" and "torch" not in sys.modules:
        cuda_smi = _detect_cuda_via_nvidia_smi()
        if cuda_smi:
            return cuda_smi

    cuda_torch = _detect_cuda_via_torch()
    if cuda_torch:
        return cuda_torch

    cuda_smi = _detect_cuda_via_nvidia_smi()
    if cuda_smi:
        return cuda_smi

    mps_gpus = _detect_mps_via_torch()
    if mps_gpus:
        return mps_gpus

    return []


# ---------------------------------------------------------------------------
# Static checkpoint inspection helpers
# ---------------------------------------------------------------------------


def _read_json_with_error(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not safe_path_is_file(path):
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    except (OSError, UnicodeDecodeError) as exc:
        return None, str(exc)
    if not isinstance(data, dict):
        return None, "expected a JSON object"
    return data, None


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    data, _ = _read_json_with_error(path)
    return data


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
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) for x in offsets)
        ):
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
            num_experts = (
                cfg.get("num_local_experts")
                or cfg.get("n_routed_experts")
                or cfg.get("num_experts")
                or 1
            )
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


def _inspect_local_checkpoint_detailed(
    ref: ModelRef,
    dtype: str = "bf16",
) -> tuple[CheckpointInspectInfo, _LocalInspectExtras]:
    extras = _LocalInspectExtras()

    if ref.kind == "hf_hub":
        fp = fingerprint_hub_model(ref.path, ref.revision)
        cfg = _try_read_hf_cached_json(ref.path, "config.json", ref.revision)
        tok_cfg = _try_read_hf_cached_json(ref.path, "tokenizer_config.json", ref.revision)
        special_map = _try_read_hf_cached_json(ref.path, "special_tokens_map.json", ref.revision)
        added_tokens_json = _try_read_hf_cached_json(ref.path, "added_tokens.json", ref.revision)
        tok_json = _try_read_hf_cached_json(ref.path, "tokenizer.json", ref.revision)
        tokenizer_inspected = any(x is not None for x in (tok_cfg, special_map, added_tokens_json, tok_json))
        if tokenizer_inspected:
            extras.hf_hub_cached = True

        architecture: str | None = None
        model_type: str | None = None
        num_hidden_layers: int | None = None
        hidden_size: int | None = None
        vocab_size: int | None = None
        bos_token_id: int | list[int] | None = None
        eos_token_id: int | list[int] | None = None
        pad_token_id: int | None = None
        est_params_b: float | None = None
        est_vram_gb: float | None = None
        has_chat_template: bool | None = None
        chat_template_hash: str | None = None

        if cfg is not None:
            extras.hf_hub_cached = True
            archs = cfg.get("architectures")
            if isinstance(archs, list) and archs:
                architecture = str(archs[0])
            elif isinstance(archs, str):
                architecture = archs
            model_type = str(cfg["model_type"]) if cfg.get("model_type") is not None else None
            raw_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
            if isinstance(raw_layers, int):
                num_hidden_layers = raw_layers
            raw_hidden = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
            if isinstance(raw_hidden, int):
                hidden_size = raw_hidden
            raw_vocab = cfg.get("vocab_size")
            if isinstance(raw_vocab, int):
                vocab_size = raw_vocab
            bos_token_id = cfg.get("bos_token_id")
            eos_token_id = cfg.get("eos_token_id")
            pad_token_id = cfg.get("pad_token_id") if isinstance(cfg.get("pad_token_id"), int) else None
            est_params_b, est_vram_gb = _estimate_params_and_vram(cfg, dtype, weight_bytes=0)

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
                architecture=architecture,
                model_type=model_type,
                num_hidden_layers=num_hidden_layers,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                estimated_params_b=est_params_b,
                estimated_vram_gb=est_vram_gb,
                has_chat_template=has_chat_template,
                chat_template_hash=chat_template_hash,
                bos_token_id=bos_token_id,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                added_tokens=added_tokens_hub,
                tokenizer_inspected=tokenizer_inspected,
                base_model_name_or_path=ref.base_model,
                fingerprint=fp,
            ),
            extras,
        )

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

    # Validate safetensors headers & offsets
    valid_sf_headers: list[tuple[Path, dict[str, Any], int]] = []
    for sf_path in sf_paths:
        ok, err, header, hdr_len = _validate_safetensors_file(sf_path)
        if not ok:
            extras.corrupt_safetensors.append((sf_path.name, err or "invalid safetensors file"))
        elif header is not None:
            valid_sf_headers.append((sf_path, header, hdr_len))

    # Validate shard index files if present
    if p.is_dir():
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_data = _read_json_if_exists(p / idx_name)
            if idx_data and isinstance(idx_data.get("weight_map"), dict):
                referenced = sorted(set(str(v) for v in idx_data["weight_map"].values()))
                for shard_name in referenced:
                    if not (p / shard_name).is_file():
                        extras.missing_shards.append(shard_name)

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
        base_candidate = ref.base_model or (
            adapter_cfg.get("base_model_name_or_path") if adapter_cfg else None
        )
        if isinstance(base_candidate, str) and "/" in base_candidate and not safe_path_exists(Path(os.path.expanduser(base_candidate))):
            cfg = _try_read_hf_cached_json(base_candidate, "config.json")

    gen_cfg = _read_json_if_exists(p / "generation_config.json") if p.is_dir() else None
    if gen_cfg is None and local_base_dir is not None:
        gen_cfg = _read_json_if_exists(local_base_dir / "generation_config.json")

    # Tokenizer metadata: a LoRA adapter without tokenizer files loads its base model's tokenizer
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
            hub_base = ref.base_model or (adapter_cfg or {}).get("base_model_name_or_path")
            base_revision = (adapter_cfg or {}).get("revision") or None
            if isinstance(hub_base, str) and "/" in hub_base:
                tok_cfg = _try_read_hf_cached_json(hub_base, "tokenizer_config.json", base_revision)
                special_map = _try_read_hf_cached_json(hub_base, "special_tokens_map.json", base_revision)
                added_tokens_json = _try_read_hf_cached_json(hub_base, "added_tokens.json", base_revision)
                tok_json = _try_read_hf_cached_json(hub_base, "tokenizer.json", base_revision)
                hub_template, template_known = _read_hf_cached_chat_template(hub_base, base_revision)

    tokenizer_inspected = any(x is not None for x in (tok_cfg, special_map, added_tokens_json, tok_json))

    # Chat template
    has_chat_template: bool | None = None
    chat_template_hash: str | None = None
    raw_ct: Any = None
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

    # Also check standalone chat_template.jinja if not in tokenizer_config.json
    if not has_chat_template:
        jinja_path = template_dir / "chat_template.jinja" if template_dir is not None else None
        ct_str = hub_template or ""
        if jinja_path is not None and jinja_path.is_file():
            ct_str = jinja_path.read_text(encoding="utf-8")
        if ct_str.strip():
            has_chat_template = True
            chat_template_hash = hashlib.sha256(ct_str.encode("utf-8")).hexdigest()[:16]
            extras.chat_template_text = ct_str

    # Added tokens (handles both transformers 4.x tokenizer_config.json and 5.x tokenizer.json / extra_special_tokens)
    added_tokens_list = _collect_added_tokens(tok_cfg, special_map, added_tokens_json, tok_json)

    # Architecture & token IDs from config.json (+ generation_config.json fallback)
    architecture: str | None = None
    model_type: str | None = None
    num_hidden_layers: int | None = None
    hidden_size: int | None = None
    vocab_size: int | None = None
    bos_token_id: int | list[int] | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None

    if cfg:
        archs = cfg.get("architectures")
        if isinstance(archs, list) and archs:
            architecture = str(archs[0])
        elif isinstance(archs, str):
            architecture = archs
        model_type = str(cfg["model_type"]) if cfg.get("model_type") is not None else None
        raw_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
        if isinstance(raw_layers, int):
            num_hidden_layers = raw_layers
        raw_hidden = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        if isinstance(raw_hidden, int):
            hidden_size = raw_hidden
        raw_vocab = cfg.get("vocab_size")
        if isinstance(raw_vocab, int):
            vocab_size = raw_vocab
        bos_token_id = cfg.get("bos_token_id")
        eos_token_id = cfg.get("eos_token_id")
        pad_token_id = cfg.get("pad_token_id") if isinstance(cfg.get("pad_token_id"), int) else None

    if gen_cfg:
        if bos_token_id is None:
            bos_token_id = gen_cfg.get("bos_token_id")
        if eos_token_id is None:
            eos_token_id = gen_cfg.get("eos_token_id")
        if pad_token_id is None and isinstance(gen_cfg.get("pad_token_id"), int):
            pad_token_id = gen_cfg.get("pad_token_id")

    weight_bytes = (
        0
        if is_lora
        else sum(e.stat().st_size for e in file_entries if e.suffix in {".safetensors", ".bin"})
    )
    est_params_b, est_vram_gb = _estimate_params_and_vram(cfg, dtype, weight_bytes=weight_bytes)

    # LoRA metadata & zero-VRAM lora_B weight inspection
    base_model_name_or_path: str | None = ref.base_model
    lora_r: int | None = None
    lora_alpha: float | None = None
    lora_target_modules: list[str] = []
    lora_modules_to_save: list[str] = []
    lora_b_max_abs: float | None = None
    lora_b_l2_norm: float | None = None

    if adapter_cfg:
        # Explicit --base / ref.base_model takes precedence over adapter_config.json (matching loader.py)
        base_model_name_or_path = ref.base_model or adapter_cfg.get("base_model_name_or_path")
        if adapter_cfg.get("r") is not None:
            try:
                lora_r = int(adapter_cfg["r"])
            except (TypeError, ValueError):
                pass
        if adapter_cfg.get("lora_alpha") is not None:
            try:
                lora_alpha = float(adapter_cfg["lora_alpha"])
            except (TypeError, ValueError):
                pass
        lora_target_modules = _normalize_str_list(adapter_cfg.get("target_modules"))
        lora_modules_to_save = _normalize_str_list(adapter_cfg.get("modules_to_save"))
        raw_bias = adapter_cfg.get("bias")
        extras.lora_bias = str(raw_bias).strip().lower() if raw_bias is not None else "none"
        raw_rev = adapter_cfg.get("revision")
        extras.adapter_base_revision = str(raw_rev).strip() if raw_rev is not None and str(raw_rev).strip() else None
        if valid_sf_headers:
            lora_b_max_abs, lora_b_l2_norm, has_non_finite_lora = _inspect_lora_b_weights(valid_sf_headers)
            if has_non_finite_lora:
                extras.corrupt_safetensors.append(("adapter_model.safetensors", "LoRA adapter contains NaN/Inf weights"))

    info = CheckpointInspectInfo(
        ref=ref,
        exists=True,
        format=fmt,  # type: ignore[arg-type]
        architecture=architecture,
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        estimated_params_b=est_params_b,
        estimated_vram_gb=est_vram_gb,
        has_chat_template=has_chat_template,
        chat_template_hash=chat_template_hash,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        added_tokens=added_tokens_list,
        tokenizer_inspected=tokenizer_inspected,
        base_model_name_or_path=base_model_name_or_path,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_target_modules=lora_target_modules,
        lora_modules_to_save=lora_modules_to_save,
        lora_bias=extras.lora_bias,
        adapter_base_revision=extras.adapter_base_revision,
        lora_b_max_abs=lora_b_max_abs,
        lora_b_l2_norm=lora_b_l2_norm,
        fingerprint=fingerprint_local_checkpoint(p, base_model=base_model_name_or_path),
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
        return sorted(set(int(x) for x in val))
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


def _usable_vram_gb(gpu: GpuInfo) -> float:
    """Leave max(10% of free VRAM, 1.5 GB) safety margin so we never OOM a busy GPU.

    On Apple Silicon MPS, `gpu.free_vram_gb` is estimated available/reclaimable unified RAM
    capped at Metal's recommended working set (~75% of unified RAM minus current MPS allocations),
    so subtracting this margin yields the safe usable slice of unified memory for DiffLens.
    """
    return compute_usable_vram_gb(gpu.free_vram_gb)


def _build_vram_remedies(
    gpus: list[GpuInfo],
    selected_gpu: GpuInfo,
    peak_dual: float,
    peak_seq: float,
    dtype: str,
    allow_sequential_remedy: bool,
) -> list[RemedyOption]:
    remedies: list[RemedyOption] = []
    usable_selected = _usable_vram_gb(selected_gpu)

    if allow_sequential_remedy and peak_seq <= usable_selected:
        remedies.append(
            RemedyOption(
                flag="--sequential",
                preserves_measurement=True,
                note=(
                    f"Run Model A then Model B sequentially (~{peak_seq:.1f} GB peak <= "
                    f"{usable_selected:.1f} GB usable on GPU {selected_gpu.index}); "
                    "produces identical outputs and logits."
                ),
            )
        )

    for alt in sorted(gpus, key=lambda g: -g.free_vram_gb):
        if alt.index == selected_gpu.index:
            continue
        alt_usable = _usable_vram_gb(alt)
        if alt_usable >= peak_dual:
            remedies.append(
                RemedyOption(
                    flag=f"--gpu {alt.index}",
                    preserves_measurement=True,
                    note=(
                        f"Use GPU {alt.index} ({alt.name}) with {alt.free_vram_gb:.1f} GB free "
                        f"({alt_usable:.1f} GB usable >= {peak_dual:.1f} GB dual peak)."
                    ),
                )
            )
        elif alt_usable >= peak_seq:
            remedies.append(
                RemedyOption(
                    flag=f"--gpu {alt.index} --sequential",
                    preserves_measurement=True,
                    note=(
                        f"Use GPU {alt.index} ({alt.name}) sequentially with {alt.free_vram_gb:.1f} GB free "
                        f"({alt_usable:.1f} GB usable >= {peak_seq:.1f} GB sequential peak)."
                    ),
                )
            )

    dt_lower = dtype.lower()
    if dt_lower in {"fp32", "float32"}:
        remedies.append(
            RemedyOption(
                flag="--dtype fp16",
                preserves_measurement=False,
                note="Halves memory footprint (~2.2 B/param) but changes precision from fp32.",
            )
        )

    return remedies


def _with_explicit_base(ref: ModelRef, base_model: str | None) -> ModelRef:
    if not base_model:
        return ref
    base = base_model if ref.kind == "ssh" else absolute_if_local_dir(base_model)
    return ref.model_copy(update={"base_model": base})


def run_preflight(
    model_a: str | ModelRef,
    model_b: str | ModelRef,
    *,
    base_model: str | None = None,
    dtype: str = "bf16",
    gpu_index: int | None = None,
    sequential: bool = False,
) -> PreflightReport:
    """Run zero-VRAM preflight checks, checkpoint comparisons, and VRAM-safe execution planning."""
    t0 = time.perf_counter()

    if isinstance(model_a, ModelRef):
        ref_a = _with_explicit_base(model_a, base_model)
    else:
        ref_a = parse_model_ref(model_a, base_model=base_model)

    if isinstance(model_b, ModelRef):
        ref_b = _with_explicit_base(model_b, base_model)
    else:
        ref_b = parse_model_ref(model_b, base_model=base_model)

    findings: list[PreflightFinding] = []

    same_host_ok, exec_host, host_err = validate_same_host(ref_a, ref_b)
    if not same_host_ok:
        findings.append(
            PreflightFinding(
                severity="fatal",
                code="CROSS_HOST_REFUSED",
                message=host_err or "Cross-host checkpoint diff is refused.",
                side="both",
                fix_hint="Place both checkpoints on the same host, or pass a HuggingFace Hub ID for the base model.",
            )
        )
        return PreflightReport(
            ok=False,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            model_a=CheckpointInspectInfo(ref=ref_a),
            model_b=CheckpointInspectInfo(ref=ref_b),
            findings=findings,
            execution_plan=None,
            gpus=[],
            vram_error=None,
        )

    extras_a = _LocalInspectExtras()
    extras_b = _LocalInspectExtras()
    gpus: list[GpuInfo] = []

    if exec_host is not None:
        try:
            from difflens.remote.ssh import (  # type: ignore[import-not-found]
                probe_remote_checkpoint,
                probe_remote_gpus,
            )

            if ref_a.kind == "ssh":
                info_a = probe_remote_checkpoint(exec_host, ref_a, dtype=dtype)
            else:
                info_a, extras_a = _inspect_local_checkpoint_detailed(ref_a, dtype=dtype)

            if ref_b.kind == "ssh":
                info_b = probe_remote_checkpoint(exec_host, ref_b, dtype=dtype)
            else:
                info_b, extras_b = _inspect_local_checkpoint_detailed(ref_b, dtype=dtype)

            # Enforce explicit --base precedence for remote LoRAs as well
            if info_a.format == "lora_adapter" and ref_a.base_model:
                info_a.base_model_name_or_path = ref_a.base_model
                info_a.ref.base_model = ref_a.base_model
            if info_b.format == "lora_adapter" and ref_b.base_model:
                info_b.base_model_name_or_path = ref_b.base_model
                info_b.ref.base_model = ref_b.base_model

            gpus = probe_remote_gpus(exec_host)
        except Exception as exc:
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="SSH_UNREACHABLE",
                    message=f"Failed to probe remote host '{exec_host}' over SSH: {exc}",
                    side="both",
                    fix_hint=f"Verify SSH connectivity (`ssh {exec_host} true`) and remote DiffLens environment.",
                )
            )
            return PreflightReport(
                ok=False,
                elapsed_sec=round(time.perf_counter() - t0, 4),
                model_a=CheckpointInspectInfo(ref=ref_a),
                model_b=CheckpointInspectInfo(ref=ref_b),
                findings=findings,
                execution_plan=None,
                gpus=[],
                vram_error=None,
            )
    else:
        info_a, extras_a = _inspect_local_checkpoint_detailed(ref_a, dtype=dtype)
        info_b, extras_b = _inspect_local_checkpoint_detailed(ref_b, dtype=dtype)
        gpus = detect_local_gpus()

    # 1. Per-side static checks
    for side, info, extras in (("a", info_a, extras_a), ("b", info_b, extras_b)):
        label = "Model A" if side == "a" else "Model B"

        if not info.exists:
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="CHECKPOINT_NOT_FOUND",
                    message=f"{label} checkpoint path does not exist: {info.ref.path}",
                    side=side,
                    fix_hint="Verify the checkpoint path exists and is readable.",
                )
            )
            continue

        if info.format == "fsdp_unmerged":
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="FSDP_UNMERGED",
                    message=f"{label} contains unmerged FSDP checkpoint shards ({info.ref.path}).",
                    side=side,
                    fix_hint=(
                        "Consolidate FSDP shards into a HuggingFace checkpoint before diffing "
                        "(e.g., save with FULL_STATE_DICT or `accelerate merge-weights`)."
                    ),
                )
            )
        elif info.format == "deepspeed_unmerged":
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="DEEPSPEED_UNMERGED",
                    message=f"{label} contains unmerged DeepSpeed ZeRO shards ({info.ref.path}).",
                    side=side,
                    fix_hint="Run `zero_to_fp32.py` to merge DeepSpeed shards into a standard HF checkpoint.",
                )
            )
        if extras.config_errors:
            for cfg_name, cfg_reason in extras.config_errors:
                cfg_path = Path(info.ref.path) / cfg_name
                if info.format == "lora_adapter" and cfg_name == "config.json":
                    # PEFT loads adapter_config.json and the base model's config.json; a stray broken
                    # config.json inside a LoRA directory should warn rather than block preflight.
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="CHECKPOINT_CONFIG_WARNING",
                            message=(
                                f"{label} is a LoRA adapter; stray config.json ({cfg_path}) cannot be read "
                                f"and is ignored by PEFT ({cfg_reason})."
                            ),
                            side=side,
                            details={"file": cfg_name, "reason": cfg_reason},
                        )
                    )
                    continue
                hint = (
                    "Fix or regenerate adapter_config.json so it contains valid PEFT adapter configuration JSON."
                    if cfg_name == "adapter_config.json"
                    else "Fix or regenerate config.json so it contains valid HuggingFace model configuration JSON."
                )
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="CHECKPOINT_INVALID_FORMAT",
                        message=f"{label} {cfg_name} cannot be read ({cfg_path}): {cfg_reason}.",
                        side=side,
                        fix_hint=hint,
                        details={"file": cfg_name, "reason": cfg_reason},
                    )
                )
        elif info.format == "unknown":
            if extras.path_is_file:
                msg = f"{label} path '{info.ref.path}' is a file, not a checkpoint directory."
                hint = (
                    "Pass a checkpoint directory containing config.json and model weights "
                    "(or adapter_config.json for a LoRA adapter)."
                )
            elif extras.has_valid_config:
                msg = (
                    f"{label} directory ({info.ref.path}) has a valid config.json "
                    "but no model weight files (.safetensors or .bin)."
                )
                hint = (
                    "Ensure the checkpoint weights were saved or downloaded into this directory, "
                    "or pass a LoRA adapter directory."
                )
            else:
                msg = (
                    f"{label} path exists ({info.ref.path}) but does not contain a recognized "
                    "checkpoint format (no config.json, adapter_config.json, or weight files)."
                )
                hint = (
                    "Point to a valid HuggingFace checkpoint directory containing config.json "
                    "and model weights (or adapter_config.json for a LoRA adapter)."
                )
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="CHECKPOINT_INVALID_FORMAT",
                    message=msg,
                    side=side,
                    fix_hint=hint,
                )
            )
        elif (
            info.ref.kind == "local"
            and info.format in {"hf_safetensors", "hf_pytorch"}
            and not extras.has_valid_config
        ):
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="CHECKPOINT_INVALID_FORMAT",
                    message=(
                        f"{label} directory ({info.ref.path}) has model weight files but no config.json."
                    ),
                    side=side,
                    fix_hint=(
                        "Add config.json to this checkpoint directory so HuggingFace can load the model "
                        "(or adapter_config.json if it is a LoRA adapter)."
                    ),
                )
            )

        if info.ref.kind == "hf_hub" and not extras.hf_hub_cached:
            first_seg = info.ref.path.split("/", 1)[0].lower()
            parent_dir = Path(info.ref.path).parent
            parent_exists_locally = str(parent_dir) not in {"", "."} and safe_path_is_dir(parent_dir)
            if parent_exists_locally:
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="AMBIGUOUS_LOCAL_PATH_AS_HUB",
                        message=(
                            f"{label} '{info.ref.path}' was parsed as a HuggingFace Hub repo ID, "
                            f"but local directory '{parent_dir}/' exists and '{info.ref.path}' was not found on disk."
                        ),
                        side=side,
                        fix_hint=(
                            f"Verify that local checkpoint '{info.ref.path}' exists, or prefix local paths with './'."
                        ),
                        details={"parent_dir": str(parent_dir), "raw": info.ref.raw},
                    )
                )
            elif first_seg in _LOCAL_DIR_PREFIXES:
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="AMBIGUOUS_LOCAL_PATH_AS_HUB",
                        message=(
                            f"{label} '{info.ref.path}' looks like a relative local path ('{first_seg}/...') "
                            "that was not found on disk and was classified as a HuggingFace Hub ID."
                        ),
                        side=side,
                        fix_hint=(
                            f"If you meant a local checkpoint, check that '{info.ref.path}' exists (or prefix with './')."
                        ),
                        details={"first_segment": first_seg, "raw": info.ref.raw},
                    )
                )
            else:
                findings.append(
                    PreflightFinding(
                        severity="info",
                        code="HF_HUB_UNVERIFIED_OFFLINE",
                        message=(
                            f"{label} '{info.ref.path}' is a HuggingFace Hub ID not present in the local HF cache; "
                            "existence and weights will be verified when loading."
                        ),
                        side=side,
                    )
                )

        corrupt_items, missing_shards = _extract_attached_integrity_issues(info, extras)
        for bad_file, reason in corrupt_items:
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="SAFETENSORS_CORRUPT",
                    message=f"{label} safetensors file '{bad_file}' failed header integrity check: {reason}",
                    side=side,
                    fix_hint="Checkpoint appears half-written or truncated; finish saving or re-sync the shard.",
                    details={"file": bad_file, "reason": reason},
                )
            )

        if missing_shards:
            findings.append(
                PreflightFinding(
                    severity="fatal",
                    code="MISSING_SHARD_FILES",
                    message=(
                        f"{label} shard index references {len(missing_shards)} missing file(s): "
                        + ", ".join(missing_shards[:5])
                    ),
                    side=side,
                    fix_hint="Ensure all weight shard files listed in the index JSON are present in the checkpoint directory.",
                    details={"missing_shards": missing_shards},
                )
            )

        if _has_double_bos_hazard(extras):
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="DOUBLE_BOS_HAZARD",
                    message=(
                        f"{label} has add_bos_token=True while its chat_template also inserts a BOS token; "
                        "naive tokenization will prepend duplicate BOS tokens."
                    ),
                    side=side,
                    fix_hint="Tokenize rendered chat prompts with `add_special_tokens=False`.",
                )
            )

        eos_ids = _normalize_token_id_set(info.eos_token_id)
        if info.pad_token_id is not None and eos_ids is not None and info.pad_token_id in eos_ids:
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="PAD_EQUALS_EOS_WARNING",
                    message=(
                        f"{label} sets pad_token_id == eos_token_id ({info.pad_token_id}); "
                        "this commonly masks EOS loss during SFT and causes endless generation."
                    ),
                    side=side,
                    fix_hint="Assign a distinct pad_token (or ensure EOS tokens are unmasked in training loss).",
                    details={"pad_token_id": info.pad_token_id, "eos_token_id": info.eos_token_id},
                )
            )

        if info.format == "lora_adapter":
            if (info.lora_alpha is not None and info.lora_alpha == 0) or (info.lora_r is not None and info.lora_r == 0):
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="LORA_NOOP_ADAPTER",
                        message=(
                            f"{label} is a silent no-op LoRA adapter "
                            f"(lora_alpha={info.lora_alpha}, r={info.lora_r} -> zero effective scaling)."
                        ),
                        side=side,
                        fix_hint="Verify LoRA config (`lora_alpha > 0` and `r > 0`) before training/eval.",
                        details={"lora_alpha": info.lora_alpha, "lora_r": info.lora_r},
                    )
                )
            elif info.lora_b_max_abs is not None and info.lora_b_max_abs == 0.0:
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="LORA_NOOP_ADAPTER",
                        message=(
                            f"{label} LoRA adapter has all-zero lora_B weights "
                            "(max_abs=0.0, l2_norm=0.0) — adapter is a silent no-op."
                        ),
                        side=side,
                        fix_hint="Confirm LoRA parameters were trainable and updated before saving the adapter.",
                        details={"lora_b_max_abs": info.lora_b_max_abs, "lora_b_l2_norm": info.lora_b_l2_norm},
                    )
                )

    # 2. Cross-side static comparisons
    lora_hot_swap_eligible = False

    if info_a.exists and info_b.exists:
        # Chat template mismatch
        ct_presence_diff = (
            info_a.has_chat_template is not None
            and info_b.has_chat_template is not None
            and info_a.has_chat_template != info_b.has_chat_template
        )
        ct_hash_diff = (
            info_a.chat_template_hash is not None
            and info_b.chat_template_hash is not None
            and info_a.chat_template_hash != info_b.chat_template_hash
        )
        if ct_presence_diff or ct_hash_diff:
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="CHAT_TEMPLATE_MISMATCH",
                    message=(
                        f"Chat template differs between Model A "
                        f"(present={info_a.has_chat_template}, hash={info_a.chat_template_hash}) and Model B "
                        f"(present={info_b.has_chat_template}, hash={info_b.chat_template_hash})."
                    ),
                    side="both",
                    fix_hint="Confirm chat template drift is intentional; DiffLens will render with each model's template and flag prompt mismatches.",
                    details={
                        "hash_a": info_a.chat_template_hash,
                        "hash_b": info_b.chat_template_hash,
                    },
                )
            )

        # EOS / stop-token drift
        eos_a = _normalize_token_id_set(info_a.eos_token_id)
        eos_b = _normalize_token_id_set(info_b.eos_token_id)
        eos_id_drift = eos_a is not None and eos_b is not None and eos_a != eos_b
        eos_str_drift = (
            eos_a is None
            and eos_b is None
            and extras_a.eos_token_str is not None
            and extras_b.eos_token_str is not None
            and extras_a.eos_token_str != extras_b.eos_token_str
        )
        if eos_id_drift or eos_str_drift:
            eos_a_label = info_a.eos_token_id if info_a.eos_token_id is not None else extras_a.eos_token_str
            eos_b_label = info_b.eos_token_id if info_b.eos_token_id is not None else extras_b.eos_token_str
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="EOS_TOKEN_DRIFT",
                    message=(
                        f"EOS/stop token drifted between Model A ({eos_a_label}) "
                        f"and Model B ({eos_b_label})."
                    ),
                    side="both",
                    fix_hint="Verify generation_config.json and tokenizer eos_token match your serving stop tokens.",
                    details={"eos_a": info_a.eos_token_id, "eos_b": info_b.eos_token_id},
                )
            )

        # Vocab size / added special tokens mismatch (never fire without two inspected sides)
        both_toks_inspected = _is_tokenizer_inspected(info_a) and _is_tokenizer_inspected(info_b)
        added_diff = both_toks_inspected and (set(info_a.added_tokens) != set(info_b.added_tokens))
        vocab_diff = (
            info_a.vocab_size is not None
            and info_b.vocab_size is not None
            and info_a.vocab_size != info_b.vocab_size
        )
        if vocab_diff or added_diff:
            only_b = sorted(set(info_b.added_tokens) - set(info_a.added_tokens))
            only_a = sorted(set(info_a.added_tokens) - set(info_b.added_tokens))
            findings.append(
                PreflightFinding(
                    severity="warning",
                    code="VOCAB_SIZE_MISMATCH",
                    message=(
                        f"Vocabulary or added special tokens differ between A "
                        f"(vocab={info_a.vocab_size}, added={len(info_a.added_tokens)}) and B "
                        f"(vocab={info_b.vocab_size}, added={len(info_b.added_tokens)}). "
                        "DiffLens will score KL/flips over the shared vocabulary and track new-vocab probability mass."
                    ),
                    side="both",
                    details={
                        "vocab_size_a": info_a.vocab_size,
                        "vocab_size_b": info_b.vocab_size,
                        "added_only_a": only_a[:10],
                        "added_only_b": only_b[:10],
                    },
                )
            )

        # LoRA base matching & hot-swap eligibility (must match loader.py rules on both local and SSH)
        rev_a_base = (
            (info_a.adapter_base_revision or extras_a.adapter_base_revision)
            if info_a.format == "lora_adapter"
            else (ref_a.revision or None)
        )
        rev_b_base = (
            (info_b.adapter_base_revision or extras_b.adapter_base_revision)
            if info_b.format == "lora_adapter"
            else (ref_b.revision or None)
        )

        def _hot_swap_block_reasons(*, check_revisions: bool = True) -> list[str]:
            reasons: list[str] = []
            bias_a = info_a.lora_bias or extras_a.lora_bias
            bias_b = info_b.lora_bias or extras_b.lora_bias
            if a_is_lora:
                if info_a.lora_modules_to_save:
                    reasons.append(f"Model A sets modules_to_save={info_a.lora_modules_to_save}")
                if bias_a and bias_a != "none":
                    reasons.append(f"Model A sets LoRA bias='{bias_a}'")
            if b_is_lora:
                if info_b.lora_modules_to_save:
                    reasons.append(f"Model B sets modules_to_save={info_b.lora_modules_to_save}")
                if bias_b and bias_b != "none":
                    reasons.append(f"Model B sets LoRA bias='{bias_b}'")
            if check_revisions and rev_a_base != rev_b_base:
                reasons.append(f"base revisions differ (A={rev_a_base!r} vs B={rev_b_base!r})")
            return reasons

        def _match_lora_base(
            base_id: str,
            other_path: str,
            other_raw: str | None,
            *,
            rev_base: str | None,
            rev_other: str | None,
        ) -> Literal["same", "different_revision", "different"]:
            res = compare_model_identities(base_id, other_path, rev_a=rev_base, rev_b=rev_other)
            if res == "different" and other_raw and other_raw != other_path:
                res = compare_model_identities(base_id, other_raw, rev_a=rev_base, rev_b=rev_other)
            return res

        a_is_lora = info_a.format == "lora_adapter"
        b_is_lora = info_b.format == "lora_adapter"
        if a_is_lora and b_is_lora:
            if info_a.base_model_name_or_path and info_b.base_model_name_or_path:
                match = _match_lora_base(
                    info_a.base_model_name_or_path,
                    info_b.base_model_name_or_path,
                    None,
                    rev_base=rev_a_base,
                    rev_other=rev_b_base,
                )
                if match == "same":
                    blockers = _hot_swap_block_reasons(check_revisions=False)
                    if blockers:
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_DISABLED",
                                message=(
                                    "Single-base LoRA hot-swap disabled; loading separate models "
                                    f"because {'; '.join(blockers)}."
                                ),
                                side="both",
                            )
                        )
                    else:
                        lora_hot_swap_eligible = True
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_ELIGIBLE",
                                message=(
                                    f"Model A and Model B are LoRA adapters sharing base model "
                                    f"'{info_a.base_model_name_or_path}' — eligible for single-base LoRA hot-swap."
                                ),
                                side="both",
                            )
                        )
                elif match == "different_revision":
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_REVISION_MISMATCH",
                            message=(
                                f"LoRA Model A and Model B target the same base repo, but at different revisions "
                                f"('{info_a.base_model_name_or_path}' vs '{info_b.base_model_name_or_path}'); "
                                "loading separate models."
                            ),
                            side="both",
                            fix_hint="Align both adapters to the same base revision to share a single base load.",
                        )
                    )
                else:
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_MISMATCH",
                            message=(
                                f"LoRA Model A base ('{info_a.base_model_name_or_path}') differs from "
                                f"LoRA Model B base ('{info_b.base_model_name_or_path}'); cannot share a single base."
                            ),
                            side="both",
                            fix_hint="Ensure both adapters target the same base checkpoint, or expect separate base loads.",
                        )
                    )
            elif base_model:
                blockers = _hot_swap_block_reasons()
                if blockers:
                    findings.append(
                        PreflightFinding(
                            severity="info",
                            code="LORA_HOT_SWAP_DISABLED",
                            message=(
                                "Single-base LoRA hot-swap disabled; loading separate models "
                                f"because {'; '.join(blockers)}."
                            ),
                            side="both",
                        )
                    )
                else:
                    lora_hot_swap_eligible = True
                    findings.append(
                        PreflightFinding(
                            severity="info",
                            code="LORA_HOT_SWAP_ELIGIBLE",
                            message=f"Both LoRA adapters will share explicit base model '{base_model}' via hot-swap.",
                            side="both",
                        )
                    )
        elif b_is_lora and not a_is_lora:
            b_base = info_b.base_model_name_or_path
            if b_base:
                match = _match_lora_base(b_base, ref_a.path, ref_a.raw, rev_base=rev_b_base, rev_other=rev_a_base)
                if match == "same":
                    blockers = _hot_swap_block_reasons(check_revisions=False)
                    if blockers:
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_DISABLED",
                                message=(
                                    "Single-base LoRA hot-swap disabled; loading separate models "
                                    f"because {'; '.join(blockers)}."
                                ),
                                side="both",
                            )
                        )
                    else:
                        lora_hot_swap_eligible = True
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_ELIGIBLE",
                                message=(
                                    f"Model B is a LoRA adapter on Model A ('{b_base}') — "
                                    "eligible for single-base LoRA hot-swap (halves VRAM)."
                                ),
                                side="both",
                            )
                        )
                elif match == "different_revision":
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_REVISION_MISMATCH",
                            message=(
                                f"Model B LoRA targets the same repo as Model A ('{b_base}'), "
                                f"but at a different revision than Model A ('{ref_a.path}'); loading separate models."
                            ),
                            side="b",
                            fix_hint="Use the same revision for Model A and the LoRA base to share one base load.",
                        )
                    )
                else:
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_MISMATCH",
                            message=(
                                f"Model B LoRA base_model_name_or_path ('{b_base}') does not match "
                                f"Model A ('{ref_a.path}')."
                            ),
                            side="b",
                            fix_hint="Diff the LoRA adapter against its actual base model or pass `--base` explicitly.",
                        )
                    )
        elif a_is_lora and not b_is_lora:
            a_base = info_a.base_model_name_or_path
            if a_base:
                match = _match_lora_base(a_base, ref_b.path, ref_b.raw, rev_base=rev_a_base, rev_other=rev_b_base)
                if match == "same":
                    blockers = _hot_swap_block_reasons(check_revisions=False)
                    if blockers:
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_DISABLED",
                                message=(
                                    "Single-base LoRA hot-swap disabled; loading separate models "
                                    f"because {'; '.join(blockers)}."
                                ),
                                side="both",
                            )
                        )
                    else:
                        lora_hot_swap_eligible = True
                        findings.append(
                            PreflightFinding(
                                severity="info",
                                code="LORA_HOT_SWAP_ELIGIBLE",
                                message=(
                                    f"Model A is a LoRA adapter on Model B ('{a_base}') — "
                                    "eligible for single-base LoRA hot-swap (halves VRAM)."
                                ),
                                side="both",
                            )
                        )
                elif match == "different_revision":
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_REVISION_MISMATCH",
                            message=(
                                f"Model A LoRA targets the same repo as Model B ('{a_base}'), "
                                f"but at a different revision than Model B ('{ref_b.path}'); loading separate models."
                            ),
                            side="a",
                            fix_hint="Use the same revision for Model B and the LoRA base to share one base load.",
                        )
                    )
                else:
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="LORA_BASE_MISMATCH",
                            message=(
                                f"Model A LoRA base_model_name_or_path ('{a_base}') does not match "
                                f"Model B ('{ref_b.path}')."
                            ),
                            side="a",
                            fix_hint="Diff the LoRA adapter against its actual base model or pass `--base` explicitly.",
                        )
                    )

    # 3. Execution plan & VRAM headroom check
    a_vram_unknown = (
        info_a.exists
        and info_a.format not in {"unknown", "fsdp_unmerged", "deepspeed_unmerged"}
        and info_a.estimated_vram_gb is None
    )
    b_vram_unknown = (
        info_b.exists
        and info_b.format not in {"unknown", "fsdp_unmerged", "deepspeed_unmerged"}
        and info_b.estimated_vram_gb is None
    )
    vram_unknown = a_vram_unknown or b_vram_unknown
    unknown_vram_sides: list[Literal["a", "b"]] = [
        side_key for side_key, is_unk in (("a", a_vram_unknown), ("b", b_vram_unknown)) if is_unk
    ]
    estimate_partial = vram_unknown
    unknown_label = ""
    if vram_unknown:
        if a_vram_unknown and b_vram_unknown:
            unknown_label = "Model A and Model B"
            unknown_side: Literal["a", "b", "both"] = "both"
        elif a_vram_unknown:
            unknown_label = "Model A"
            unknown_side = "a"
        else:
            unknown_label = "Model B"
            unknown_side = "b"
        findings.append(
            PreflightFinding(
                severity="warning",
                code="VRAM_ESTIMATE_UNKNOWN",
                message=f"Could not determine weight size for {unknown_label}; VRAM safety cannot be guaranteed.",
                side=unknown_side,
                fix_hint="Verify GPU VRAM headroom manually before running, or pass --sequential if VRAM is tight.",
            )
        )

    est_a = info_a.estimated_vram_gb or 0.0
    est_b = info_b.estimated_vram_gb or 0.0
    partial_prefix = (
        f"Partial memory estimate ({unknown_label} size unknown)"
        if (vram_unknown and (est_a > 0.0 or est_b > 0.0))
        else f"VRAM size unknown ({unknown_label})"
    )
    peak_lora = round(max(est_a, est_b) + 0.2, 2) if (est_a > 0.0 or est_b > 0.0) else 0.0
    peak_seq = round(max(est_a, est_b), 2)
    peak_dual = round(est_a + est_b, 2)

    vram_error: StructuredError | None = None
    execution_plan: ExecutionPlan

    gpus = [g.model_copy(update={"usable_vram_gb": _usable_vram_gb(g)}) for g in gpus]

    selected_gpu: GpuInfo | None = None
    if gpus:
        if gpu_index is not None:
            matching = [g for g in gpus if g.index == gpu_index]
            if matching:
                selected_gpu = matching[0]
            else:
                findings.append(
                    PreflightFinding(
                        severity="fatal",
                        code="GPU_NOT_FOUND",
                        message=f"Requested --gpu {gpu_index} not found (available indices: {[g.index for g in gpus]}).",
                        side="both",
                        fix_hint=f"Pass one of the available GPU indices: {[g.index for g in gpus]}.",
                    )
                )
                selected_gpu = max(gpus, key=lambda g: g.free_vram_gb)
        else:
            selected_gpu = max(gpus, key=lambda g: g.free_vram_gb)

    if selected_gpu is None:
        if lora_hot_swap_eligible:
            execution_plan = ExecutionPlan(
                strategy="lora_hot_swap",
                host=exec_host,
                device="cpu",
                gpu_index=None,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_lora,
                requested_peak_vram_gb=peak_lora,
                free_vram_gb=None,
                usable_vram_gb=None,
                safe=not vram_unknown,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=(
                    f"{partial_prefix} — verify memory headroom manually (no GPU detected; running on CPU)."
                    if vram_unknown
                    else "No local GPU detected; single-base LoRA hot-swap will run on CPU."
                ),
            )
        else:
            requested_cpu_peak = peak_seq if sequential else peak_dual
            execution_plan = ExecutionPlan(
                strategy="cpu",
                host=exec_host,
                device="cpu",
                gpu_index=None,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=requested_cpu_peak,
                requested_peak_vram_gb=requested_cpu_peak,
                free_vram_gb=None,
                usable_vram_gb=None,
                safe=not vram_unknown,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=(
                    f"{partial_prefix} — verify memory headroom manually (no GPU detected; running on CPU)."
                    if vram_unknown
                    else "No GPU detected; running on CPU."
                ),
            )
    else:
        device = f"cuda:{selected_gpu.index}" if selected_gpu.backend == "cuda" else "mps"
        usable = _usable_vram_gb(selected_gpu)

        if lora_hot_swap_eligible:
            fits = (not vram_unknown) and (peak_lora <= usable)
            known_exceeds = peak_lora > usable
            remedies = (
                _build_vram_remedies(
                    gpus,
                    selected_gpu,
                    peak_dual=peak_lora,
                    peak_seq=peak_lora,
                    dtype=dtype,
                    allow_sequential_remedy=False,
                )
                if known_exceeds
                else []
            )
            if known_exceeds:
                vram_error = StructuredError(
                    error_code="VRAM_INSUFFICIENT",
                    message=(
                        f"Single-base LoRA hot-swap needs ~{peak_lora:.1f} GB VRAM, exceeding "
                        f"safe usable budget of {usable:.1f} GB on GPU {selected_gpu.index} "
                        f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin)."
                    ),
                    recoverable=True,
                    details={
                        "strategy": "lora_hot_swap",
                        "estimated_peak_vram_gb": peak_lora,
                        "free_vram_gb": selected_gpu.free_vram_gb,
                        "usable_vram_gb": usable,
                        "gpu_index": selected_gpu.index,
                    },
                    remedies=remedies,
                )
            if known_exceeds:
                plan_note = (
                    f"LoRA hot-swap (~{peak_lora:.1f} GB) exceeds usable VRAM ({usable:.1f} GB) on {device}."
                )
            elif vram_unknown:
                plan_note = (
                    f"{partial_prefix} — verify GPU headroom manually "
                    f"({selected_gpu.free_vram_gb:.1f} GB free on {device})."
                )
            else:
                plan_note = (
                    f"Single-base LoRA hot-swap fits (~{peak_lora:.1f} GB <= {usable:.1f} GB usable on {device})."
                )
            execution_plan = ExecutionPlan(
                strategy="lora_hot_swap",
                host=exec_host,
                device=device,
                gpu_index=selected_gpu.index,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_lora,
                requested_peak_vram_gb=peak_lora,
                free_vram_gb=selected_gpu.free_vram_gb,
                usable_vram_gb=usable,
                safe=fits,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=plan_note,
                remedies=remedies,
            )
        elif sequential:
            fits = (not vram_unknown) and (peak_seq <= usable)
            known_exceeds = peak_seq > usable
            remedies = (
                _build_vram_remedies(
                    gpus,
                    selected_gpu,
                    peak_dual=peak_dual,
                    peak_seq=peak_seq,
                    dtype=dtype,
                    allow_sequential_remedy=False,
                )
                if known_exceeds
                else []
            )
            if known_exceeds:
                vram_error = StructuredError(
                    error_code="VRAM_INSUFFICIENT",
                    message=(
                        f"Sequential load needs ~{peak_seq:.1f} GB VRAM, exceeding safe usable budget "
                        f"of {usable:.1f} GB on GPU {selected_gpu.index} "
                        f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin)."
                    ),
                    recoverable=True,
                    details={
                        "strategy": "sequential",
                        "estimated_peak_vram_gb": peak_seq,
                        "free_vram_gb": selected_gpu.free_vram_gb,
                        "usable_vram_gb": usable,
                        "gpu_index": selected_gpu.index,
                    },
                    remedies=remedies,
                )
            if known_exceeds:
                plan_note = (
                    f"Sequential load (~{peak_seq:.1f} GB) exceeds usable VRAM ({usable:.1f} GB) on {device}."
                )
            elif vram_unknown:
                plan_note = (
                    f"{partial_prefix} — verify GPU headroom manually "
                    f"({selected_gpu.free_vram_gb:.1f} GB free on {device})."
                )
            else:
                plan_note = (
                    f"Sequential load fits (~{peak_seq:.1f} GB <= {usable:.1f} GB usable on {device})."
                )
            execution_plan = ExecutionPlan(
                strategy="sequential",
                host=exec_host,
                device=device,
                gpu_index=selected_gpu.index,
                dtype=dtype,
                estimated_model_a_gb=est_a,
                estimated_model_b_gb=est_b,
                estimated_peak_vram_gb=peak_seq,
                requested_peak_vram_gb=peak_seq,
                free_vram_gb=selected_gpu.free_vram_gb,
                usable_vram_gb=usable,
                safe=fits,
                estimate_partial=estimate_partial,
                unknown_vram_sides=unknown_vram_sides,
                note=plan_note,
                remedies=remedies,
            )
        else:
            # Default: dual load requested
            if peak_dual <= usable:
                if vram_unknown:
                    execution_plan = ExecutionPlan(
                        strategy="dual",
                        host=exec_host,
                        device=device,
                        gpu_index=selected_gpu.index,
                        dtype=dtype,
                        estimated_model_a_gb=est_a,
                        estimated_model_b_gb=est_b,
                        estimated_peak_vram_gb=peak_dual,
                        requested_peak_vram_gb=peak_dual,
                        free_vram_gb=selected_gpu.free_vram_gb,
                        usable_vram_gb=usable,
                        safe=False,
                        estimate_partial=estimate_partial,
                        unknown_vram_sides=unknown_vram_sides,
                        note=(
                            f"{partial_prefix} — verify GPU headroom manually "
                            f"({selected_gpu.free_vram_gb:.1f} GB free on {device})."
                        ),
                    )
                else:
                    execution_plan = ExecutionPlan(
                        strategy="dual",
                        host=exec_host,
                        device=device,
                        gpu_index=selected_gpu.index,
                        dtype=dtype,
                        estimated_model_a_gb=est_a,
                        estimated_model_b_gb=est_b,
                        estimated_peak_vram_gb=peak_dual,
                        requested_peak_vram_gb=peak_dual,
                        free_vram_gb=selected_gpu.free_vram_gb,
                        usable_vram_gb=usable,
                        safe=True,
                        estimate_partial=False,
                        unknown_vram_sides=[],
                        note=f"Dual load fits (~{peak_dual:.1f} GB <= {usable:.1f} GB usable on {device}).",
                    )
            else:
                seq_fits = (not vram_unknown) and (peak_seq <= usable)
                remedies = _build_vram_remedies(
                    gpus,
                    selected_gpu,
                    peak_dual=peak_dual,
                    peak_seq=peak_seq,
                    dtype=dtype,
                    allow_sequential_remedy=True,
                )
                extra_msg = (
                    f" Sequential mode (~{peak_seq:.1f} GB) fits — pass `--sequential` to preserve exact measurements."
                    if seq_fits
                    else f" Even sequential mode (~{peak_seq:.1f} GB) exceeds usable VRAM on GPU {selected_gpu.index}."
                )
                vram_error = StructuredError(
                    error_code="VRAM_INSUFFICIENT",
                    message=(
                        f"Dual load needs ~{peak_dual:.1f} GB VRAM, exceeding safe usable budget "
                        f"of {usable:.1f} GB on GPU {selected_gpu.index} "
                        f"({selected_gpu.free_vram_gb:.1f} GB free minus safety margin).{extra_msg}"
                    ),
                    recoverable=True,
                    details={
                        "strategy": "sequential" if seq_fits else "dual",
                        "dual_peak_vram_gb": peak_dual,
                        "sequential_peak_vram_gb": peak_seq,
                        "sequential_fits": seq_fits,
                        "free_vram_gb": selected_gpu.free_vram_gb,
                        "usable_vram_gb": usable,
                        "gpu_index": selected_gpu.index,
                    },
                    remedies=remedies,
                )
                execution_plan = ExecutionPlan(
                    strategy="sequential" if seq_fits else "dual",
                    host=exec_host,
                    device=device,
                    gpu_index=selected_gpu.index,
                    dtype=dtype,
                    estimated_model_a_gb=est_a,
                    estimated_model_b_gb=est_b,
                    estimated_peak_vram_gb=peak_seq if seq_fits else peak_dual,
                    requested_peak_vram_gb=peak_dual,
                    free_vram_gb=selected_gpu.free_vram_gb,
                    usable_vram_gb=usable,
                    safe=False,
                    estimate_partial=estimate_partial,
                    unknown_vram_sides=unknown_vram_sides,
                    note=(
                        f"Dual load (~{peak_dual:.1f} GB) exceeds usable VRAM ({usable:.1f} GB on {device}); "
                        + (
                            f"sequential (~{peak_seq:.1f} GB) fits — pass --sequential."
                            if seq_fits
                            else f"sequential (~{peak_seq:.1f} GB) also exceeds usable VRAM."
                        )
                    ),
                    remedies=remedies,
                )

    has_fatal = any(f.severity == "fatal" for f in findings)
    ok = (not has_fatal) and (vram_error is None)

    return PreflightReport(
        ok=ok,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        model_a=info_a,
        model_b=info_b,
        findings=findings,
        execution_plan=execution_plan,
        gpus=gpus,
        vram_error=vram_error,
    )
