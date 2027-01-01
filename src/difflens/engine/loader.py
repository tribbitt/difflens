"""Model, tokenizer, and PEFT LoRA loading with dual, hot-swap, and sequential strategies."""

from __future__ import annotations

import gc
import threading
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from difflens.schemas import ModelRef, PromptItem
from difflens.specs import TOKENIZER_FILES as _TOKENIZER_FILES
from difflens.specs import (
    compare_model_identities,
    extract_adapter_base,
    read_json_if_exists,
)

Strategy = Literal["lora_hot_swap", "dual", "sequential"]

_ADAPTER_A = "difflens_side_a"
_ADAPTER_B = "difflens_side_b"
_ADAPTER_SINGLE = "difflens_single"


def resolve_device(device: str | None = None, gpu_index: int | None = None) -> torch.device:
    """Resolve target PyTorch device (`cuda:N`, `mps`, or `cpu`)."""
    if device is not None:
        dev_str = device.strip().lower()
        if dev_str == "cuda" and gpu_index is not None:
            return torch.device(f"cuda:{gpu_index}")
        return torch.device(dev_str)

    if gpu_index is not None and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_index}")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    """Resolve torch dtype from CLI/config string and target device.

    `auto` selects bf16 on CUDA when supported (else fp16 on CUDA) and fp32 on
    CPU/MPS for numerical stability.
    """
    key = (dtype or "auto").strip().lower()
    if key.startswith("torch."):
        key = key[len("torch.") :]
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16"}:
        return torch.float16
    if key in {"fp32", "float32"}:
        return torch.float32
    if key == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32
    raise ValueError(f"Unsupported dtype '{dtype}'. Expected one of: auto, bf16, fp16, fp32.")


def empty_device_cache(device: torch.device | str | None = None) -> None:
    """Run garbage collection and release cached CUDA / MPS allocator memory."""
    gc.collect()
    dev_type = torch.device(device).type if device is not None else None
    if (dev_type is None or dev_type == "cuda") and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if (dev_type is None or dev_type == "mps") and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def release_exception_frames(exc: BaseException | None) -> None:
    """Drop the local variables of all finished frames in the traceback of `exc` and its causes.

    A traceback keeps every local variable of its frames alive. After a failed load or forward pass,
    those include the models, so their memory cannot be freed until the exception is gone. The
    traceback text (file, line, function) stays available.
    """
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        cur = pending.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        traceback.clear_frames(cur.__traceback__)
        pending += [cur.__cause__, cur.__context__]


def get_vram_stats(device: torch.device) -> tuple[float | None, float | None]:
    """Return `(used_gb, total_gb)` on CUDA devices, else `(None, None)`."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_gb = round((total_bytes - free_bytes) / (1024**3), 3)
        total_gb = round(total_bytes / (1024**3), 3)
        return used_gb, total_gb
    except Exception:
        return None, None


def _read_adapter_config(ref: ModelRef) -> dict[str, Any] | None:
    """Read `adapter_config.json` for a local or Hub LoRA reference."""
    if ref.kind == "local":
        return read_json_if_exists(Path(ref.path) / "adapter_config.json")

    if ref.kind == "hf_hub":
        # Check the local HF cache before importing peft (~0.7s, ~100MB RSS) for non-LoRA Hub repos.
        try:
            from huggingface_hub import try_to_load_from_cache

            cached_adapter = try_to_load_from_cache(
                repo_id=ref.path,
                filename="adapter_config.json",
                revision=ref.revision,
            )
            if isinstance(cached_adapter, str):
                return read_json_if_exists(Path(cached_adapter))
            if cached_adapter is not None:
                return None  # Cache recorded that this repo has no adapter_config.json
            cached_cfg = try_to_load_from_cache(
                repo_id=ref.path,
                filename="config.json",
                revision=ref.revision,
            )
            if isinstance(cached_cfg, str):
                return None  # Cached full model without adapter_config.json
        except Exception:
            pass

        try:
            from peft import PeftConfig

            kwargs: dict[str, Any] = {}
            if ref.revision is not None:
                kwargs["revision"] = ref.revision
            cfg = PeftConfig.from_pretrained(ref.path, **kwargs)
            return cfg.to_dict()
        except Exception:
            return None
    return None


def _resolve_lora_base(ref: ModelRef) -> str | None:
    """Return base model path/ID for a LoRA ref, inspecting adapter_config.json if needed."""
    if ref.base_model:
        return ref.base_model
    base, _ = extract_adapter_base(_read_adapter_config(ref))
    return base


def _resolve_lora_base_revision(ref: ModelRef) -> str | None:
    """Return the base model revision associated with `ref`."""
    if not _is_lora_ref(ref):
        return ref.revision or None
    _, rev = extract_adapter_base(_read_adapter_config(ref))
    return rev


def _adapter_hot_swap_incompatible(ref: ModelRef) -> bool:
    """Return True if adapter config uses non-`none` bias or `modules_to_save`.

    PEFT hot-swap (`disable_adapter()` / `set_adapter()`) mutates shared base
    biases or `modules_to_save` layers, so those adapters must not hot-swap.
    """
    cfg = _read_adapter_config(ref)
    if cfg is None:
        return True
    bias = str(cfg.get("bias") or "none").strip().lower()
    if bias != "none":
        return True
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save:
        return True
    return False


def _is_lora_ref(ref: ModelRef) -> bool:
    if ref.is_lora:
        return True
    if ref.kind == "local" and (Path(ref.path) / "adapter_config.json").is_file():
        return True
    if ref.kind == "hf_hub":
        return _read_adapter_config(ref) is not None
    return False


def _has_local_tokenizer_files(path: str) -> bool:
    p = Path(path)
    if not p.is_dir():
        return False
    return any((p / fname).is_file() for fname in _TOKENIZER_FILES)


def load_tokenizer(
    ref: ModelRef,
    *,
    trust_remote_code: bool = False,
) -> PreTrainedTokenizerBase:
    """Load tokenizer for `ref`, falling back to `base_model` for LoRA directories.

    Sets `pad_token = eos_token` when missing without mutating vocabulary size.
    """
    source = ref.path
    revision = ref.revision
    is_lora = _is_lora_ref(ref)
    if is_lora and not _has_local_tokenizer_files(ref.path):
        if ref.kind == "local" or Path(ref.path).is_dir():
            base = _resolve_lora_base(ref)
            if base:
                source = base
                revision = _resolve_lora_base_revision(ref)

    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if revision is not None:
        kwargs["revision"] = revision

    try:
        tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    except Exception:
        if is_lora and source == ref.path:
            base = _resolve_lora_base(ref)
            if not base:
                raise
            base_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
            base_rev = _resolve_lora_base_revision(ref)
            if base_rev is not None:
                base_kwargs["revision"] = base_rev
            tokenizer = AutoTokenizer.from_pretrained(base, **base_kwargs)
        else:
            raise
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def render_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt_item: PromptItem,
) -> tuple[str, list[int]]:
    """Render a prompt with chat template when available and return `(text, token_ids)`.

    When `apply_chat_template` is used, always encodes with `add_special_tokens=False`
    (matching HuggingFace `apply_chat_template(tokenize=True)`).
    """
    has_template = bool(getattr(tokenizer, "chat_template", None))
    used_template = False

    if prompt_item.messages is not None:
        if has_template:
            rendered = str(
                tokenizer.apply_chat_template(
                    prompt_item.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            used_template = True
        else:
            rendered = prompt_item.display_prompt()
    else:
        plain = prompt_item.prompt or ""
        if has_template:
            rendered = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": plain}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            used_template = True
        else:
            rendered = plain

    bos_token = getattr(tokenizer, "bos_token", None)
    bos_token_id = getattr(tokenizer, "bos_token_id", None)

    already_has_bos = bool(bos_token and rendered.startswith(bos_token))
    if used_template:
        add_special = False
    elif already_has_bos:
        add_special = False
    else:
        add_special = True

    encoded = tokenizer.encode(rendered, add_special_tokens=add_special)
    ids = [int(t) for t in encoded]

    # Extra safeguard: never leave a duplicated leading BOS token
    if bos_token_id is not None and len(ids) >= 2 and ids[0] == bos_token_id and ids[1] == bos_token_id:
        ids = ids[1:]

    return rendered, ids


def _read_local_adapter_checkpoint_keys(adapter_dir: Path) -> list[str]:
    """Read parameter key names from a local PEFT adapter checkpoint file."""
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            return list(f.keys())

    idx_path = adapter_dir / "adapter_model.safetensors.index.json"
    idx_data = read_json_if_exists(idx_path)
    if idx_data:
        weight_map = idx_data.get("weight_map", {})
        if isinstance(weight_map, dict):
            return list(weight_map.keys())

    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        try:
            sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(str(bin_path), map_location="cpu")
        if isinstance(sd, dict):
            return list(sd.keys())

    return []


def _read_hub_adapter_checkpoint_keys(adapter_repo: str, revision: str | None = None) -> list[str]:
    """Read tensor key names from a cached/downloaded HF Hub adapter checkpoint."""
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return []

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision

    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        try:
            local_file = Path(hf_hub_download(repo_id=adapter_repo, filename=fname, **kwargs))
        except Exception:
            continue
        if local_file.suffix == ".safetensors":
            return _read_local_adapter_checkpoint_keys(local_file.parent) or _read_safetensors_keys(local_file)
        if local_file.suffix == ".bin":
            try:
                sd = torch.load(str(local_file), map_location="cpu", weights_only=True)
            except TypeError:
                sd = torch.load(str(local_file), map_location="cpu")
            if isinstance(sd, dict):
                return list(sd.keys())
    return []


def _read_safetensors_keys(sf_path: Path) -> list[str]:
    try:
        from safetensors import safe_open

        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            return list(f.keys())
    except Exception:
        return []


def _verify_lora_adapter_loaded(
    peft_model: Any,
    adapter_path: str,
    adapter_name: str,
    load_result: Any | None = None,
    *,
    revision: str | None = None,
) -> None:
    """Strictly verify that expected LoRA adapter weights matched and loaded."""
    if load_result is not None:
        unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
        missing = [
            k
            for k in (getattr(load_result, "missing_keys", []) or [])
            if f".{adapter_name}." in k or k.endswith(f".{adapter_name}")
        ]
        if missing or unexpected:
            raise RuntimeError(
                f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': "
                f"missing={missing[:5]} ({len(missing)} total), "
                f"unexpected={unexpected[:5]} ({len(unexpected)} total)."
            )

    from peft import get_peft_model_state_dict

    model_adapter_sd = get_peft_model_state_dict(peft_model, adapter_name=adapter_name)
    if not model_adapter_sd:
        raise RuntimeError(
            f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': "
            "no adapter parameters were attached to the model."
        )

    adapter_dir = Path(adapter_path)
    ckpt_keys: list[str]
    if adapter_dir.is_dir():
        ckpt_keys = _read_local_adapter_checkpoint_keys(adapter_dir)
    else:
        ckpt_keys = _read_hub_adapter_checkpoint_keys(adapter_path, revision=revision)

    if not ckpt_keys:
        raise RuntimeError(
            f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': "
            "adapter checkpoint file is missing or empty."
        )

    expected_keys = set(model_adapter_sd.keys())
    found_keys = set(ckpt_keys)
    missing_keys = sorted(expected_keys - found_keys)
    unexpected_keys = sorted(found_keys - expected_keys)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': "
            f"missing={missing_keys[:5]} ({len(missing_keys)} total), "
            f"unexpected={unexpected_keys[:5]} ({len(unexpected_keys)} total)."
        )


def _peft_from_pretrained_verified(
    base_model: nn.Module,
    adapter_path: str,
    *,
    adapter_name: str,
    revision: str | None = None,
) -> Any:
    """Load initial PEFT adapter onto `base_model` with strict key verification."""
    from peft import PeftModel

    kwargs: dict[str, Any] = {
        "adapter_name": adapter_name,
        "is_trainable": False,
    }
    if revision is not None:
        kwargs["revision"] = revision

    try:
        try:
            peft_model = PeftModel.from_pretrained(
                base_model,
                adapter_path,
                strict_adapter_check="error",
                **kwargs,
            )
        except TypeError:
            peft_model = PeftModel.from_pretrained(base_model, adapter_path, **kwargs)
    except RuntimeError as exc:
        raise RuntimeError(f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': {exc}") from exc

    _verify_lora_adapter_loaded(peft_model, adapter_path, adapter_name, revision=revision)
    return peft_model


def _peft_load_adapter_verified(
    peft_model: Any,
    adapter_path: str,
    *,
    adapter_name: str,
    revision: str | None = None,
) -> Any:
    """Load an additional PEFT adapter with strict key verification."""
    kwargs: dict[str, Any] = {
        "adapter_name": adapter_name,
        "is_trainable": False,
    }
    if revision is not None:
        kwargs["revision"] = revision

    try:
        try:
            load_result = peft_model.load_adapter(
                adapter_path,
                strict_adapter_check="error",
                **kwargs,
            )
        except TypeError:
            load_result = peft_model.load_adapter(adapter_path, **kwargs)
    except RuntimeError as exc:
        raise RuntimeError(f"LoRA adapter keys failed to load for '{adapter_name}' from '{adapter_path}': {exc}") from exc

    _verify_lora_adapter_loaded(
        peft_model,
        adapter_path,
        adapter_name,
        load_result=load_result,
        revision=revision,
    )
    return load_result


def _source_has_quantization_config(source: str) -> bool:
    """Detect whether a local checkpoint config.json declares a quantization_config."""
    p = Path(source)
    if p.is_dir():
        cfg = read_json_if_exists(p / "config.json")
        if isinstance(cfg, dict) and cfg.get("quantization_config"):
            return True
    return False


def _from_pretrained_causal_lm(
    source: str,
    *,
    dtype: torch.dtype,
    revision: str | None = None,
    trust_remote_code: bool = False,
    device_map: str | dict[str, Any] | None = None,
) -> nn.Module:
    """Load an AutoModelForCausalLM compatible across transformers 4.x and 5.x (including multi-GPU device_map)."""
    common: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if revision is not None:
        common["revision"] = revision
    if device_map is not None:
        common["device_map"] = device_map

    try:
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **common)
    return model


def _is_sharded_or_quantized(model: nn.Module) -> bool:
    """Return True if a model uses Accelerate `hf_device_map` or in-place quantization (BnB/GPTQ/AWQ/FP8)."""
    if getattr(model, "hf_device_map", None):
        return True
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    if getattr(model, "quantization_method", None) is not None:
        return True
    base = getattr(model, "get_base_model", lambda: None)()
    if base is not None and base is not model:
        return _is_sharded_or_quantized(base)
    return False


def _prepare_eval_model(model: nn.Module, device: torch.device) -> nn.Module:
    if not _is_sharded_or_quantized(model):
        model.to(device)
    model.eval()
    for p in model.parameters():
        if p.is_floating_point() or p.is_complex():
            p.requires_grad_(False)
    return model


def _load_single_model(
    ref: ModelRef,
    *,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
    device_map: str | dict[str, Any] | None = None,
) -> nn.Module:
    """Load a full causal LM or a PEFT LoRA-wrapped causal LM onto `device`."""
    if _is_lora_ref(ref):
        base_src = _resolve_lora_base(ref)
        if not base_src:
            raise ValueError(
                f"LoRA checkpoint '{ref.raw}' does not specify base_model_name_or_path; pass an explicit base_model."
            )
        base_rev = _resolve_lora_base_revision(ref)
        eff_dm = device_map or ({"": str(device)} if _source_has_quantization_config(base_src) else None)
        base_model = _from_pretrained_causal_lm(
            base_src,
            dtype=dtype,
            revision=base_rev,
            trust_remote_code=trust_remote_code,
            device_map=eff_dm,
        )
        model = _peft_from_pretrained_verified(
            base_model,
            ref.path,
            adapter_name=_ADAPTER_SINGLE,
            revision=ref.revision,
        )
        return _prepare_eval_model(model, device)

    eff_dm = device_map or ({"": str(device)} if _source_has_quantization_config(ref.path) else None)
    model = _from_pretrained_causal_lm(
        ref.path,
        dtype=dtype,
        revision=ref.revision,
        trust_remote_code=trust_remote_code,
        device_map=eff_dm,
    )
    return _prepare_eval_model(model, device)


def _detect_lora_hot_swap(ref_a: ModelRef, ref_b: ModelRef) -> tuple[str | None, str | None, str | None]:
    """Detect whether `(ref_a, ref_b)` can share one base model via PEFT hot-swap.

    Returns `(lora_mode, shared_base_source, shared_base_revision)` where `lora_mode` is one of:
    - `"base_vs_lora"`: A is base, B is LoRA on A
    - `"lora_vs_base"`: A is LoRA on B, B is base
    - `"lora_vs_lora"`: A and B are LoRA adapters sharing the same base model and base revision
    - `None`: not eligible for single-base hot-swap (e.g. different base/revision, non-`none` bias,
      or non-empty `modules_to_save`)
    """
    a_lora = _is_lora_ref(ref_a)
    b_lora = _is_lora_ref(ref_b)

    if not a_lora and b_lora:
        if _adapter_hot_swap_incompatible(ref_b):
            return None, None, None
        base_b = _resolve_lora_base(ref_b)
        rev_a = ref_a.revision or None
        rev_b = _resolve_lora_base_revision(ref_b)
        if base_b and compare_model_identities(base_b, ref_a.path, rev_a=rev_b, rev_b=rev_a) == "same":
            return "base_vs_lora", ref_a.path, rev_a
    elif a_lora and not b_lora:
        if _adapter_hot_swap_incompatible(ref_a):
            return None, None, None
        base_a = _resolve_lora_base(ref_a)
        rev_a = _resolve_lora_base_revision(ref_a)
        rev_b = ref_b.revision or None
        if base_a and compare_model_identities(base_a, ref_b.path, rev_a=rev_a, rev_b=rev_b) == "same":
            return "lora_vs_base", ref_b.path, rev_b
    elif a_lora and b_lora:
        if _adapter_hot_swap_incompatible(ref_a) or _adapter_hot_swap_incompatible(ref_b):
            return None, None, None
        base_a = _resolve_lora_base(ref_a)
        base_b = _resolve_lora_base(ref_b)
        rev_a = _resolve_lora_base_revision(ref_a)
        rev_b = _resolve_lora_base_revision(ref_b)
        if base_a and base_b and compare_model_identities(base_a, base_b, rev_a=rev_a, rev_b=rev_b) == "same":
            return "lora_vs_lora", base_a, rev_a

    return None, None, None


@contextmanager
def _tag_load_side(side: Literal["a", "b"] | None) -> Iterator[None]:
    """Attach `_difflens_side` onto exceptions raised while loading a known model side."""
    try:
        yield
    except BaseException as exc:
        if side in ("a", "b") and getattr(exc, "_difflens_side", None) is None:
            try:
                exc._difflens_side = side
            except Exception:
                pass
        raise


class ModelHandle:
    """Lifecycle manager for Model A and Model B across lora_hot_swap, dual, and sequential modes."""

    def __init__(
        self,
        ref_a: ModelRef,
        ref_b: ModelRef,
        *,
        strategy: Strategy,
        device: torch.device,
        dtype: torch.dtype,
        trust_remote_code: bool = False,
        lora_mode: str | None = None,
        shared_base_source: str | None = None,
        shared_base_revision: str | None = None,
        on_load_side: Callable[[Literal["a", "b"]], None] | None = None,
    ) -> None:
        self.ref_a = ref_a
        self.ref_b = ref_b
        self.strategy: Strategy = strategy
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self._lora_mode = lora_mode
        self._shared_base_source = shared_base_source
        self._shared_base_revision = shared_base_revision
        self._on_load_side = on_load_side
        self._lock = threading.RLock()

        with _tag_load_side("a"):
            self.tokenizer_a: PreTrainedTokenizerBase = load_tokenizer(ref_a, trust_remote_code=trust_remote_code)
        with _tag_load_side("b"):
            self.tokenizer_b: PreTrainedTokenizerBase = load_tokenizer(ref_b, trust_remote_code=trust_remote_code)

        self._model_a: nn.Module | None = None
        self._model_b: nn.Module | None = None
        self._peft_model: Any | None = None
        self._sequential_side: Literal["a", "b"] | None = None
        self._sequential_model: nn.Module | None = None

    def set_on_load_side(self, cb: Callable[[Literal["a", "b"]], None] | None) -> None:
        self._on_load_side = cb

    def _notify_load_side(self, side: Literal["a", "b"] | None) -> None:
        cb = self._on_load_side
        if cb is not None and side in ("a", "b"):
            cb(side)

    def load_initial(self) -> None:
        """Eagerly load models for `dual` and `lora_hot_swap` strategies."""
        with self._lock, self._unload_on_failure():
            if self.strategy == "lora_hot_swap":
                self._ensure_peft_loaded()
            elif self.strategy == "dual":
                if self._model_a is None:
                    self._notify_load_side("a")
                    with _tag_load_side("a"):
                        self._model_a = _load_single_model(
                            self.ref_a,
                            device=self.device,
                            dtype=self.dtype,
                            trust_remote_code=self.trust_remote_code,
                        )
                if self._model_b is None:
                    self._notify_load_side("b")
                    with _tag_load_side("b"):
                        self._model_b = _load_single_model(
                            self.ref_b,
                            device=self.device,
                            dtype=self.dtype,
                            trust_remote_code=self.trust_remote_code,
                        )

    @contextmanager
    def _unload_on_failure(self) -> Iterator[None]:
        """Free every model of this handle when a load fails partway (for example B runs out of memory after A)."""
        try:
            yield
        except BaseException as exc:
            release_exception_frames(exc)
            self.unload()
            raise

    def _ensure_peft_loaded(self) -> Any:
        if self._peft_model is not None:
            return self._peft_model

        assert self._shared_base_source is not None
        base_side: Literal["a", "b"] | None = (
            "a" if self._lora_mode == "base_vs_lora" else ("b" if self._lora_mode == "lora_vs_base" else None)
        )
        self._notify_load_side(base_side)
        with _tag_load_side(base_side):
            base_model = _from_pretrained_causal_lm(
                self._shared_base_source,
                dtype=self.dtype,
                revision=self._shared_base_revision,
                trust_remote_code=self.trust_remote_code,
            )

        if self._lora_mode == "base_vs_lora":
            self._notify_load_side("b")
            with _tag_load_side("b"):
                peft_model = _peft_from_pretrained_verified(
                    base_model,
                    self.ref_b.path,
                    adapter_name=_ADAPTER_B,
                    revision=self.ref_b.revision,
                )
        elif self._lora_mode == "lora_vs_base":
            self._notify_load_side("a")
            with _tag_load_side("a"):
                peft_model = _peft_from_pretrained_verified(
                    base_model,
                    self.ref_a.path,
                    adapter_name=_ADAPTER_A,
                    revision=self.ref_a.revision,
                )
        elif self._lora_mode == "lora_vs_lora":
            self._notify_load_side("a")
            with _tag_load_side("a"):
                peft_model = _peft_from_pretrained_verified(
                    base_model,
                    self.ref_a.path,
                    adapter_name=_ADAPTER_A,
                    revision=self.ref_a.revision,
                )
            self._notify_load_side("b")
            with _tag_load_side("b"):
                _peft_load_adapter_verified(
                    peft_model,
                    self.ref_b.path,
                    adapter_name=_ADAPTER_B,
                    revision=self.ref_b.revision,
                )
        else:
            raise RuntimeError(f"Unexpected lora_mode: {self._lora_mode}")

        self._peft_model = _prepare_eval_model(peft_model, self.device)
        return self._peft_model

    def _ensure_sequential_side(self, side: Literal["a", "b"]) -> nn.Module:
        if self._sequential_side == side and self._sequential_model is not None:
            return self._sequential_model

        if self._sequential_model is not None:
            self._sequential_model = None
            self._sequential_side = None
            empty_device_cache(self.device)

        ref = self.ref_a if side == "a" else self.ref_b
        self._notify_load_side(side)
        with self._unload_on_failure(), _tag_load_side(side):
            self._sequential_model = _load_single_model(
                ref,
                device=self.device,
                dtype=self.dtype,
                trust_remote_code=self.trust_remote_code,
            )
        self._sequential_side = side
        return self._sequential_model

    @contextmanager
    def use_model(self, side: Literal["a", "b"]) -> Iterator[nn.Module]:
        """Yield Model A or Model B in eval mode under `torch.no_grad()` and re-entrant lock."""
        with self._lock:
            if self.strategy == "lora_hot_swap":
                self.load_initial()
                peft_model = self._peft_model
                assert peft_model is not None
                is_base = (self._lora_mode == "base_vs_lora" and side == "a") or (
                    self._lora_mode == "lora_vs_base" and side == "b"
                )
                if is_base:
                    with torch.no_grad(), peft_model.disable_adapter():
                        yield peft_model
                else:
                    adapter_name = _ADAPTER_B if (self._lora_mode == "base_vs_lora" or side == "b") else _ADAPTER_A
                    peft_model.set_adapter(adapter_name)
                    with torch.no_grad():
                        yield peft_model
                return

            if self.strategy == "dual":
                self.load_initial()
                model = self._model_a if side == "a" else self._model_b
                assert model is not None
                with torch.no_grad():
                    yield model
                return

            # sequential
            model = self._ensure_sequential_side(side)
            with torch.no_grad():
                yield model

    def get_tokenizer(self, side: Literal["a", "b"]) -> PreTrainedTokenizerBase:
        return self.tokenizer_a if side == "a" else self.tokenizer_b

    def unload(self) -> None:
        """Unload all active models and clear CUDA/MPS caches."""
        with self._lock:
            self._model_a = None
            self._model_b = None
            self._peft_model = None
            self._sequential_model = None
            self._sequential_side = None
            empty_device_cache(self.device)


def load_model_pair(
    ref_a: ModelRef,
    ref_b: ModelRef,
    *,
    dtype: str = "auto",
    device: str | None = None,
    gpu_index: int | None = None,
    sequential: bool = False,
    trust_remote_code: bool = False,
    eager: bool = True,
    on_load_side: Callable[[Literal["a", "b"]], None] | None = None,
    on_download_progress: Callable[[Literal["a", "b"], int, int | None], None] | None = None,
) -> ModelHandle:
    """Create a `ModelHandle` selecting `lora_hot_swap`, `dual`, or `sequential`."""
    resolved_device = resolve_device(device=device, gpu_index=gpu_index)
    resolved_dtype = resolve_dtype(dtype=dtype, device=resolved_device)

    if on_download_progress is not None:
        from difflens.engine.hub_download import ensure_side_downloaded

        for side_key, ref in (("a", ref_a), ("b", ref_b)):
            side_lit: Literal["a", "b"] = "a" if side_key == "a" else "b"
            with _tag_load_side(side_lit):
                did_download = ensure_side_downloaded(
                    ref,
                    on_progress=lambda dl, tot, s=side_lit: on_download_progress(s, dl, tot),
                    trust_remote_code=trust_remote_code,
                )
            if did_download and on_load_side is not None:
                on_load_side(side_lit)

    lora_mode, shared_base, shared_base_rev = _detect_lora_hot_swap(ref_a, ref_b)
    if sequential:
        strategy: Strategy = "sequential"
    elif lora_mode is not None:
        strategy = "lora_hot_swap"
    else:
        strategy = "dual"

    handle = ModelHandle(
        ref_a=ref_a,
        ref_b=ref_b,
        strategy=strategy,
        device=resolved_device,
        dtype=resolved_dtype,
        trust_remote_code=trust_remote_code,
        lora_mode=lora_mode if strategy == "lora_hot_swap" else None,
        shared_base_source=shared_base if strategy == "lora_hot_swap" else None,
        shared_base_revision=shared_base_rev if strategy == "lora_hot_swap" else None,
        on_load_side=on_load_side,
    )
    if eager:
        handle.load_initial()
    return handle
