"""Free-run text generation and tokenization helpers for DiffEngine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from transformers import GenerationConfig, PreTrainedTokenizerBase

from difflens.checks import detect_loop
from difflens.engine.hooks import ModelAccessor, _unwrap_peft_model, input_vocab_size
from difflens.schemas import SamplingConfig


@dataclass
class _GenOutput:
    text: str
    token_ids: list[int]
    stop_reason: Literal["eos", "max_tokens", "loop", "unknown"]


@dataclass
class _PromptSideGen:
    primary: _GenOutput
    all_outputs: list[_GenOutput]


def _decode_single_token(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    try:
        return str(tokenizer.decode([int(token_id)], skip_special_tokens=False))
    except Exception:
        return f"<id:{token_id}>"


def _ensure_nonempty_prompt_ids(prompt_ids: list[int], tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Ensure prompt token IDs are non-empty, falling back to BOS/EOS/0."""
    if prompt_ids:
        return prompt_ids
    bos = getattr(tokenizer, "bos_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    fallback_id = bos if isinstance(bos, int) else (eos if isinstance(eos, int) else 0)
    return [int(fallback_id)]


def _token_id_limit(model: nn.Module) -> int:
    """Return the first token ID that `model` cannot use as input."""
    vocab_size = ModelAccessor(model).vocab_size
    rows = input_vocab_size(model)
    return vocab_size if rows is None else min(vocab_size, rows)


def _collect_eos_ids(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> set[int]:
    ids: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    ids.add(x)
    return ids


@contextmanager
def _generation_config_override(model: nn.Module, config: GenerationConfig) -> Iterator[None]:
    """Replace the model's own `generation_config` while `generate()` runs.

    `generate()` fills in values from the model's own config, even when the caller passes a config.
    transformers 4.50 to 4.57 also does this for each passed value that equals the global default, so
    `do_sample=False` turns into the `do_sample=True` of the model. The only safe way to give A and B
    the same settings is to hide their own configs during the call.
    """
    base = _unwrap_peft_model(model)
    # A PEFT wrapper copies its own attribute to the base model at the start of `generate()`
    targets = [model] if base is model else [model, base]
    saved = [("generation_config" in vars(t), vars(t).get("generation_config")) for t in targets]
    try:
        for t in targets:
            t.generation_config = config
        yield
    finally:
        for t, (was_set, previous) in zip(targets, saved):
            if was_set:
                t.generation_config = previous
            else:
                vars(t).pop("generation_config", None)


def _build_generation_config(
    sampling: SamplingConfig,
    *,
    pad_token_id: int,
    eos_token_id: int | list[int] | None,
) -> GenerationConfig:
    """Build the generation settings that both models get, with every sampling filter set explicitly."""
    if sampling.mode == "sampled":
        mode_kwargs: dict[str, Any] = {
            "do_sample": True,
            "temperature": max(float(sampling.temperature), 1e-5),
            "top_p": float(sampling.top_p),
            "top_k": int(sampling.top_k) if sampling.top_k is not None else 0,  # `None` -> 50 in transformers
            "min_p": float(sampling.min_p) if sampling.min_p is not None else None,
        }
    else:
        mode_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "min_p": None}
    return GenerationConfig(
        **mode_kwargs,
        typical_p=None,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        max_new_tokens=int(sampling.max_new_tokens),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
    )


def _generate_one(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    sampling: SamplingConfig,
    device: torch.device,
    sample_idx: int = 0,
) -> _GenOutput:
    """Run greedy or deterministic sampled generation from exact raw token IDs."""
    prompt_ids = _ensure_nonempty_prompt_ids(prompt_ids, tokenizer)
    vocab_limit = input_vocab_size(model)
    if vocab_limit is not None and max(prompt_ids) >= vocab_limit:
        raise ValueError(
            f"Prompt token ID {max(prompt_ids)} is outside the model's {vocab_limit}-row input embedding. "
            "The tokenizer has tokens that the model was never resized for."
        )
    # Respect multi-GPU device_map='auto' input embedding device if present
    input_dev = device
    if getattr(model, "hf_device_map", None):
        try:
            input_dev = ModelAccessor(model).input_device
        except Exception:
            input_dev = device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=input_dev)
    attention_mask = torch.ones_like(input_ids)

    eos_ids = _collect_eos_ids(model, tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = next(iter(eos_ids), 0)
    eos_cfg: int | list[int] | None = (sorted(eos_ids) if len(eos_ids) > 1 else next(iter(eos_ids))) if eos_ids else None

    if sampling.mode == "sampled":
        seed = int(sampling.seed) + int(sample_idx)
        torch.manual_seed(seed)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    gen_cfg = _build_generation_config(sampling, pad_token_id=int(pad_id), eos_token_id=eos_cfg)

    with torch.no_grad(), _generation_config_override(model, gen_cfg):
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )

    gen_ids = [int(x) for x in out[0, len(prompt_ids) :].tolist()]
    text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))

    hit_eos = bool(gen_ids and gen_ids[-1] in eos_ids)
    hit_limit = (not hit_eos) and len(gen_ids) >= sampling.max_new_tokens
    if detect_loop(text, hit_token_limit=hit_limit):
        stop_reason: Literal["eos", "max_tokens", "loop", "unknown"] = "loop"
    elif hit_eos:
        stop_reason = "eos"
    elif hit_limit:
        stop_reason = "max_tokens"
    else:
        stop_reason = "eos"

    return _GenOutput(text=text, token_ids=gen_ids, stop_reason=stop_reason)


def _generate_for_prompt(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    sampling: SamplingConfig,
    device: torch.device,
) -> _PromptSideGen:
    num_samples = max(1, int(sampling.k)) if sampling.mode == "sampled" else 1
    outputs = [_generate_one(model, tokenizer, prompt_ids, sampling, device, sample_idx=i) for i in range(num_samples)]
    return _PromptSideGen(primary=outputs[0], all_outputs=outputs)
