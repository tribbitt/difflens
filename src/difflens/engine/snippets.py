"""Self-contained PyTorch / HuggingFace reproduction snippet generator."""

from __future__ import annotations

import json
from typing import Literal

from difflens.schemas import PromptDiffResult, RunBundle

_DTYPE_EXPR_MAP: dict[str, str] = {
    "torch.bfloat16": "torch.bfloat16",
    "bfloat16": "torch.bfloat16",
    "bf16": "torch.bfloat16",
    "torch.float16": "torch.float16",
    "float16": "torch.float16",
    "fp16": "torch.float16",
    "torch.float32": "torch.float32",
    "float32": "torch.float32",
    "fp32": "torch.float32",
}


def _safe_str(value: str) -> str:
    """Serialize any user/model string as an ASCII-escaped JSON/Python literal (no raw CR/LF)."""
    return json.dumps(str(value), ensure_ascii=True)


def _resolve_dtype_expr(bundle: RunBundle) -> str | None:
    raw = bundle.metadata.get("dtype")
    if not raw:
        return None
    return _DTYPE_EXPR_MAP.get(str(raw).strip().lower())


def _model_loader_expr(
    path: str,
    is_lora: bool,
    base_model: str | None,
    revision: str | None,
    dtype_expr: str | None,
    trust_remote_code: bool = False,
) -> str:
    base_kwargs: list[str] = ['device_map="auto"']
    if dtype_expr is not None:
        base_kwargs.append(f"torch_dtype={dtype_expr}")
    if trust_remote_code:
        base_kwargs.append("trust_remote_code=True")

    if is_lora and base_model:
        base_args = ", ".join([_safe_str(base_model), *base_kwargs])
        peft_args = [f"AutoModelForCausalLM.from_pretrained({base_args})", _safe_str(path)]
        if revision is not None:
            peft_args.append(f"revision={_safe_str(revision)}")
        return f"PeftModel.from_pretrained({', '.join(peft_args)})"

    args = [_safe_str(path), *base_kwargs]
    if revision is not None:
        args.append(f"revision={_safe_str(revision)}")
    return f"AutoModelForCausalLM.from_pretrained({', '.join(args)})"


def generate_repro_snippet(
    bundle: RunBundle,
    prompt_result: PromptDiffResult,
    token_pos: int,
    side: Literal["a", "b"] = "b",
) -> str:
    """Generate a self-contained ~40-line Python script reproducing Delta Logit Lens & layer shift."""
    completion_ids = (
        prompt_result.completion_token_ids_b
        if side == "b" and prompt_result.completion_token_ids_b
        else prompt_result.completion_token_ids_a
    )
    prompt_ids = (
        (prompt_result.prompt_token_ids_a or prompt_result.prompt_token_ids)
        if side == "a"
        else (prompt_result.prompt_token_ids_b or prompt_result.prompt_token_ids)
    )
    pos = int(token_pos)
    prefix_ids = [int(t) for t in (prompt_ids + completion_ids[:pos])]

    token_ref = f"{prompt_result.prompt_id}.{side}.t{pos}"
    internals = prompt_result.internals.get(token_ref)
    side_tokens = prompt_result.tokens_for_side(side)
    if internals is not None:
        tok_a_id: int | None = int(internals.token_a_id)
        tok_b_id: int | None = int(internals.token_b_id)
    elif 0 <= pos < len(side_tokens):
        td = side_tokens[pos]
        tok_a_id = int(td.top1_id_a)
        if td.top1_id_a != td.top1_id_b:
            tok_b_id = int(td.top1_id_b)
        else:
            runner_up = next(
                (int(c.token_id) for c in td.top_k_b if int(c.token_id) != tok_a_id),
                next(
                    (int(c.token_id) for c in td.top_k_a if int(c.token_id) != tok_a_id),
                    None,
                ),
            )
            tok_b_id = runner_up
    else:
        tok_a_id = None
        tok_b_id = None

    uses_peft = bundle.model_a.is_lora or bundle.model_b.is_lora
    peft_import = "from peft import PeftModel\n" if uses_peft else ""
    dtype_expr = _resolve_dtype_expr(bundle)

    trust_remote_code = bool((bundle.metadata or {}).get("trust_remote_code", False))
    load_a = _model_loader_expr(
        bundle.model_a.path,
        bundle.model_a.is_lora,
        bundle.model_a.base_model,
        bundle.model_a.revision,
        dtype_expr,
        trust_remote_code=trust_remote_code,
    )
    load_b = _model_loader_expr(
        bundle.model_b.path,
        bundle.model_b.is_lora,
        bundle.model_b.base_model,
        bundle.model_b.revision,
        dtype_expr,
        trust_remote_code=trust_remote_code,
    )

    tok_source = bundle.model_a.base_model or bundle.model_a.path
    tok_args = [_safe_str(tok_source)]
    if not bundle.model_a.is_lora and bundle.model_a.revision is not None:
        tok_args.append(f"revision={_safe_str(bundle.model_a.revision)}")
    if trust_remote_code:
        tok_args.append("trust_remote_code=True")
    tok_expr = f"AutoTokenizer.from_pretrained({', '.join(tok_args)})"

    safe_prompt_id = _safe_str(prompt_result.prompt_id)
    safe_side = _safe_str(side)
    safe_prompt_preview = _safe_str(prompt_result.prompt_text[:120])
    safe_model_b_path = _safe_str(bundle.model_b.path)

    return f"""# DiffLens v2 standalone repro: prompt_id={safe_prompt_id} @ token {pos} (side={safe_side})
# Prompt: {safe_prompt_preview}
import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
{peft_import}
PROMPT_ID = {safe_prompt_id}
PROMPT_PREVIEW = {safe_prompt_preview}
PREFIX_IDS = {prefix_ids!r}
TOK_A_ID, TOK_B_ID = {tok_a_id!r}, {tok_b_id!r}

tokenizer = {tok_expr}
model_a = {load_a}.eval()
model_b = {load_b}.eval()

@torch.no_grad()
def next_token_logprobs(model, ids):
    emb = model.get_input_embeddings().weight
    vocab_limit = int(emb.shape[0])
    safe_ids = [t if 0 <= t < vocab_limit else 0 for t in ids]
    inp = torch.tensor([safe_ids], dtype=torch.long, device=emb.device)
    logits = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
    return logits, F.log_softmax(logits, dim=-1)

logits_a, log_pa = next_token_logprobs(model_a, PREFIX_IDS)
logits_b, log_pb = next_token_logprobs(model_b, PREFIX_IDS)
pa, pb = log_pa.exp(), log_pb.exp()
v = min(pa.shape[-1], pb.shape[-1])
kl_ab = float((pa[:v] * (log_pa[:v] - log_pb[:v])).sum().clamp(min=0.0))
kl_ba = float((pb[:v] * (log_pb[:v] - log_pa[:v])).sum().clamp(min=0.0))
log_m = torch.logaddexp(log_pa[:v], log_pb[:v]) - math.log(2.0)
js = float(0.5 * ((pa[:v] * (log_pa[:v] - log_m)).sum() + (pb[:v] * (log_pb[:v] - log_m)).sum()).clamp(min=0.0))
h_a = float(-(pa * log_pa).sum())
h_b = float(-(pb * log_pb).sum())
print(f"pos={pos}: KL(A||B)={{kl_ab:.4f}} KL(B||A)={{kl_ba:.4f}} JS={{js:.4f}} H(A)={{h_a:.3f}} H(B)={{h_b:.3f}} dH={{h_b-h_a:+.3f}} nats")

tok_a = TOK_A_ID if TOK_A_ID is not None else int(logits_a.argmax())
tok_b = TOK_B_ID if (TOK_B_ID is not None and TOK_B_ID != tok_a) else int(logits_b.argmax())
p_at = lambda probs, idx: float(probs[idx]) if 0 <= idx < len(probs) else 0.0
print(f"A={{tokenizer.decode([tok_a])!r}} (pA={{p_at(pa, tok_a):.4f}}, pB={{p_at(pb, tok_a):.4f}}) vs B={{tokenizer.decode([tok_b])!r}} (pA={{p_at(pa, tok_b):.4f}}, pB={{p_at(pb, tok_b):.4f}})")

# Counterfactual rebranch: force tok_b (or tok_a) and compare greedy continuations
# for name, m in (("A", model_a), ("B", model_b)):
#     dev = m.get_input_embeddings().weight.device
#     out = m.generate(torch.tensor([PREFIX_IDS + [tok_b]], device=dev), max_new_tokens=64, do_sample=False)
#     print(name, tokenizer.decode(out[0, len(PREFIX_IDS):], skip_special_tokens=True))

# Optional nnsight equivalent:
# from nnsight import LanguageModel
# lm = LanguageModel({safe_model_b_path})
# with lm.trace(PREFIX_IDS):
#     h = [layer.output[0][0, -1].save() for layer in lm.model.layers]
"""
