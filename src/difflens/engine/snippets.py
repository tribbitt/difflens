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
    base_kwargs: list[str] = []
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
    if internals is not None:
        tok_a_id: int | None = int(internals.token_a_id)
        tok_b_id: int | None = int(internals.token_b_id)
    elif 0 <= pos < len(prompt_result.lockstep_tokens):
        td = prompt_result.lockstep_tokens[pos]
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

    return f"""# DiffLens repro: prompt_id={safe_prompt_id} @ token {pos} (side={safe_side})
# Prompt: {safe_prompt_preview}
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
{peft_import}
PROMPT_ID = {safe_prompt_id}
PROMPT_PREVIEW = {safe_prompt_preview}
PREFIX_IDS = {prefix_ids!r}
TOK_A_ID, TOK_B_ID = {tok_a_id!r}, {tok_b_id!r}

tokenizer = {tok_expr}
model_a = {load_a}.eval()
model_b = {load_b}.eval()

def trace_layers(model, ids):
    from difflens.engine.hooks import ModelAccessor, capture_position_trace, clamp_token_ids, project_to_vocab

    ids, _ = clamp_token_ids(model, tokenizer, ids)  # a model can lack tokens that the other model added
    acc = ModelAccessor(model)
    tr = capture_position_trace(model, torch.tensor([ids]), target_pos=len(ids) - 1, accessor=acc)
    lens = [project_to_vocab(acc, r) for r in tr.layer_residuals]
    return tr.final_logits, tr.layer_residuals, lens

logits_a, res_a, lens_a = trace_layers(model_a, PREFIX_IDS)
logits_b, res_b, lens_b = trace_layers(model_b, PREFIX_IDS)
tok_a = TOK_A_ID if TOK_A_ID is not None else int(logits_a.argmax())
if TOK_B_ID is not None and TOK_B_ID != tok_a:
    tok_b = TOK_B_ID
else:
    cand_b = int(logits_b.argmax())
    tok_b = cand_b if cand_b != tok_a else int(logits_b.topk(min(2, logits_b.shape[-1])).indices[-1])
print(f"Comparing A={{tokenizer.decode([tok_a])!r}} vs B={{tokenizer.decode([tok_b])!r}} at pos {pos}")
for l, (ra, rb, la, lb) in enumerate(zip(res_a, res_b, lens_a, lens_b)):
    d_logit = (lb[tok_b] - lb[tok_a]) - (la[tok_b] - la[tok_a])
    l2 = float((rb - ra).norm().item()) if ra.shape == rb.shape else abs(float(rb.norm().item()) - float(ra.norm().item()))
    print(f"L{{l:02d}}: delta_logit={{d_logit:+.3f}}  residual_L2={{l2:.4f}}")

# Optional nnsight equivalent:
# from nnsight import LanguageModel
# lm = LanguageModel({safe_model_b_path})
# with lm.trace(PREFIX_IDS):
#     h = [layer.output[0][0, -1].save() for layer in lm.model.layers]
"""
