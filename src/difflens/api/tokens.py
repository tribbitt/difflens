"""Routes for one prompt or one token of a run. Some of them need a loaded engine."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from difflens.api.common import find_prompt, load_run_or_404, verify_token
from difflens.api.live_engine import free_device_cache, unload_engine_locked, use_live_engine
from difflens.prompts import (
    parse_token_ref,
)
from difflens.schemas import (
    PromptDiffResult,
    RunBundle,
)

router = APIRouter(dependencies=[Depends(verify_token)])


class RebranchRequest(BaseModel):
    forced_token_id: int
    max_new_tokens: int = 64
    attach: bool = True


def _parse_token_ref_or_400(token_ref: str) -> tuple[str, Literal["a", "b"], int]:
    try:
        return parse_token_ref(token_ref)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_token_pos(
    prompt_result: PromptDiffResult,
    side: Literal["a", "b"],
    pos: int,
    *,
    allow_end: bool = False,
) -> None:
    if pos < 0:
        raise HTTPException(status_code=400, detail=f"token_pos={pos} must be non-negative")
    comp_ids = (
        prompt_result.completion_token_ids_b
        if side == "b" and prompt_result.completion_token_ids_b
        else prompt_result.completion_token_ids_a
    )
    if comp_ids:
        upper = len(comp_ids) if allow_end else len(comp_ids) - 1
        if pos > upper:
            raise HTTPException(
                status_code=400,
                detail=f"token_pos={pos} out of range for completion length {len(comp_ids)}",
            )
    elif prompt_result.lockstep_tokens:
        max_pos = max(t.pos for t in prompt_result.lockstep_tokens)
        upper = max_pos + 1 if allow_end else max_pos
        if pos > upper:
            raise HTTPException(
                status_code=400,
                detail=f"token_pos={pos} out of range (max {upper})",
            )
    elif pos > 0:
        raise HTTPException(
            status_code=400,
            detail=f"token_pos={pos} out of range for empty completion",
        )


def _check_forced_token_bounds(
    forced_token_id: int,
    bundle: RunBundle,
    engine: Any | None = None,
) -> None:
    if forced_token_id < 0:
        raise HTTPException(
            status_code=400,
            detail=f"forced_token_id={forced_token_id} must be non-negative",
        )
    vocab_limits: list[int] = []
    if bundle.preflight is not None:
        if bundle.preflight.model_a.vocab_size:
            vocab_limits.append(int(bundle.preflight.model_a.vocab_size))
        if bundle.preflight.model_b.vocab_size:
            vocab_limits.append(int(bundle.preflight.model_b.vocab_size))
    handle = getattr(engine, "_handle", None) if engine is not None else None
    if handle is not None:
        for tok_attr in ("tokenizer_a", "tokenizer_b"):
            tok = getattr(handle, tok_attr, None)
            if tok is not None:
                vsz = getattr(tok, "vocab_size", None)
                try:
                    tlen = len(tok)
                    if isinstance(tlen, int) and tlen > 0:
                        vsz = max(int(vsz or 0), tlen)
                except Exception:
                    pass
                if isinstance(vsz, int) and vsz > 0:
                    vocab_limits.append(vsz)
    if vocab_limits and forced_token_id >= min(vocab_limits):
        raise HTTPException(
            status_code=400,
            detail=f"forced_token_id={forced_token_id} out of range for vocab size {min(vocab_limits)}",
        )


@router.get("/api/runs/{run_id}/prompts/{prompt_id:path}/rollouts")
def api_get_prompt_rollouts(request: Request, run_id: str, prompt_id: str) -> dict[str, Any]:
    store = request.app.state.store
    try:
        rollouts = store.load_rollouts(run_id, prompt_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Prompt '{prompt_id}' not found in run '{run_id}'") from exc
    return {"run_id": run_id, "prompt_id": prompt_id, "rollouts": rollouts}


@router.get("/api/runs/{run_id}/prompts/{prompt_id:path}")
def api_get_prompt(request: Request, run_id: str, prompt_id: str) -> dict[str, Any]:
    store = request.app.state.store
    try:
        return store.load_prompt(run_id, prompt_id).model_dump()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Prompt '{prompt_id}' not found in run '{run_id}'") from exc


@router.get("/api/runs/{run_id}/tokens/{token_ref:path}/internals")
def api_get_token_internals(request: Request, run_id: str, token_ref: str) -> dict[str, Any]:
    prompt_id, side, pos = _parse_token_ref_or_400(token_ref)

    bundle = load_run_or_404(request.app.state.store, run_id)
    prompt_result = find_prompt(bundle, prompt_id)

    if token_ref in prompt_result.internals:
        return prompt_result.internals[token_ref].model_dump()

    for cached in prompt_result.internals.values():
        if cached.side == side and cached.token_pos == pos:
            return cached.model_dump()

    _validate_token_pos(prompt_result, side, pos, allow_end=False)

    internals = use_live_engine(
        request.app,
        bundle,
        lambda engine: engine.compute_internals_for_prompt(prompt_result, pos, side=side),
        allow_attach=True,
        missing_detail="Live worker needed to compute internals for this uncached token",
    )

    # Patch only the new token's internals directly into run.json so neither concurrent
    # annotations nor any pre-existing legacy internals entries are modified on disk.
    request.app.state.store.save_token_internals(run_id, prompt_id, token_ref, internals)
    return internals.model_dump()


@router.post("/api/runs/{run_id}/tokens/{token_ref:path}/rebranch")
def api_rebranch_token(request: Request, run_id: str, token_ref: str, req: RebranchRequest) -> dict[str, Any]:
    prompt_id, side, pos = _parse_token_ref_or_400(token_ref)

    if req.max_new_tokens < 1:
        raise HTTPException(status_code=400, detail="max_new_tokens must be >= 1")

    bundle = load_run_or_404(request.app.state.store, run_id)
    prompt_result = find_prompt(bundle, prompt_id)
    _validate_token_pos(prompt_result, side, pos, allow_end=True)
    _check_forced_token_bounds(req.forced_token_id, bundle)

    def _rebranch(engine: Any) -> Any:
        _check_forced_token_bounds(req.forced_token_id, bundle, engine=engine)
        return engine.rebranch(prompt_result, pos, req.forced_token_id, max_new_tokens=req.max_new_tokens, side=side)

    result = use_live_engine(
        request.app,
        bundle,
        _rebranch,
        allow_attach=req.attach,
        missing_detail="Live local DiffEngine worker is required for Edit & Re-branch",
    )
    return result.model_dump()


@router.get("/api/runs/{run_id}/tokens/{token_ref:path}/snippet")
def api_token_snippet(request: Request, run_id: str, token_ref: str) -> dict[str, str]:
    from difflens.engine.snippets import generate_repro_snippet

    prompt_id, side, pos = _parse_token_ref_or_400(token_ref)

    bundle = load_run_or_404(request.app.state.store, run_id)
    prompt_result = find_prompt(bundle, prompt_id)
    _validate_token_pos(prompt_result, side, pos, allow_end=False)
    try:
        snippet = generate_repro_snippet(bundle, prompt_result, pos, side=side)
    except (IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"token_ref": token_ref, "snippet": snippet}


@router.post("/api/worker/unload")
def api_worker_unload(request: Request) -> dict[str, Any]:
    with request.app.state.engine_lock:
        unloaded = unload_engine_locked(request.app)
        free_device_cache()
    if unloaded:
        return {"unloaded": True}
    return {"unloaded": False, "message": "No active worker loaded"}
