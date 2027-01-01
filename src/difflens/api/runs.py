"""Routes for runs: start, follow, stop, read, annotate, pin, and export."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from difflens.api.common import find_prompt, load_run_or_404, printable, run_lookup, verify_token
from difflens.api.live_engine import unload_engine_locked
from difflens.export_html import export_run_html
from difflens.measures import parse_measure
from difflens.prompts import (
    check_from_shorthand,
    load_suite_checked,
    pin_to_suite_file,
    prompt_item_from_result,
)
from difflens.schemas import (
    Annotation,
    DiffLensConfig,
    PromptItem,
    RunBundle,
    SamplingConfig,
    ThresholdConfig,
)

router = APIRouter(dependencies=[Depends(verify_token)])


class DiffJobRequest(BaseModel):
    model_a: str
    model_b: str
    base_model: str | None = None
    suite: str | None = None
    from_run: str | None = None
    only_regressions: bool = False
    dtype: str | None = None
    gpu_index: int | None = None
    sequential: bool = False
    force: bool = False
    top_n_internals: int = 5
    bidirectional: bool = True
    parity_mode: bool = False
    trust_remote_code: bool = False
    fp_a: str | None = None
    fp_b: str | None = None
    sampling: SamplingConfig | None = None
    thresholds: ThresholdConfig | None = None
    measures: list[dict[str, Any]] | None = None
    metrics: list[dict[str, Any]] | None = None


class ResultsDiffRequest(BaseModel):
    results_a_path: str = Field(min_length=1)
    results_b_path: str = Field(min_length=1)
    suite_path: str | None = None
    thresholds: ThresholdConfig | None = None
    measures: list[dict[str, Any]] | None = None
    metrics: list[dict[str, Any]] | None = None
    run_id: str | None = Field(default=None, max_length=128)


class AnnotationCreateRequest(BaseModel):
    prompt_id: str
    label: Literal["expected_change", "regression", "noise", "investigate", "other"] = "expected_change"
    note: str = ""
    author: str = "user"


class AnnotationUpdateRequest(BaseModel):
    label: Literal["expected_change", "regression", "noise", "investigate", "other"] | None = None
    note: str | None = None
    author: str | None = None


class PinRequest(BaseModel):
    prompt_id: str
    suite_path: str = "difflens.yaml"
    tag: Literal["target", "guard", "neutral"] | None = None
    check: str | None = None


class ScoresRequest(BaseModel):
    scores: list[dict[str, Any]]


def _load_suite_or_400(path: str) -> tuple[list[PromptItem], DiffLensConfig | None, str]:
    try:
        return load_suite_checked(path)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=printable(f"Invalid suite '{path}': {exc}")) from exc


def _merge_settings(base: BaseModel, suite: BaseModel | None, typed: BaseModel | None) -> dict[str, Any]:
    """Put the settings of a suite over `base`, and then those that the request names."""
    merged = base.model_dump()
    if suite is not None:
        merged |= suite.model_dump()
    if typed is not None:
        merged |= typed.model_dump(exclude_unset=True)
    return type(base).model_validate(merged).model_dump()


@router.get("/api/runs")
def api_list_runs(request: Request, limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    return {"runs": request.app.state.store.list_run_summaries(limit=limit)}


@router.post("/api/runs/diff", status_code=status.HTTP_202_ACCEPTED)
def api_start_diff(request: Request, req: DiffJobRequest) -> dict[str, Any]:
    from difflens.jobs import start_async_diff_job
    from difflens.specs import parse_model_ref

    for label, raw_ref in (("model_a", req.model_a), ("model_b", req.model_b)):
        try:
            parsed = parse_model_ref(raw_ref, base_model=req.base_model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=printable(f"Invalid {label}: {exc}")) from exc
        if parsed.kind in {"endpoint", "mlx"}:
            raise HTTPException(
                status_code=400,
                detail=f"{label} uses '{parsed.kind}' backend, which is run via `difflens diff` on the CLI rather than the local GPU job runner.",
            )

    # The live engine holds a GPU lease that the new run needs.
    with request.app.state.engine_lock:
        if request.app.state.active_engine is not None:
            unload_engine_locked(request.app)

    suite_cfg: DiffLensConfig | None = None
    suite_prompts: list[PromptItem] = []
    if req.suite:
        suite_prompts, suite_cfg, suite_source = _load_suite_or_400(req.suite)

    params = req.model_dump(exclude_none=True)
    if req.metrics and not req.measures:
        params["measures"] = params.pop("metrics")
    if req.from_run:
        prev = load_run_or_404(request.app.state.store, req.from_run)
        sampling, thresholds = prev.sampling, prev.thresholds
        from_suite = {item.id: item for item in suite_prompts}
        selected = [p for p in prev.prompts if not req.only_regressions or p.check_delta == "pass->fail"]
        prompts = [from_suite[p.prompt_id] if p.prompt_id in from_suite else prompt_item_from_result(p) for p in selected]
        params["prompts"] = [item.model_dump() for item in prompts]
        params["suite_source"] = f"from_run:{req.from_run}{':regressions' if req.only_regressions else ''}"
    else:
        sampling, thresholds = SamplingConfig(), ThresholdConfig()
        params.setdefault("dtype", "bf16")
        if req.suite:
            params["prompts"] = [item.model_dump() for item in suite_prompts]
            params["suite_source"] = suite_source
    params["sampling"] = _merge_settings(sampling, suite_cfg and suite_cfg.sampling, req.sampling)
    params["thresholds"] = _merge_settings(thresholds, suite_cfg and suite_cfg.thresholds, req.thresholds)

    try:
        bundle = start_async_diff_job(params, store=request.app.state.store)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc
    return bundle.model_dump()


@router.post("/api/runs/results-diff")
def api_results_diff(request: Request, req: ResultsDiffRequest) -> dict[str, Any]:
    from difflens.results_diff import run_results_diff

    thresholds = req.thresholds
    if req.suite_path:
        _, suite_cfg, _ = _load_suite_or_400(req.suite_path)
        if thresholds is None and suite_cfg is not None:
            thresholds = suite_cfg.thresholds
    try:
        bundle = run_results_diff(
            req.results_a_path,
            req.results_b_path,
            suite_path=req.suite_path or None,
            thresholds=thresholds,
            run_id=req.run_id,
            measures=req.measures or req.metrics,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=printable(exc)) from exc
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc

    try:
        # The same two files give the same run ID, and that run can have measures already.
        wanted = bundle.measures
        request.app.state.store.save_run(bundle)
        bundle, _ = request.app.state.store.attach_measures_on_reuse(bundle.run_id, wanted)
    except UnicodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"The results contain text that is not valid Unicode: {printable(exc)}",
        ) from exc
    except ValueError as exc:  # invalid run_id
        raise HTTPException(status_code=400, detail=printable(exc)) from exc
    return bundle.model_dump()


@router.get("/api/runs/{run_id}")
def api_get_run(request: Request, run_id: str) -> dict[str, Any]:
    bundle = load_run_or_404(request.app.state.store, run_id)
    out = bundle.model_dump()
    out["metrics"] = out.get("measures", [])
    return out


@router.get("/api/runs/{run_id}/manifest")
def api_get_run_manifest(request: Request, run_id: str) -> dict[str, Any]:
    with run_lookup(run_id):
        return request.app.state.store.load_manifest(run_id)


@router.get("/api/runs/{run_id}/search")
def api_search_prompts(
    request: Request,
    run_id: str,
    q: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=2000),
) -> dict[str, Any]:
    with run_lookup(run_id):
        matches = request.app.state.store.search_prompts(run_id, q, limit=limit)
    return {"run_id": run_id, "query": q, "prompts": matches, "count": len(matches)}


@router.get("/api/runs/{run_id}/weights")
def api_get_weights(request: Request, run_id: str) -> dict[str, Any]:
    with run_lookup(run_id):
        data = request.app.state.store.load_weights_diff(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"No weight diff stored for run '{run_id}'")
    return data


@router.get("/api/runs/{run_id}/status")
def api_run_status(request: Request, run_id: str) -> dict[str, Any]:
    from difflens.jobs import get_job_status

    with run_lookup(run_id):
        return get_job_status(run_id, store=request.app.state.store)


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


_PROMPT_EVENT_FIELDS = (
    "prompt_id",
    "tag",
    "category",
    "check_delta",
    "confident_flips",
    "mean_kl",
    "max_kl",
    "triage_score",
)


@router.get("/api/runs/{run_id}/events")
async def api_run_events(run_id: str, request: Request) -> StreamingResponse:
    from difflens.jobs import get_job_status

    store = request.app.state.store
    # Check that the run exists before the stream opens. This reads run.json only if the small status file is missing or old.
    with run_lookup(run_id):
        store.read_status(run_id)

    async def event_stream():
        seen_prompts: set[str] = set()
        last_progress = ""
        while not request.app.state.is_closing:
            if await request.is_disconnected():
                break
            try:
                await asyncio.to_thread(get_job_status, run_id, store)
                st = await asyncio.to_thread(store.read_status, run_id)
            except FileNotFoundError:
                yield _event("error", {"error": "run not found"})
                break

            progress = _event("progress", {key: st[key] for key in ("run_id", "status", "progress")})
            if progress != last_progress:
                last_progress = progress
                yield progress

            for entry in st["prompt_summaries"]:
                if entry["prompt_id"] not in seen_prompts:
                    seen_prompts.add(entry["prompt_id"])
                    # Emit the complete PromptIndexRow directly so the GUI never reloads the full run
                    payload = dict(entry)
                    payload.pop("file", None)
                    payload["mean_kl"] = payload.get("mean_kl") or 0.0
                    yield _event("prompt", payload)

            if st["status"] in {"completed", "failed", "cancelled"}:
                try:
                    bundle = await asyncio.to_thread(store.load_run, run_id)
                except FileNotFoundError:
                    yield _event("error", {"error": "run not found"})
                    break
                from difflens.checks import build_prompt_index_row

                for p in bundle.prompts:
                    if p.prompt_id not in seen_prompts:
                        yield _event("prompt", build_prompt_index_row(p).model_dump(mode="json"))
                yield _event(
                    "done",
                    {
                        "run_id": bundle.run_id,
                        "status": bundle.status,
                        "verdict": bundle.verdict,
                        "coverage": bundle.coverage.model_dump(),
                        "error": bundle.error.model_dump() if bundle.error else None,
                    },
                )
                break

            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/runs/{run_id}/cancel")
def api_cancel_run(request: Request, run_id: str) -> dict[str, Any]:
    from difflens.jobs import cancel_job

    with run_lookup(run_id):
        ok = cancel_job(run_id, store=request.app.state.store)
    return {"run_id": run_id, "cancelled": ok}


@router.delete("/api/runs/{run_id}")
def api_delete_run(request: Request, run_id: str) -> dict[str, Any]:
    from difflens.jobs import _SPAWNED_PROCS, get_job_status

    with run_lookup(run_id):
        run_status = get_job_status(run_id, store=request.app.state.store)["status"]
    # A worker that still stops after a cancel could write its files again.
    proc = _SPAWNED_PROCS.get(run_id)
    if run_status in {"queued", "running"} or (proc is not None and proc.poll() is None):
        raise HTTPException(status_code=409, detail="This run is still running. Cancel it first.")
    return {"run_id": run_id, "deleted": request.app.state.store.delete_run(run_id)}


@router.post("/api/runs/{run_id}/annotations")
def api_add_annotation(request: Request, run_id: str, req: AnnotationCreateRequest) -> dict[str, Any]:
    bundle = load_run_or_404(request.app.state.store, run_id)
    find_prompt(bundle, req.prompt_id)
    ann = Annotation(
        prompt_id=req.prompt_id,
        label=req.label,
        note=req.note,
        author=req.author,
    )
    request.app.state.store.add_annotation(run_id, ann)
    return ann.model_dump()


@router.put("/api/runs/{run_id}/annotations/{annotation_id}")
def api_update_annotation(request: Request, run_id: str, annotation_id: str, req: AnnotationUpdateRequest) -> dict[str, Any]:
    store = request.app.state.store
    try:
        with run_lookup(run_id):
            updated = store.update_annotation(run_id, annotation_id, label=req.label, note=req.note, author=req.author)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Annotation '{annotation_id}' not found") from exc
    return updated.model_dump()


@router.delete("/api/runs/{run_id}/annotations/{annotation_id}")
def api_delete_annotation(request: Request, run_id: str, annotation_id: str) -> dict[str, Any]:
    with run_lookup(run_id):
        deleted = request.app.state.store.delete_annotation(run_id, annotation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Annotation '{annotation_id}' not found")
    return {"deleted": True, "id": annotation_id}


@router.post("/api/runs/{run_id}/measures")
def api_add_measure(request: Request, run_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    load_run_or_404(request.app.state.store, run_id)
    replace = spec.pop("replace", False) is True
    return _measures_after(lambda: request.app.state.store.add_measures(run_id, [parse_measure(spec)], replace=replace))


@router.post("/api/runs/{run_id}/metrics")
def api_add_metric(request: Request, run_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    load_run_or_404(request.app.state.store, run_id)
    replace = spec.pop("replace", False) is True
    return _measures_after(
        lambda: request.app.state.store.add_measures(run_id, [parse_measure(spec)], replace=replace),
        include_metrics_key=True,
    )


@router.post("/api/runs/{run_id}/scores")
def api_score_measures(request: Request, run_id: str, req: ScoresRequest) -> dict[str, Any]:
    load_run_or_404(request.app.state.store, run_id)
    return _measures_after(lambda: request.app.state.store.score_measures(run_id, req.scores))


# A name can hold a slash, such as "tone/formal".
@router.delete("/api/runs/{run_id}/measures/{name:path}")
def api_remove_measure(request: Request, run_id: str, name: str) -> dict[str, Any]:
    store = request.app.state.store
    with run_lookup(run_id):
        removed = store.remove_measure(run_id, name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Measure '{printable(name)}' not found")
    return _measures_after(lambda: store.load_run(run_id))


@router.delete("/api/runs/{run_id}/metrics/{name:path}")
def api_remove_metric(request: Request, run_id: str, name: str) -> dict[str, Any]:
    store = request.app.state.store
    with run_lookup(run_id):
        removed = store.remove_measure(run_id, name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Metric '{printable(name)}' not found")
    return _measures_after(lambda: store.load_run(run_id), include_metrics_key=True)


def _measures_after(change: Callable[[], RunBundle], *, include_metrics_key: bool = False) -> dict[str, Any]:
    """Make a change to the metrics/measures of a run, and answer with all of them."""
    try:
        bundle = change()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc
    dumped = [m.model_dump() for m in bundle.measures]
    if include_metrics_key:
        return {"metrics": dumped, "measures": dumped}
    return {"measures": dumped}


@router.post("/api/runs/{run_id}/pin")
def api_pin_prompt(request: Request, run_id: str, req: PinRequest) -> dict[str, Any]:
    bundle = load_run_or_404(request.app.state.store, run_id)
    p = find_prompt(bundle, req.prompt_id)
    try:
        extra_checks = check_from_shorthand(req.check)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc
    item = prompt_item_from_result(p, tag_override=req.tag, extra_checks=extra_checks)
    try:
        dest = pin_to_suite_file(req.suite_path, item)
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=printable(f"Cannot pin to '{req.suite_path}': {exc}"),
        ) from exc
    return {"pinned": True, "prompt_id": p.prompt_id, "suite_path": str(dest)}


@router.get("/api/runs/{run_id}/export.html", response_class=HTMLResponse)
def api_export_html(request: Request, run_id: str) -> HTMLResponse:
    bundle = load_run_or_404(request.app.state.store, run_id)
    html = export_run_html(bundle)
    return HTMLResponse(
        content=html,
        media_type="text/html",
        headers={"Content-Disposition": f'inline; filename="difflens-{run_id}.html"'},
    )
