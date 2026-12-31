"""Routes for this machine: settings, models, files, hosts, and preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from difflens.api.common import printable, verify_token
from difflens.prompts import (
    count_results_rows,
    count_suite_rows,
)
from difflens.smoke_pack import get_smoke_pack
from difflens.storage import load_prefs, save_prefs

router = APIRouter(dependencies=[Depends(verify_token)])


class PreflightRequest(BaseModel):
    model_a: str
    model_b: str
    base_model: str | None = None
    dtype: str = "bf16"
    gpu_index: int | None = None
    sequential: bool = False


@router.get("/api/prefs")
def api_get_prefs(request: Request) -> dict[str, Any]:
    return load_prefs(request.app.state.store.home)


@router.put("/api/prefs")
def api_put_prefs(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return save_prefs(payload, request.app.state.store.home)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc


@router.get("/api/models/recent")
def api_recent_models(request: Request) -> dict[str, Any]:
    from difflens.model_catalog import list_models

    return {"models": list_models(request.app.state.store)}


@router.get("/api/models/describe")
def api_describe_model(ref: str = Query(min_length=1, max_length=4096)) -> dict[str, Any]:
    from difflens.model_catalog import describe_model

    try:
        return describe_model(ref)
    except (ValueError, OSError, RuntimeError) as exc:  # RuntimeError: `~name` for a user that does not exist
        raise HTTPException(status_code=400, detail=printable(exc)) from exc


@router.get("/api/files/describe")
def api_describe_file(kind: Literal["suite", "results"], path: str = Query(min_length=1, max_length=4096)) -> dict[str, Any]:
    from difflens.input_files import describe_file

    described = describe_file(path, kind, count_suite_rows if kind == "suite" else count_results_rows)
    return {**described, "problem": described["problem"] and printable(described["problem"])}


@router.get("/api/hosts")
def api_hosts() -> dict[str, Any]:
    from difflens.preflight import detect_local_gpus
    from difflens.remote.hosts_config import list_ssh_hosts

    gpus = [g.model_dump() for g in detect_local_gpus()]
    ssh_hosts = list_ssh_hosts()
    hosts = [{"host": "local", "kind": "local", "gpus": gpus}] + [{"kind": "ssh", **h} for h in ssh_hosts]
    return {"hosts": hosts, "local_gpus": gpus}


@router.get("/api/hosts/{host}/doctor")
def api_host_doctor(host: str) -> dict[str, Any]:
    from difflens.remote.ssh import doctor_host

    try:
        return doctor_host(None if host == "local" else host)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Host doctor failed for '{host}': {exc}",
        ) from exc


@router.get("/api/hosts/{host}/browse")
def api_host_browse(
    host: str, path: str = Query(default="~"), files: Literal["suite", "results"] | None = None
) -> dict[str, Any]:
    from difflens.input_files import list_files
    from difflens.model_catalog import browse_folder

    try:
        listing = browse_folder(host, path)
        if files is not None and host == "local" and listing["exists"]:
            listing["entries"] += list_files(Path(path).expanduser(), files)
        return listing
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=printable(f"You do not have access to '{path}'.")) from exc
    except Exception as exc:
        reason = str(exc).removeprefix(f"Failed to browse '{host}:{path}': ")
        raise HTTPException(
            status_code=502,
            detail=printable(reason),
        ) from exc


@router.get("/api/smoke-pack")
def api_smoke_pack() -> dict[str, Any]:
    prompts = [p.model_dump() for p in get_smoke_pack()]
    return {"count": len(prompts), "prompts": prompts}


@router.post("/api/preflight")
def api_preflight(req: PreflightRequest) -> dict[str, Any]:
    from difflens.preflight import run_preflight

    try:
        report = run_preflight(
            req.model_a,
            req.model_b,
            base_model=req.base_model,
            dtype=req.dtype,
            gpu_index=req.gpu_index,
            sequential=req.sequential,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return report.model_dump()
