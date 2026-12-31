"""FastAPI REST & SSE server for DiffLens."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import secrets
import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from difflens import __version__
from difflens.checks import load_suite, pin_prompt_to_suite
from difflens.export_html import export_run_html
from difflens.schemas import (
    Annotation,
    CheckSpec,
    DiffLensConfig,
    PromptDiffResult,
    PromptItem,
    RemedyOption,
    RunBundle,
    SamplingConfig,
    StructuredError,
    ThresholdConfig,
)
from difflens.smoke_pack import get_smoke_pack
from difflens.specs import check_checkpoints_unchanged

logger = logging.getLogger(__name__)

TOKEN_REF_RE = re.compile(r"^(.+)\.(a|b)\.t(\d+)$")
COOKIE_NAME = "difflens_token"
WEB_DIR = Path(__file__).resolve().parent / "web"
WEB_INDEX_PATH = WEB_DIR / "index.html"
WEB_ASSET_TYPES = {".css": "text/css", ".js": "text/javascript"}


def parse_token_ref(token_ref: str) -> tuple[str, Literal["a", "b"], int]:
    """Parse a token reference like `p3.b.t42` into `(prompt_id, side, token_pos)`."""
    m = TOKEN_REF_RE.match(token_ref.strip())
    if not m:
        raise ValueError(f"Invalid token_ref '{token_ref}'. Expected format '<prompt_id>.<a|b>.t<pos>' (e.g. 'g1.b.t4').")
    prompt_id = m.group(1)
    side: Literal["a", "b"] = m.group(2)  # type: ignore[assignment]
    pos = int(m.group(3))
    return prompt_id, side, pos


def _printable(value: object) -> str:
    """Escape half surrogate pairs from a request body, because an error response must be valid UTF-8."""
    return str(value).encode("utf-8", "backslashreplace").decode("utf-8")


def load_suite_checked(path: str | Path | None) -> tuple[list[PromptItem], DiffLensConfig | None, str]:
    """Load a suite, and report every kind of malformed file as a ValueError."""
    try:
        return load_suite(path)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Every suite row must be a JSON object with an `id` and a `prompt`.") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"The suite is not valid YAML: {exc}") from exc
    except RuntimeError as exc:  # `~name` for a user that does not exist
        raise ValueError(str(exc)) from exc


def _read_suite(path: Path) -> tuple[int, str | None]:
    """Row count of a suite, and a note about what is unusual in it."""
    prompts, _, source = load_suite_checked(path)
    empty = sum(1 for p in prompts if not p.prompt and not p.messages)
    if empty:
        return len(prompts), f"{empty} without a prompt"
    return len(prompts), "Uses the built-in prompts" if source.endswith("(smoke_pack)") else None


def _read_results(path: Path) -> tuple[int, str | None]:
    """Row count of an eval file, and a note about rows that have no answer."""
    from difflens.results_diff import load_results_jsonl

    rows = load_results_jsonl(path)
    empty = sum(1 for row in rows if not row["output"])
    return len(rows), f"{empty} without an output" if empty else None


def pin_to_suite_file(suite_path: str | Path, item: PromptItem) -> Path:
    """Pin a prompt into a suite file, and report a malformed file or path as a ValueError."""
    try:
        return pin_prompt_to_suite(Path(suite_path), item)
    except yaml.YAMLError as exc:
        raise ValueError(f"The suite '{suite_path}' is not valid YAML: {exc}") from exc
    except RuntimeError as exc:  # `~name` for a user that does not exist
        raise ValueError(str(exc)) from exc


def _find_prompt(bundle: RunBundle, prompt_id: str) -> PromptDiffResult:
    for p in bundle.prompts:
        if p.prompt_id == prompt_id:
            return p
    raise HTTPException(
        status_code=404,
        detail=f"Prompt '{_printable(prompt_id)}' not found in run '{bundle.run_id}'",
    )


def _load_run_or_404(store: Any, run_id: str) -> RunBundle:
    try:
        bundle = store.load_run(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run '{_printable(run_id)}' not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_printable(exc)) from exc
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return bundle


def _tokens_match(candidate: str | None, expected: str) -> bool:
    """Constant-time token comparison safe for arbitrary non-ASCII Unicode strings."""
    if not candidate:
        return False
    try:
        return secrets.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
    except Exception:
        return False


def _resolve_bundle_engine_params(bundle: RunBundle) -> tuple[str, int | None, bool, bool]:
    meta = bundle.metadata or {}
    ep = bundle.preflight.execution_plan if bundle.preflight else None
    dtype = str(meta.get("dtype") or (ep.dtype if ep else "bf16"))
    gpu_idx = (
        meta.get("gpu_index")
        if meta.get("gpu_index") is not None
        else (ep.gpu_index if ep else None)
    )
    sequential = bool(
        meta.get("sequential")
        if "sequential" in meta
        else (ep.strategy == "sequential" if ep else False)
    )
    trust_remote_code = bool(meta.get("trust_remote_code", False))
    return dtype, gpu_idx, sequential, trust_remote_code


def _current_ref_fingerprint(ref: Any) -> str:
    if getattr(ref, "kind", None) == "local":
        from difflens.specs import fingerprint_local_checkpoint

        return fingerprint_local_checkpoint(Path(ref.path), base_model=getattr(ref, "base_model", None))
    return f"{getattr(ref, 'kind', '')}:{getattr(ref, 'host', '')}:{getattr(ref, 'path', '')}:{getattr(ref, 'revision', '')}"


def _check_checkpoints(bundle: RunBundle) -> None:
    """Raise a `CHECKPOINT_CHANGED` ValueError when a local checkpoint no longer holds the weights of the run."""
    local_refs = [ref for ref in (bundle.model_a, bundle.model_b) if ref.kind == "local"]
    # A deleted checkpoint is a different problem: no engine can attach, and that error says so.
    if all(Path(ref.path).exists() for ref in local_refs):
        check_checkpoints_unchanged(bundle)


def _is_checkpoint_changed(exc: BaseException) -> bool:
    return isinstance(exc, ValueError) and str(exc).startswith("CHECKPOINT_CHANGED")


def _release_frames(exc: BaseException) -> None:
    """Clear the local variables that a traceback keeps alive, so models named in them can be freed."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]


def _free_device_cache() -> None:
    """Give cached GPU memory back to other processes. Never imports torch only for this."""
    if "torch" not in sys.modules:
        return
    try:
        from difflens.engine.loader import empty_device_cache

        empty_device_cache()
    except Exception:
        logger.exception("Could not free the device cache")


def _engine_cache_key(bundle: RunBundle) -> tuple[Any, ...]:
    """Full model + live content fingerprint + runtime identity key for caching the active DiffEngine."""
    dtype, gpu_idx, sequential, trust_remote_code = _resolve_bundle_engine_params(bundle)
    return (
        bundle.model_a.path,
        bundle.model_a.base_model,
        bundle.model_a.revision,
        _current_ref_fingerprint(bundle.model_a),
        bundle.model_b.path,
        bundle.model_b.base_model,
        bundle.model_b.revision,
        _current_ref_fingerprint(bundle.model_b),
        dtype,
        gpu_idx,
        sequential,
        trust_remote_code,
    )


def _prompt_item_from_result(
    p: PromptDiffResult,
    *,
    tag_override: Literal["target", "guard", "neutral"] | None = None,
    extra_checks: list[CheckSpec] | None = None,
) -> PromptItem:
    """Rebuild a PromptItem preserving original_prompt fields (checks, messages, category, metadata)."""
    additions = list(extra_checks or [])
    if p.original_prompt is not None:
        item = p.original_prompt.model_copy(deep=True)
        item.id = p.prompt_id
        if tag_override is not None:
            item.tag = tag_override
        if additions:
            existing = list(item.checks)
            for chk in additions:
                if chk not in existing:
                    existing.append(chk)
            item.checks = existing
        return item

    return PromptItem(
        id=p.prompt_id,
        prompt=p.prompt_text,
        tag=tag_override or p.tag,
        category=p.category,
        checks=additions,
    )


def _resolve_gpu_lease_key(gpu_index: int | None) -> str:
    try:
        from difflens.remote import leases as leases_mod

        fn = getattr(leases_mod, "resolve_gpu_lease_key", None)
        if callable(fn):
            return str(fn(gpu_index))
    except Exception:
        pass
    return f"gpu:{gpu_index}" if gpu_index is not None else "gpu:local"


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


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class PreflightRequest(BaseModel):
    model_a: str
    model_b: str
    base_model: str | None = None
    dtype: str = "bf16"
    gpu_index: int | None = None
    sequential: bool = False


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
    trust_remote_code: bool = False
    fp_a: str | None = None
    fp_b: str | None = None
    sampling: SamplingConfig | None = None
    thresholds: ThresholdConfig | None = None


class ResultsDiffRequest(BaseModel):
    results_a_path: str | None = None
    results_b_path: str | None = None
    results_a: str | None = None
    results_b: str | None = None
    suite_path: str | None = None
    suite: str | None = None
    thresholds: ThresholdConfig | None = None
    run_id: str | None = Field(default=None, max_length=128)


class RebranchRequest(BaseModel):
    forced_token_id: int
    max_new_tokens: int = 64
    attach: bool = True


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


def _build_check_from_shorthand(check: str | None) -> list[CheckSpec]:
    """Build the check of `pin --check` and the pin route. A pattern must compile, because the check runs in Python.

    Raises ValueError with the reason when it does not. Unknown shorthand stays a `contains` check.
    """
    c = (check or "").strip()
    if not c:
        return []
    if c == "json":
        return [CheckSpec(type="json", name="json_valid")]
    if c == "no_loop":
        return [CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="no_loop")]
    if c.startswith("contains:"):
        return [CheckSpec(type="contains", value=c.split(":", 1)[1], name="contains")]
    if c.startswith("not_contains:"):
        return [CheckSpec(type="not_contains", value=c.split(":", 1)[1], name="not_contains")]
    if c.startswith("regex:"):
        pattern = c.split(":", 1)[1]
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"This pattern does not work: {exc}") from exc
        return [CheckSpec(type="regex", pattern=pattern, name="regex")]
    return [CheckSpec(type="contains", value=c, name="contains")]


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------


def unload_active_engine(app: FastAPI, *, lock_timeout_sec: float = 5.0) -> bool:
    """Unload the live engine and release its GPU lease before the server process stops.

    Returns False when a request still uses the engine after `lock_timeout_sec`.
    """
    if not app.state.engine_lock.acquire(timeout=lock_timeout_sec):
        return False
    try:
        app.state.unload_active_engine_locked()
    finally:
        app.state.engine_lock.release()
    return True


def create_app(store: Any | None = None, auth_token: str | None = None) -> FastAPI:
    """Create and configure the DiffLens FastAPI application."""
    if store is None:
        from difflens.storage import get_store

        store = get_store()

    token = auth_token if auth_token is not None else secrets.token_urlsafe(24)[:32]

    app = FastAPI(title="DiffLens API", version=__version__)
    app.state.store = store
    app.state.auth_token = token
    app.state.is_closing = False
    app.state.active_engine = None
    app.state.active_engine_key = None
    app.state.active_engine_lease = None
    app.state.engine_lock = threading.Lock()

    def verify_token(request: Request) -> None:
        expected: str = request.app.state.auth_token
        candidate = (
            request.headers.get("X-DiffLens-Token")
            or request.query_params.get("token")
            or request.cookies.get(COOKIE_NAME)
        )
        if not _tokens_match(candidate, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized: missing or invalid DiffLens session token",
            )

    def _unload_active_engine_locked() -> bool:
        engine = app.state.active_engine
        lease = app.state.active_engine_lease
        had_engine = engine is not None
        try:
            if engine is not None:
                engine.unload()
        finally:
            app.state.active_engine = None
            app.state.active_engine_key = None
            app.state.active_engine_lease = None
            if lease is not None:
                try:
                    from difflens.remote.leases import release_lease

                    release_lease(lease)
                except Exception:
                    pass
        return had_engine

    app.state.unload_active_engine_locked = _unload_active_engine_locked

    def _get_or_attach_engine_locked(bundle: RunBundle, *, allow_attach: bool = False) -> Any:
        key = _engine_cache_key(bundle)
        if app.state.active_engine is not None and app.state.active_engine_key == key:
            return app.state.active_engine
        if not allow_attach:
            return None
        if bundle.mode != "gpu_diff" or bundle.model_a.kind == "ssh" or bundle.model_b.kind == "ssh":
            return None
        if bundle.model_a.kind == "local" and not Path(bundle.model_a.path).exists():
            return None
        if bundle.model_b.kind == "local" and not Path(bundle.model_b.path).exists():
            return None
        try:
            from difflens.engine.diff_engine import DiffEngine
        except Exception:
            return None

        if app.state.active_engine is not None:
            try:
                _unload_active_engine_locked()
            except Exception:
                pass

        dtype, gpu_idx, sequential, trust_remote_code = _resolve_bundle_engine_params(bundle)
        lease = None
        try:
            from difflens.remote.leases import LeaseConflictError, acquire_lease

            gpu_key = _resolve_gpu_lease_key(gpu_idx)
            lease_dir = getattr(app.state.store, "home", None)
            lease = acquire_lease(
                gpu_key=gpu_key,
                run_id=bundle.run_id,
                owner="api_worker",
                lease_dir=(Path(lease_dir) / "leases") if lease_dir is not None else None,
            )
        except LeaseConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except Exception:
            lease = None

        try:
            engine = DiffEngine(
                bundle.model_a,
                bundle.model_b,
                dtype=dtype,
                gpu_index=gpu_idx,
                sequential=sequential,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            if lease is not None:
                try:
                    from difflens.remote.leases import release_lease

                    release_lease(lease)
                except Exception:
                    pass
            raise

        app.state.active_engine = engine
        app.state.active_engine_key = key
        app.state.active_engine_lease = lease
        return engine

    # ------------------------------------------------------------------
    # Frontend entrypoint
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def serve_index(request: Request, response: Response, token_q: str | None = Query(default=None, alias="token")) -> HTMLResponse:
        from difflens.storage import load_prefs

        if WEB_INDEX_PATH.is_file():
            html = WEB_INDEX_PATH.read_text(encoding="utf-8")
            prefs = load_prefs(getattr(request.app.state.store, "home", None))
            attrs = (
                f' data-theme="{prefs["theme"]}"'
                f' data-sidebar="{prefs["sidebar"]}"'
            )
            html = html.replace("<html", f"<html{attrs}", 1)
        else:
            html = "<html><body><h1>DiffLens</h1><p>UI file not found.</p></body></html>"
        resp = HTMLResponse(content=html, media_type="text/html")
        if _tokens_match(token_q, request.app.state.auth_token):
            resp.set_cookie(
                key=COOKIE_NAME,
                value=request.app.state.auth_token,
                httponly=True,
                samesite="lax",
            )
        return resp

    @app.get("/assets/{name}", include_in_schema=False)
    def serve_asset(name: str) -> FileResponse:
        # Match against the directory listing so a crafted name can never leave WEB_DIR.
        asset = next((p for p in WEB_DIR.iterdir() if p.name == name and p.suffix in WEB_ASSET_TYPES), None)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"Asset '{name}' not found")
        # `no-cache` makes the browser revalidate, so an upgraded server never runs with old scripts.
        return FileResponse(asset, media_type=WEB_ASSET_TYPES[asset.suffix], headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------
    # Public health check
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def api_health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/prefs", dependencies=[Depends(verify_token)])
    def api_get_prefs() -> dict[str, Any]:
        from difflens.storage import load_prefs

        return load_prefs(getattr(app.state.store, "home", None))

    @app.put("/api/prefs", dependencies=[Depends(verify_token)])
    def api_put_prefs(payload: dict[str, Any]) -> dict[str, Any]:
        from difflens.storage import save_prefs

        return save_prefs(payload, getattr(app.state.store, "home", None))

    @app.get("/api/models/recent", dependencies=[Depends(verify_token)])
    def api_recent_models() -> dict[str, Any]:
        from difflens.model_catalog import list_models

        return {"models": list_models(app.state.store)}

    @app.get("/api/models/describe", dependencies=[Depends(verify_token)])
    def api_describe_model(ref: str = Query(min_length=1, max_length=4096)) -> dict[str, Any]:
        from difflens.model_catalog import describe_model

        try:
            return describe_model(ref)
        except (ValueError, OSError, RuntimeError) as exc:  # RuntimeError: `~name` for a user that does not exist
            raise HTTPException(status_code=400, detail=_printable(exc)) from exc

    @app.get("/api/files/describe", dependencies=[Depends(verify_token)])
    def api_describe_file(
        kind: Literal["suite", "results"], path: str = Query(min_length=1, max_length=4096)
    ) -> dict[str, Any]:
        from difflens.input_files import describe_file

        described = describe_file(path, kind, _read_suite if kind == "suite" else _read_results)
        return {**described, "problem": described["problem"] and _printable(described["problem"])}

    # ------------------------------------------------------------------
    # Hosts & environment
    # ------------------------------------------------------------------

    @app.get("/api/hosts", dependencies=[Depends(verify_token)])
    def api_hosts() -> dict[str, Any]:
        from difflens.preflight import detect_local_gpus
        from difflens.remote.ssh import list_ssh_hosts

        gpus = [g.model_dump() for g in detect_local_gpus()]
        ssh_hosts = list_ssh_hosts()
        hosts = [{"host": "local", "kind": "local", "gpus": gpus}] + [
            {"kind": "ssh", **h} for h in ssh_hosts
        ]
        return {"hosts": hosts, "local_gpus": gpus}

    @app.get("/api/hosts/{host}/doctor", dependencies=[Depends(verify_token)])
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

    @app.get("/api/hosts/{host}/browse", dependencies=[Depends(verify_token)])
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
            raise HTTPException(status_code=403, detail=_printable(f"You do not have access to '{path}'.")) from exc
        except Exception as exc:
            reason = str(exc).removeprefix(f"Failed to browse '{host}:{path}': ")
            raise HTTPException(
                status_code=502,
                detail=_printable(reason),
            ) from exc

    # ------------------------------------------------------------------
    # Smoke pack & preflight
    # ------------------------------------------------------------------

    @app.get("/api/smoke-pack", dependencies=[Depends(verify_token)])
    def api_smoke_pack() -> dict[str, Any]:
        prompts = [p.model_dump() for p in get_smoke_pack()]
        return {"count": len(prompts), "prompts": prompts}

    @app.post("/api/preflight", dependencies=[Depends(verify_token)])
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

    # ------------------------------------------------------------------
    # Runs: list, launch, results-diff, inspect, SSE, cancel
    # ------------------------------------------------------------------

    @app.get("/api/runs", dependencies=[Depends(verify_token)])
    def api_list_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        # Fast O(index) listing — avoids loading multi-MB run.json files (P1-13)
        summaries = app.state.store.list_run_summaries(limit=limit)
        return {"runs": summaries}

    @app.post("/api/runs/diff", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_token)])
    def api_start_diff(req: DiffJobRequest) -> dict[str, Any]:
        from difflens.jobs import start_async_diff_job

        # P1-10: Auto-unload any idle cached live engine holding a local GPU lease before starting a new diff
        with app.state.engine_lock:
            if app.state.active_engine is not None:
                _unload_active_engine_locked()

        suite_cfg = None
        suite_prompts: list[PromptItem] | None = None
        suite_source: str | None = None
        if req.suite:
            try:
                suite_prompts, suite_cfg, suite_source = load_suite_checked(req.suite)
            except (ValueError, OSError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=_printable(f"Invalid suite '{req.suite}': {exc}"),
                ) from exc

        base_sampling = (
            suite_cfg.sampling.model_dump() if suite_cfg is not None else SamplingConfig().model_dump()
        )
        if req.sampling is not None:
            base_sampling.update(req.sampling.model_dump(exclude_unset=True))
        effective_sampling = SamplingConfig.model_validate(base_sampling)

        base_thresholds = (
            suite_cfg.thresholds.model_dump() if suite_cfg is not None else ThresholdConfig().model_dump()
        )
        if req.thresholds is not None:
            base_thresholds.update(req.thresholds.model_dump(exclude_unset=True))
        effective_thresholds = ThresholdConfig.model_validate(base_thresholds)

        params = req.model_dump(exclude_none=True)
        params["force"] = req.force

        if req.from_run:
            prev_bundle = _load_run_or_404(app.state.store, req.from_run)
            if req.sampling is None and suite_cfg is None:
                params["sampling"] = prev_bundle.sampling.model_dump()
            else:
                merged_s = prev_bundle.sampling.model_dump()
                if suite_cfg is not None:
                    merged_s.update(suite_cfg.sampling.model_dump())
                if req.sampling is not None:
                    merged_s.update(req.sampling.model_dump(exclude_unset=True))
                params["sampling"] = SamplingConfig.model_validate(merged_s).model_dump()
            if req.thresholds is None and suite_cfg is None:
                params["thresholds"] = prev_bundle.thresholds.model_dump()
            else:
                merged_t = prev_bundle.thresholds.model_dump()
                if suite_cfg is not None:
                    merged_t.update(suite_cfg.thresholds.model_dump())
                if req.thresholds is not None:
                    merged_t.update(req.thresholds.model_dump(exclude_unset=True))
                params["thresholds"] = ThresholdConfig.model_validate(merged_t).model_dump()
            suite_map = {item.id: item for item in (suite_prompts or [])}
            selected = [
                p
                for p in prev_bundle.prompts
                if (not req.only_regressions or p.check_delta == "pass->fail")
            ]
            rebuilt = [
                suite_map[p.prompt_id] if p.prompt_id in suite_map else _prompt_item_from_result(p)
                for p in selected
            ]
            params["prompts"] = [item.model_dump() for item in rebuilt]
            params["suite_source"] = (
                f"from_run:{req.from_run}{':regressions' if req.only_regressions else ''}"
            )
        else:
            params.setdefault("dtype", "bf16")
            params["sampling"] = effective_sampling.model_dump()
            params["thresholds"] = effective_thresholds.model_dump()
            if suite_prompts is not None:
                params["prompts"] = [item.model_dump() for item in suite_prompts]
                params["suite_source"] = suite_source

        try:
            bundle = start_async_diff_job(params, store=app.state.store)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=_printable(exc)) from exc
        return bundle.model_dump()

    @app.post("/api/runs/results-diff", dependencies=[Depends(verify_token)])
    def api_results_diff(req: ResultsDiffRequest) -> dict[str, Any]:
        from difflens.results_diff import run_results_diff

        path_a = req.results_a_path or req.results_a
        path_b = req.results_b_path or req.results_b
        if not path_a or not path_b:
            raise HTTPException(
                status_code=422,
                detail="Both results_a_path and results_b_path are required",
            )
        suite_path = req.suite_path or req.suite
        resolved_thresholds = req.thresholds
        if suite_path:
            try:
                _, suite_cfg, _ = load_suite_checked(suite_path)
                if resolved_thresholds is None and suite_cfg is not None:
                    resolved_thresholds = suite_cfg.thresholds
            except (ValueError, OSError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=_printable(f"Invalid suite '{suite_path}': {exc}"),
                ) from exc
        try:
            bundle = run_results_diff(
                path_a,
                path_b,
                suite_path=suite_path,
                thresholds=resolved_thresholds,
                run_id=req.run_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_printable(exc)) from exc
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=_printable(exc)) from exc

        try:
            app.state.store.save_run(bundle)
        except UnicodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"The results contain text that is not valid Unicode: {_printable(exc)}",
            ) from exc
        except ValueError as exc:  # invalid run_id
            raise HTTPException(status_code=400, detail=_printable(exc)) from exc
        return bundle.model_dump()

    @app.get("/api/runs/{run_id}", dependencies=[Depends(verify_token)])
    def api_get_run(run_id: str) -> dict[str, Any]:
        bundle = _load_run_or_404(app.state.store, run_id)
        return bundle.model_dump()

    @app.get("/api/runs/{run_id}/status", dependencies=[Depends(verify_token)])
    def api_run_status(run_id: str) -> dict[str, Any]:
        from difflens.jobs import get_job_status

        try:
            return get_job_status(run_id, store=app.state.store)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/events", dependencies=[Depends(verify_token)])
    async def api_run_events(run_id: str, request: Request) -> StreamingResponse:
        from difflens.jobs import get_job_status

        # Check that the run exists before the stream opens. This reads run.json only if the small status file is missing or old.
        try:
            app.state.store.read_status(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def event_stream():
            seen_prompts: set[str] = set()
            last_progress_json = ""
            while not app.state.is_closing:
                if await request.is_disconnected():
                    break
                try:
                    await asyncio.to_thread(get_job_status, run_id, app.state.store)
                    st = await asyncio.to_thread(app.state.store.read_status, run_id)
                except FileNotFoundError:
                    yield f"event: error\ndata: {json.dumps({'error': 'run not found'})}\n\n"
                    break

                prog_payload = {
                    "run_id": st["run_id"],
                    "status": st["status"],
                    "progress": st["progress"],
                }
                prog_json = json.dumps(prog_payload)
                if prog_json != last_progress_json:
                    last_progress_json = prog_json
                    yield f"event: progress\ndata: {prog_json}\n\n"

                for entry in st.get("prompt_summaries") or ():
                    pid = entry.get("prompt_id")
                    if pid and pid not in seen_prompts:
                        seen_prompts.add(pid)
                        summary = {
                            "prompt_id": pid,
                            "tag": entry.get("tag", "guard"),
                            "category": entry.get("category"),
                            "check_delta": entry.get("check_delta", "none"),
                            "confident_flips": entry.get("confident_flips", 0),
                            "mean_kl": entry.get("mean_kl") if entry.get("mean_kl") is not None else 0.0,
                            "max_kl": entry.get("max_kl", 0.0),
                            "triage_score": entry.get("triage_score", 0.0),
                        }
                        yield f"event: prompt\ndata: {json.dumps(summary)}\n\n"

                if st["status"] in {"completed", "failed", "cancelled"}:
                    try:
                        bundle = await asyncio.to_thread(app.state.store.load_run, run_id)
                    except FileNotFoundError:
                        yield f"event: error\ndata: {json.dumps({'error': 'run not found'})}\n\n"
                        break
                    for p in bundle.prompts:
                        if p.prompt_id not in seen_prompts:
                            seen_prompts.add(p.prompt_id)
                            summary = {
                                "prompt_id": p.prompt_id,
                                "tag": p.tag,
                                "category": p.category,
                                "check_delta": p.check_delta,
                                "confident_flips": p.confident_flips,
                                "mean_kl": p.mean_kl,
                                "max_kl": p.max_kl,
                                "triage_score": p.triage_score,
                            }
                            yield f"event: prompt\ndata: {json.dumps(summary)}\n\n"
                    done_payload = {
                        "run_id": bundle.run_id,
                        "status": bundle.status,
                        "verdict": bundle.verdict,
                        "coverage": bundle.coverage.model_dump(),
                        "error": bundle.error.model_dump() if bundle.error else None,
                    }
                    yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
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

    @app.post("/api/runs/{run_id}/cancel", dependencies=[Depends(verify_token)])
    def api_cancel_run(run_id: str) -> dict[str, Any]:
        from difflens.jobs import cancel_job

        try:
            ok = cancel_job(run_id, store=app.state.store)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run_id": run_id, "cancelled": ok}

    @app.delete("/api/runs/{run_id}", dependencies=[Depends(verify_token)])
    def api_delete_run(run_id: str) -> dict[str, Any]:
        from difflens.jobs import _SPAWNED_PROCS, get_job_status

        try:
            run_status = get_job_status(run_id, store=app.state.store)["status"]
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # A worker that still stops after a cancel could write its files again.
        proc = _SPAWNED_PROCS.get(run_id)
        if run_status in {"queued", "running"} or (proc is not None and proc.poll() is None):
            raise HTTPException(status_code=409, detail="This run is still running. Cancel it first.")
        return {"run_id": run_id, "deleted": app.state.store.delete_run(run_id)}

    # ------------------------------------------------------------------
    # Prompts, Token Internals, Re-branch, Repro Snippet
    # ------------------------------------------------------------------

    @app.get("/api/runs/{run_id}/prompts/{prompt_id:path}", dependencies=[Depends(verify_token)])
    def api_get_prompt(run_id: str, prompt_id: str) -> dict[str, Any]:
        bundle = _load_run_or_404(app.state.store, run_id)
        return _find_prompt(bundle, prompt_id).model_dump()

    def _raise_structured_engine_error(exc: Exception) -> None:
        from difflens.specs import classify_model_load_error, exception_load_side

        load_side = exception_load_side(exc)
        side_details: dict[str, Any] = {"side": load_side} if load_side is not None else {}
        is_oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
        if not is_oom:
            torch = sys.modules.get("torch")
            oom_cls = getattr(torch, "OutOfMemoryError", None)
            cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            is_oom = any(cls is not None and isinstance(exc, cls) for cls in (oom_cls, cuda_oom_cls))
        if is_oom:
            err = StructuredError(
                error_code="OUT_OF_MEMORY",
                message=str(exc),
                recoverable=True,
                details={"exception_type": type(exc).__name__, **side_details},
                remedies=[
                    RemedyOption(
                        flag="POST /api/worker/unload",
                        preserves_measurement=True,
                        note="Unload VRAM and retry in --sequential mode",
                    ),
                ],
            )
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=err.model_dump()) from exc
        err = classify_model_load_error(exc) or StructuredError(
            error_code="ENGINE_ERROR",
            message=str(exc),
            recoverable=True,
            details={"exception_type": type(exc).__name__, **side_details},
        )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=err.model_dump()) from exc

    def _use_live_engine(
        bundle: RunBundle,
        action: Callable[[Any], Any],
        *,
        allow_attach: bool,
        missing_detail: str,
    ) -> Any:
        """Return `action(engine)`. After a failure, no broken engine and no GPU lease stay behind."""
        with app.state.engine_lock:
            warm_engine = app.state.active_engine
            engine: Any = None
            keep_engine = True
            error: Exception
            try:
                _check_checkpoints(bundle)
                engine = _get_or_attach_engine_locked(bundle, allow_attach=allow_attach)
                if engine is None:
                    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=missing_detail)
                keep_engine = False
                try:
                    result = action(engine)
                except (HTTPException, IndexError, ValueError) as exc:
                    # Bad input does not harm an engine that worked before.
                    keep_engine = engine is warm_engine and not _is_checkpoint_changed(exc)
                    raise
                # The weights load during `action`, so a training job can replace them after the first check.
                _check_checkpoints(bundle)
                return result
            except Exception as exc:
                error = exc
            # Unload outside `except`: until then the traceback keeps the models in memory.
            if not keep_engine:
                engine = None
                _release_frames(error)
                try:
                    _unload_active_engine_locked()
                except Exception:
                    logger.exception("Could not unload the live engine")
                _free_device_cache()

        if isinstance(error, HTTPException):
            raise error
        if _is_checkpoint_changed(error):
            changed = StructuredError(
                error_code="CHECKPOINT_CHANGED",
                message=str(error).removeprefix("CHECKPOINT_CHANGED: "),
                details={"run_id": bundle.run_id},
            )
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=changed.model_dump()) from error
        if isinstance(error, (IndexError, ValueError)):
            raise HTTPException(status_code=400, detail=_printable(error)) from error
        _raise_structured_engine_error(error)

    @app.get("/api/runs/{run_id}/tokens/{token_ref:path}/internals", dependencies=[Depends(verify_token)])
    def api_get_token_internals(run_id: str, token_ref: str) -> dict[str, Any]:
        try:
            prompt_id, side, pos = parse_token_ref(token_ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        bundle = _load_run_or_404(app.state.store, run_id)
        prompt_result = _find_prompt(bundle, prompt_id)

        if token_ref in prompt_result.internals:
            return prompt_result.internals[token_ref].model_dump()

        for cached in prompt_result.internals.values():
            if cached.side == side and cached.token_pos == pos:
                return cached.model_dump()

        _validate_token_pos(prompt_result, side, pos, allow_end=False)

        internals = _use_live_engine(
            bundle,
            lambda engine: engine.compute_internals_for_prompt(prompt_result, pos, side=side),
            allow_attach=True,
            missing_detail="Live worker needed to compute internals for this uncached token",
        )

        # Patch only the new token's internals directly into run.json so neither concurrent
        # annotations nor any pre-existing legacy internals entries are modified on disk.
        app.state.store.save_token_internals(run_id, prompt_id, token_ref, internals)
        return internals.model_dump()

    @app.post("/api/runs/{run_id}/tokens/{token_ref:path}/rebranch", dependencies=[Depends(verify_token)])
    def api_rebranch_token(run_id: str, token_ref: str, req: RebranchRequest) -> dict[str, Any]:
        try:
            prompt_id, side, pos = parse_token_ref(token_ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.max_new_tokens < 1:
            raise HTTPException(status_code=400, detail="max_new_tokens must be >= 1")

        bundle = _load_run_or_404(app.state.store, run_id)
        prompt_result = _find_prompt(bundle, prompt_id)
        _validate_token_pos(prompt_result, side, pos, allow_end=True)
        _check_forced_token_bounds(req.forced_token_id, bundle)

        def _rebranch(engine: Any) -> Any:
            _check_forced_token_bounds(req.forced_token_id, bundle, engine=engine)
            kwargs: dict[str, Any] = {"max_new_tokens": req.max_new_tokens}
            sig = inspect.signature(engine.rebranch)
            if "side" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            ):
                kwargs["side"] = side
            return engine.rebranch(prompt_result, pos, req.forced_token_id, **kwargs)

        result = _use_live_engine(
            bundle,
            _rebranch,
            allow_attach=req.attach,
            missing_detail="Live local DiffEngine worker is required for Edit & Re-branch",
        )
        return result.model_dump()

    @app.get("/api/runs/{run_id}/tokens/{token_ref:path}/snippet", dependencies=[Depends(verify_token)])
    def api_token_snippet(run_id: str, token_ref: str) -> dict[str, str]:
        from difflens.engine.snippets import generate_repro_snippet

        try:
            prompt_id, side, pos = parse_token_ref(token_ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        bundle = _load_run_or_404(app.state.store, run_id)
        prompt_result = _find_prompt(bundle, prompt_id)
        _validate_token_pos(prompt_result, side, pos, allow_end=False)
        try:
            snippet = generate_repro_snippet(bundle, prompt_result, pos, side=side)
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"token_ref": token_ref, "snippet": snippet}

    # ------------------------------------------------------------------
    # Annotations, Pinning, HTML Export, Worker Unload
    # ------------------------------------------------------------------

    @app.post("/api/runs/{run_id}/annotations", dependencies=[Depends(verify_token)])
    def api_add_annotation(run_id: str, req: AnnotationCreateRequest) -> dict[str, Any]:
        bundle = _load_run_or_404(app.state.store, run_id)
        _find_prompt(bundle, req.prompt_id)
        ann = Annotation(
            prompt_id=req.prompt_id,
            label=req.label,
            note=req.note,
            author=req.author,
        )
        app.state.store.add_annotation(run_id, ann)
        return ann.model_dump()

    @app.put("/api/runs/{run_id}/annotations/{annotation_id}", dependencies=[Depends(verify_token)])
    def api_update_annotation(
        run_id: str, annotation_id: str, req: AnnotationUpdateRequest
    ) -> dict[str, Any]:
        try:
            updated = app.state.store.update_annotation(
                run_id,
                annotation_id,
                label=req.label,
                note=req.note,
                author=req.author,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=f"Annotation '{annotation_id}' not found"
            ) from exc
        return updated.model_dump()

    @app.delete("/api/runs/{run_id}/annotations/{annotation_id}", dependencies=[Depends(verify_token)])
    def api_delete_annotation(run_id: str, annotation_id: str) -> dict[str, Any]:
        try:
            deleted = app.state.store.delete_annotation(run_id, annotation_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc
        if not deleted:
            raise HTTPException(
                status_code=404, detail=f"Annotation '{annotation_id}' not found"
            )
        return {"deleted": True, "id": annotation_id}

    @app.post("/api/runs/{run_id}/pin", dependencies=[Depends(verify_token)])
    def api_pin_prompt(run_id: str, req: PinRequest) -> dict[str, Any]:
        bundle = _load_run_or_404(app.state.store, run_id)
        p = _find_prompt(bundle, req.prompt_id)
        try:
            extra_checks = _build_check_from_shorthand(req.check)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_printable(str(exc))) from exc
        item = _prompt_item_from_result(p, tag_override=req.tag, extra_checks=extra_checks)
        try:
            dest = pin_to_suite_file(req.suite_path, item)
        except (ValueError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail=_printable(f"Cannot pin to '{req.suite_path}': {exc}"),
            ) from exc
        return {"pinned": True, "prompt_id": p.prompt_id, "suite_path": str(dest)}

    @app.get("/api/runs/{run_id}/export.html", response_class=HTMLResponse, dependencies=[Depends(verify_token)])
    def api_export_html(run_id: str) -> HTMLResponse:
        bundle = _load_run_or_404(app.state.store, run_id)
        html = export_run_html(bundle)
        return HTMLResponse(
            content=html,
            media_type="text/html",
            headers={"Content-Disposition": f'inline; filename="difflens-{run_id}.html"'},
        )

    @app.post("/api/worker/unload", dependencies=[Depends(verify_token)])
    def api_worker_unload() -> dict[str, Any]:
        with app.state.engine_lock:
            unloaded = _unload_active_engine_locked()
            _free_device_cache()
        if unloaded:
            return {"unloaded": True}
        return {"unloaded": False, "message": "No active worker loaded"}

    return app
