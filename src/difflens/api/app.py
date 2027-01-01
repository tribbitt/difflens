"""Builds the server: the page, its files, and all routes."""

from __future__ import annotations

import secrets
import threading
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse

from difflens import __version__
from difflens.api import machine, runs, tokens
from difflens.api.common import COOKIE_NAME, tokens_match
from difflens.export_html import WEB_DIR
from difflens.storage import get_store, load_prefs

WEB_ASSET_TYPES = {".css": "text/css", ".js": "text/javascript"}


public = APIRouter()


@public.get("/", response_class=HTMLResponse)
def serve_index(request: Request, token_q: str | None = Query(default=None, alias="token")) -> HTMLResponse:
    prefs = load_prefs(request.app.state.store.home)
    attrs = f' data-theme="{prefs["theme"]}" data-sidebar="{prefs["sidebar"]}" data-view="{prefs["view"]}"'
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8").replace("<html", f"<html{attrs}", 1)
    resp = HTMLResponse(content=html, media_type="text/html")
    if tokens_match(token_q, request.app.state.auth_token):
        resp.set_cookie(
            key=COOKIE_NAME,
            value=request.app.state.auth_token,
            httponly=True,
            samesite="lax",
        )
    return resp


@public.get("/assets/{name}", include_in_schema=False)
def serve_asset(name: str) -> FileResponse:
    # Match against the directory listing so a crafted name can never leave WEB_DIR.
    asset = next((p for p in WEB_DIR.iterdir() if p.name == name and p.suffix in WEB_ASSET_TYPES), None)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset '{name}' not found")
    # `no-cache` makes the browser revalidate, so an upgraded server never runs with old scripts.
    return FileResponse(asset, media_type=WEB_ASSET_TYPES[asset.suffix], headers={"Cache-Control": "no-cache"})


@public.get("/api/health")
def api_health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


def create_app(store: Any | None = None, auth_token: str | None = None) -> FastAPI:
    """Create the DiffLens server. Without a store it uses the one of this user."""
    if store is None:
        store = get_store()

    app = FastAPI(title="DiffLens API", version=__version__)
    app.state.store = store
    app.state.auth_token = auth_token if auth_token is not None else secrets.token_urlsafe(24)[:32]
    app.state.is_closing = False
    app.state.active_engine = None
    app.state.active_engine_key = None
    app.state.active_engine_lease = None
    app.state.engine_lock = threading.Lock()
    for router in (public, machine.router, runs.router, tokens.router):
        app.include_router(router)
    return app
