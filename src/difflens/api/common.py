"""What all routes share: the session token, and lookups that answer with 4xx."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException, Request, status

from difflens.schemas import (
    PromptDiffResult,
    RunBundle,
)
from difflens.storage import RunStore

COOKIE_NAME = "difflens_token"


def printable(value: object) -> str:
    """Escape half surrogate pairs from a request body, because an error response must be valid UTF-8."""
    return str(value).encode("utf-8", "backslashreplace").decode("utf-8")


def tokens_match(candidate: str | None, expected: str) -> bool:
    """Constant-time token comparison safe for arbitrary non-ASCII Unicode strings."""
    if not candidate:
        return False
    try:
        return secrets.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeError:
        return False


def verify_token(request: Request) -> None:
    expected: str = request.app.state.auth_token
    candidate = request.headers.get("X-DiffLens-Token") or request.query_params.get("token") or request.cookies.get(COOKIE_NAME)
    if not tokens_match(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: missing or invalid DiffLens session token",
        )


@contextmanager
def run_lookup(run_id: str) -> Iterator[None]:
    """Answer 404 for a run that does not exist, and 400 for a run ID that is not valid."""
    try:
        yield
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run '{printable(run_id)}' not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=printable(exc)) from exc


def load_run_or_404(store: RunStore, run_id: str) -> RunBundle:
    with run_lookup(run_id):
        return store.load_run(run_id)


def find_prompt(bundle: RunBundle, prompt_id: str) -> PromptDiffResult:
    for p in bundle.prompts:
        if p.prompt_id == prompt_id:
            return p
    raise HTTPException(
        status_code=404,
        detail=f"Prompt '{printable(prompt_id)}' not found in run '{bundle.run_id}'",
    )
