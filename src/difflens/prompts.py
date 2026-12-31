"""Suites, the short form of a check, and how a prompt or a token of a run is named."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml

from difflens.checks import load_suite, pin_prompt_to_suite
from difflens.schemas import (
    CheckSpec,
    DiffLensConfig,
    PromptDiffResult,
    PromptItem,
)

TOKEN_REF_RE = re.compile(r"^(.+)\.(a|b)\.t(\d+)$")


def parse_token_ref(token_ref: str) -> tuple[str, Literal["a", "b"], int]:
    """Parse a token reference like `p3.b.t42` into `(prompt_id, side, token_pos)`."""
    m = TOKEN_REF_RE.match(token_ref.strip())
    if not m:
        raise ValueError(f"Invalid token_ref '{token_ref}'. Expected format '<prompt_id>.<a|b>.t<pos>' (e.g. 'g1.b.t4').")
    prompt_id = m.group(1)
    side: Literal["a", "b"] = m.group(2)  # type: ignore[assignment]
    pos = int(m.group(3))
    return prompt_id, side, pos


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


def count_suite_rows(path: Path) -> tuple[int, str | None]:
    """Row count of a suite, and a note about what is unusual in it."""
    prompts, _, source = load_suite_checked(path)
    empty = sum(1 for p in prompts if not p.prompt and not p.messages)
    if empty:
        return len(prompts), f"{empty} without a prompt"
    return len(prompts), "Uses the built-in prompts" if source.endswith("(smoke_pack)") else None


def count_results_rows(path: Path) -> tuple[int, str | None]:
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


def prompt_item_from_result(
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


def check_from_shorthand(check: str | None) -> list[CheckSpec]:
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
