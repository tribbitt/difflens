"""Runs tests/js with node. The server gives the expected values, so the page reads the same inputs in the same way."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from difflens.api import _build_check_from_shorthand
from difflens.specs import parse_model_ref

REFS = [
    "org/model", "org/model@main", f"org/model@{'0' * 40}", "gpu1:/data/m", "gpu1:runs/m", "me@gpu1:/data/m",
    "ssh://gpu1/data/m", "ssh://me@gpu1/data/m", "/data/m", "~/m", "./m", "../m", "/data/a:b", "/data/m@v2",
]  # fmt: skip
CHECKS = [
    "", "  ", "json", " json ", "JSON", "no_loop", "contains:Tokyo", "contains:a:b", "not_contains:sorry",
    "regex:^\\d+$", "Tokyo", "conatins:Tokyo", "contains: x", "Contains:x",
]  # fmt: skip


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_logic() -> None:
    refs = [{"raw": raw, **parse_model_ref(raw).model_dump(include={"kind", "host", "path"})} for raw in REFS]
    checks = [{"text": text, "check": next((c.model_dump() for c in _build_check_from_shorthand(text)), None)} for text in CHECKS]
    env = {**os.environ, "DIFFLENS_FACTS": json.dumps({"refs": refs, "checks": checks})}
    script = Path(__file__).parent / "js" / "logic.test.mjs"
    result = subprocess.run(["node", "--test", str(script)], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
