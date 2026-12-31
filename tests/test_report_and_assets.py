"""Tests for the HTML report and the files of the page that it shares."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient
from support import make_rich_bundle

from difflens.api import create_app
from difflens.export_html import export_run_html
from difflens.storage import RunStore


def test_export_html_self_contained_and_escaped(tmp_path: Path) -> None:
    bundle = make_rich_bundle("run_html01", include_xss_payload=True)
    out_file = tmp_path / "report.html"
    html = export_run_html(bundle, output_path=out_file)

    assert out_file.is_file()
    assert out_file.read_text(encoding="utf-8") == html

    # No external CDN scripts or stylesheets
    assert not re.search(r"<script[^>]+src=", html, re.IGNORECASE)
    assert "http://" not in html
    assert "https://" not in html

    # Malicious <!-- comment --> and </script> inside model completion are safely escaped inside embedded JSON
    m = re.search(r'<script id="difflens-bundle" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert m is not None
    embedded_raw = m.group(1)
    assert "</script>" not in embedded_raw
    assert "<!--" not in embedded_raw
    assert "<" not in embedded_raw
    assert ">" not in embedded_raw
    assert "&" not in embedded_raw
    assert "\u2028" not in embedded_raw
    assert "\u2029" not in embedded_raw
    assert "\\u003c/script\\u003e" in embedded_raw
    assert "\\u003c!-- comment --\\u003e" in embedded_raw
    parsed = json.loads(embedded_raw)
    assert parsed["run_id"] == "run_html01"
    assert "<!-- comment --></script>" in parsed["prompts"][0]["text_b"]

    # Key UI / visualization elements present
    assert '"Regressed"' in html  # the filter of the prompt list
    assert "Gap between the models" in html  # delta logit lens
    assert "Layer differences" in html  # block-level DLA
    assert "Internal state" in html  # residual stream shift


def test_web_assets_served_offline_safe_and_shared_with_report(tmp_path: Path) -> None:
    from difflens.export_html import WEB_DIR

    client = TestClient(create_app(store=RunStore(home=tmp_path / "web_home"), auth_token="tok_web"))
    index = client.get("/").text
    refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index)
    assert refs
    for ref in refs:
        res = client.get(ref)
        assert res.status_code == 200, ref
        assert res.headers["cache-control"] == "no-cache"
        assert res.headers["content-type"].startswith("text/css" if ref.endswith(".css") else "text/javascript")

    # Only .css and .js files inside web/ are served
    for bad in ("index.html", "missing.js", "..%2Fapi.py", "%2e%2e%2fapi.py"):
        assert client.get(f"/assets/{bad}").status_code == 404

    # Offline use, and no HTML string sinks for untrusted prompts and completions
    for path in (p for p in WEB_DIR.iterdir() if p.is_file()):
        text = path.read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, path.name
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert f".{sink}" not in text and f"{sink}(" not in text, f"{sink} in {path.name}"

    # The report runs the same view code as the live UI
    html = export_run_html(make_rich_bundle("run_shared"))
    assert (WEB_DIR / "run_view.js").read_text(encoding="utf-8") in html
