"""Self-contained offline HTML report exporter for DiffLens runs (zero external CDNs).

The report inlines the same CSS and JavaScript that the live web UI serves, so both show a run the same way.
"""

from __future__ import annotations

import html as html_lib
from pathlib import Path

from difflens.schemas import RunBundle

WEB_DIR = Path(__file__).resolve().parent / "web"
_REPORT_STYLES = ("tokens.css", "base.css", "run.css")
_REPORT_SCRIPTS = (
    "core.js",
    "explainer.js",
    "insights.js",
    "controls.js",
    "charts.js",
    "measures.js",
    "internals.js",
    "run_view.js",
    "report.js",
)


def _safe_embed_json(raw_json: str) -> str:
    """Safely escape JSON for embedding inside an HTML <script> tag."""
    return (
        raw_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _read_inline_assets(names: tuple[str, ...], *, tag: str) -> str:
    """Join web assets for one inline `<style>` or `<script>` element."""
    text = "\n".join((WEB_DIR / name).read_text(encoding="utf-8") for name in names)
    lowered = text.lower()
    if f"</{tag}" in lowered or "<!--" in lowered:
        raise ValueError(f"Web assets {names} contain markup that would end an inline <{tag}> element")
    return text


def export_run_html(bundle: RunBundle, output_path: Path | None = None) -> str:
    """Build a single self-contained offline HTML report for a RunBundle.

    Embeds sanitized JSON with zero external CDN dependencies. If ``output_path`` is
    provided, writes the report to disk and returns the HTML string.
    """
    styles = _read_inline_assets(_REPORT_STYLES, tag="style")
    # core.js sets the saved theme on <html>, so it runs in the head, before the first paint.
    head_script = _read_inline_assets(_REPORT_SCRIPTS[:1], tag="script")
    scripts = _read_inline_assets(_REPORT_SCRIPTS[1:], tag="script")
    safe_json = _safe_embed_json(bundle.model_dump_json())
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DiffLens report {html_lib.escape(bundle.run_id)}</title>
<style>
{styles}
</style>
<script>
{head_script}
</script>
</head>
<body>
<div class="report"><header class="topbar"></header><main id="run-view" class="run"></main></div>
<noscript><p class="empty">This report needs JavaScript. It works offline and loads nothing from the network.</p></noscript>
<script id="difflens-bundle" type="application/json">{safe_json}</script>
<script>
{scripts}
</script>
</body>
</html>
"""

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html, encoding="utf-8")

    return html
