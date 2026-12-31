"""Runs tests/js with node. The server gives the expected values, so the page reads the same inputs in the same way."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from difflens.measures import apply_measure_scores, apply_measures_to_bundle, parse_measure, score_rule_value
from difflens.prompts import check_from_shorthand
from difflens.schemas import ModelRef, PromptDiffResult, RunBundle, UnmatchedPrompt
from difflens.specs import parse_model_ref

REFS = [
    "org/model", "org/model@main", f"org/model@{'0' * 40}", "gpu1:/data/m", "gpu1:runs/m", "me@gpu1:/data/m",
    "ssh://gpu1/data/m", "ssh://me@gpu1/data/m", "/data/m", "~/m", "./m", "../m", "/data/a:b", "/data/m@v2",
]  # fmt: skip
# What the pin form can send, with the values that the page test types.
CHECKS = ["json", "no_loop", "contains:Tokyo", "not_contains:Tokyo", "regex:^a"]
# Text that a person types for "Times a text appears", with characters that mean something in a pattern.
TYPED = ["a.b (c)*", "$5 [x]", "what?", "C++", "back\\slash", "^start|end$", "{2}"]
WEB = Path(__file__).parents[1] / "src" / "difflens" / "web"


def measured_run() -> dict:
    """A small finished run that the core measured: words get fewer, a judged scale has one prompt with no scores."""
    answers = [
        ("one two three four five six", "one two"),
        ("one two three", "one"),
        ("a b", "a b c d"),
        ("same text", "same text"),
    ]
    prompts = [
        PromptDiffResult(
            prompt_id=f"p{i}", prompt_text=f"Prompt {i}", text_a=a, text_b=b, stop_reason_a="eos", stop_reason_b="eos"
        )
        for i, (a, b) in enumerate(answers, 1)
    ]
    bundle = RunBundle(
        run_id="run_web01",
        fingerprint="fp",
        status="completed",
        prompts=prompts,
        model_a=ModelRef(raw="/m/a", kind="local", path="/m/a"),
        model_b=ModelRef(raw="/m/b", kind="local", path="/m/b"),
    )
    specs = [
        {"name": "words", "rule": "words", "better": "higher"},
        {"name": "polite", "ask": "How polite?", "scale": [1, 5], "better": "higher"},
    ]
    apply_measures_to_bundle(bundle, [parse_measure(s) for s in specs])
    rows = [
        {"measure": "polite", "prompt_id": pid, "side": side, "value": v}
        for pid, a, b in [("p1", 4, 2), ("p2", 3, 3), ("p3", 2, 5)]
        for side, v in (("a", a), ("b", b))
    ]
    bundle.measures = apply_measure_scores(bundle, rows)
    return bundle.model_dump(include={"run_id", "status", "mode", "model_a", "model_b", "prompts", "measures", "noise_floor_kl"})


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_logic() -> None:
    refs = [{"raw": raw, **parse_model_ref(raw).model_dump(include={"kind", "host", "path"})} for raw in REFS]
    checks = {c: check_from_shorthand(c)[0].model_dump(include={"type", "value", "pattern"}) for c in CHECKS}
    unmatched = [
        UnmatchedPrompt(prompt_id=f"q{side}", side=side, prompt="Name a color.", answer="Blue").model_dump() for side in "ab"
    ]
    facts = {"refs": refs, "checks": checks, "unmatched": unmatched, "measured_run": measured_run()}
    env = {**os.environ, "DIFFLENS_FACTS": json.dumps(facts)}
    script = Path(__file__).parent / "js" / "logic.test.mjs"
    result = subprocess.run(["node", "--test", str(script)], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_add_measure_form_makes_specs_that_the_server_takes() -> None:
    """Each way of the form gives a spec that parses, and typed text is found as it was typed, not as a pattern."""
    script = f"""
    const fs = require("fs"), vm = require("vm");
    const DOMParser = class {{ parseFromString() {{ return {{ querySelector: () => ({{ namespaceURI: "svg" }}) }}; }} }};
    const FL = vm.runInContext(["core.js", "explainer.js", "measures.js"].map((f) => fs.readFileSync({json.dumps(str(WEB))} + "/" + f, "utf8")).join("\\n") + "\\nFL;", vm.createContext({{ DOMParser, console, URLSearchParams }}));
    const typed = {json.dumps(TYPED)};
    const ways = Object.keys(FL.measures.WAYS).map((way) => FL.measures.buildSpec({{ way, name: way, text: "x", ask: "Is it good?", low: "1", high: "5", labels: "formal, casual", better: "" }}).spec);
    const counts = typed.map((text) => FL.measures.buildSpec({{ way: "count", name: "n", text }}).spec.rule);
    const after = FL.measures.buildSpec({{ way: "number", name: "n", text: "Score (out of 5):" }}).spec.rule;
    console.log(JSON.stringify({{ ways, counts, after }}));
    """
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    for spec in out["ways"]:
        parse_measure(spec)
    for text, rule in zip(TYPED, out["counts"], strict=True):
        measure = parse_measure({"name": "n", "rule": rule})
        assert score_rule_value(measure, f"{text} and {text.upper()}, then {text}") == 3, rule
        assert score_rule_value(measure, "nothing like it") == 0, rule
    number = parse_measure({"name": "n", "rule": out["after"]})
    assert score_rule_value(number, "Score (out of 5): 4.5. Later 9") == 4.5
    assert score_rule_value(number, "No score here") is None
