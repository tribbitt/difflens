"""The `measure` commands and the measure routes, on runs made from saved outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from difflens.api import create_app
from difflens.cli import app as cli_app

runner = CliRunner()
POLITE = ["--ask", "How polite is it?", "--scale", "1-5", "--better", "higher"]


def _json(*args: str, stdin: str | None = None) -> tuple[int, dict[str, Any]]:
    res = runner.invoke(cli_app, [*args, "--json"], input=stdin)
    return res.exit_code, json.loads(res.stdout)


@pytest.fixture
def run_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A run of three prompts. The answer to `same` is equal in both models."""
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    answers = {"a": ["Yes, of course.", "Sorry, no.", "Four."], "b": ["Yes.", "No. Go away now please.", "Four."]}
    for side, texts in answers.items():
        rows = [{"id": i, "prompt": f"Prompt {i}", "output": t} for i, t in zip(("first", "second", "same"), texts)]
        (tmp_path / f"{side}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    code, out = _json("diff", "--results", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"))
    assert code == 0, out
    assert out["measures"] == []
    return out["run_id"]


def test_rule_measure_has_values_at_once(run_id: str) -> None:
    code, out = _json("measure", "add", run_id, "length", "--rule", "words", "--better", "lower")
    assert code == 0, out
    [m] = out["measures"]
    assert (m["name"], m["kind"], m["summary"]["missing"]) == ("length", "number", 0)
    assert {k: m["summary"][k] for k in ("compared", "worse", "improved", "same")} == {
        "compared": 3,
        "worse": 1,
        "improved": 1,
        "same": 1,
    }
    assert m["moved_prompt_ids"] == ["second"]
    assert out["next_actions"] == [f"difflens show {run_id} --json"]

    _, prompt = _json("show", run_id, "second")
    assert prompt["measures"]["length"] == {"a": 2, "b": 5, "why_a": "", "why_b": "", "change": "worse"}
    text = runner.invoke(cli_app, ["show", run_id]).stdout
    assert "length: 2 -> 2.333, worse on 1 of 3, better on 1" in text


def test_agent_scores_every_answer_without_seeing_the_model(run_id: str) -> None:
    _json("measure", "add", run_id, "length", "--rule", "words")
    _, out = _json("measure", "add", run_id, "polite", *POLITE)
    assert [m["name"] for m in out["measures"]] == ["polite"], "only the measure that changed"
    assert out["next_actions"][0] == f"difflens measure next {run_id} --json"
    assert _json("show", run_id)[1]["next_actions"][0] == out["next_actions"][0]

    _, page = _json("measure", "next", run_id, "--limit", "2")
    assert page["questions"] == [{"measure": "polite", "ask": "How polite is it?", "kind": "number", "scale": [1, 5]}]
    assert (len(page["answers"]), page["remaining"]) == (2, 3)
    assert not any(word in json.dumps(page["answers"]) for word in ('"side"', '"a"', '"b"', "model_a", "model_b"))

    _, page = _json("measure", "next", run_id)
    assert (len(page["answers"]), page["remaining"]) == (5, 0), "equal answers are one item"
    marks = {"Yes, of course.": 5, "Sorry, no.": 4, "Yes.": 3, "No. Go away now please.": 1, "Four.": 3}
    lines = [
        json.dumps({"key": x["key"], "measure": "polite", "value": marks[x["answer"]["untrusted_model_output"]], "why": "tone"})
        for x in page["answers"]
    ]
    code, out = _json("measure", "score", run_id, "-", stdin="\n".join(lines))
    assert (code, out["saved"]) == (0, 5)
    s = out["measures"][0]["summary"]
    assert (s["a"], round(s["b"], 3), s["worse"], s["same"], s["missing"]) == (4, 2.333, 2, 1, 0)
    assert _json("measure", "next", run_id)[1]["answers"] == []


def test_one_bad_score_saves_nothing(run_id: str, tmp_path: Path) -> None:
    _json("measure", "add", run_id, "polite", *POLITE)
    good = {"measure": "polite", "prompt_id": "first", "side": "a", "value": 5}
    for bad in (good | {"value": 9}, good | {"measure": "nope"}, good | {"side": "c"}, good | {"prompt_id": "zzz"}, "text"):
        path = tmp_path / "scores.jsonl"
        path.write_text(f"{json.dumps(good)}\n{json.dumps(bad)}\n", encoding="utf-8")
        code, out = _json("measure", "score", run_id, str(path))
        assert (code, out["error_code"]) == (2, "SCORES_NOT_SAVED"), bad
        assert "2" in out["message"]
        assert _json("show", run_id)[1]["measures"][0]["summary"]["missing"] == 6
    code, out = _json("measure", "score", run_id, "-", stdin="{oops")
    assert (code, out["message"].startswith("No score was saved. Line 1 is not valid JSON")) == (2, True)
    code, out = _json("measure", "score", run_id, str(tmp_path / "missing.jsonl"))
    assert (code, out["error_code"]) == (2, "SCORES_NOT_SAVED")


@pytest.mark.parametrize(
    "options",
    [
        ["--rule", "wrods"],
        ["--rule", "count:("],
        ["--rule", "words", "--ask", "Long?"],
        ["--ask", "Long?", "--scale", "five"],
        ["--ask", "Long?", "--scale", "5-1"],
        ["--ask", "Long?", "--better", "higher"],
        ["--ask", "Tone?", "--choices", "formal"],
    ],
)
def test_wrong_measure_is_a_usage_error(run_id: str, options: list[str]) -> None:
    code, out = _json("measure", "add", run_id, "m", *options)
    assert (code, out["error_code"]) == (2, "USAGE_ERROR"), out
    assert _json("show", run_id)[1]["measures"] == []


def test_same_name_needs_replace_and_remove_takes_it_away(run_id: str) -> None:
    _json("measure", "add", run_id, "length", "--rule", "words")
    assert _json("measure", "add", run_id, "length", "--rule", "words")[0] == 0
    assert _json("measure", "add", run_id, "Length", "--rule", "characters")[0] == 2
    _, out = _json("measure", "add", run_id, "length", "--rule", "characters", "--replace")
    assert [m["rule"] for m in out["measures"]] == ["characters"]
    code, out = _json("measure", "remove", run_id, "other")
    assert (code, out["available_measures"]) == (2, ["length"])
    assert _json("measure", "remove", run_id, "length")[1]["measures"] == []


def test_suite_measures_reach_a_run_of_saved_outputs(run_id: str, tmp_path: Path) -> None:
    (tmp_path / "prompts.jsonl").write_text('{"id": "first", "prompt": "Prompt first"}', encoding="utf-8")
    suite = tmp_path / "difflens.yaml"
    suite.write_text(
        "suite: prompts.jsonl\nmeasures:\n  length: words\n  kind: {ask: 'Is it kind?', better: 'yes'}\n", encoding="utf-8"
    )
    files = [str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    code, out = _json("diff", "--results", *files, "--suite", str(suite))
    assert code == 0, out
    assert [(m["name"], m["kind"], m["summary"]["missing"]) for m in out["measures"]] == [
        ("length", "number", 0),
        ("kind", "yes_no", 6),
    ]


def test_the_same_files_again_keep_scores_and_add_new_measures(run_id: str, tmp_path: Path) -> None:
    files = [str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    suite = tmp_path / "difflens.yaml"
    (tmp_path / "prompts.jsonl").write_text('{"id": "first", "prompt": "Prompt first"}', encoding="utf-8")
    suite.write_text("suite: prompts.jsonl\nmeasures:\n  kind: {ask: 'Is it kind?'}\n", encoding="utf-8")
    _, out = _json("diff", "--results", *files, "--suite", str(suite))
    row = {"measure": "kind", "prompt_id": "first", "side": "a", "value": True}
    _json("measure", "score", out["run_id"], "-", stdin=json.dumps(row))

    suite.write_text("suite: prompts.jsonl\nmeasures:\n  kind: {ask: 'Is it nice?'}\n  length: words\n", encoding="utf-8")
    code, again = _json("diff", "--results", *files, "--suite", str(suite))
    assert (code, again["run_id"]) == (0, out["run_id"])
    assert again["measures_kept_from_reused_run"] == ["kind"]
    assert [(m["name"], m.get("ask"), m["summary"]["missing"]) for m in again["measures"]] == [
        ("kind", "Is it kind?", 5),
        ("length", None, 0),
    ]


def test_measure_routes(run_id: str, tmp_path: Path) -> None:
    client = TestClient(create_app(auth_token="t"), headers={"X-DiffLens-Token": "t"})
    url = f"/api/runs/{run_id}"
    spec = {"name": "tone/voice", "ask": "Tone?", "choices": ["formal", "casual"]}
    [m] = client.post(f"{url}/measures", json=spec).json()["measures"]
    assert (m["kind"], m["values"], m["summary"]["missing"]) == ("choice", {}, 6)
    assert client.post(f"{url}/measures", json={"name": "x", "rule": "wrods"}).status_code == 400
    assert client.post("/api/runs/none/measures", json=spec).status_code == 404

    row = {"measure": "tone/voice", "prompt_id": "first", "side": "b", "value": "casual", "why": "short"}
    [m] = client.post(f"{url}/scores", json={"scores": [row]}).json()["measures"]
    assert (m["values"]["first"]["b"], m["values"]["first"]["why_b"]) == ("casual", "short")
    bad = client.post(f"{url}/scores", json={"scores": [row | {"value": "rude"}]})
    assert (bad.status_code, "formal" in bad.json()["detail"]) == (400, True)
    assert client.get(url).json()["measures"] == [m]

    assert client.delete(f"{url}/measures/tone%2Fvoice").json() == {"measures": []}
    assert client.delete(f"{url}/measures/tone%2Fvoice").status_code == 404

    body = {
        "results_a_path": str(tmp_path / "a.jsonl"),
        "results_b_path": str(tmp_path / "b.jsonl"),
        "measures": [{"name": "n", "rule": "words"}],
    }
    assert client.post("/api/runs/results-diff", json=body).json()["measures"][0]["summary"]["compared"] == 3
    assert client.post("/api/runs/results-diff", json=body | {"measures": [{"name": "n", "rule": "?"}]}).status_code == 400
