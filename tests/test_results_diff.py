"""Unit tests for zero-VRAM JSONL results diffing (results_diff.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from difflens.checks import (
    load_suite,
)
from difflens.results_diff import load_results_jsonl, run_results_diff

# ---------------------------------------------------------------------------
# Helpers to build synthetic checkpoints on disk (zero VRAM, milliseconds)
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_results_jsonl_flexible_keys(tmp_path: Path) -> None:
    p = _write_jsonl(
        tmp_path / "eval.jsonl",
        [
            {
                "task_id": 0,
                "question": "What is 2+2?",
                "prediction": "4",
                "score": 1.0,
                "finish_reason": "stop",
                "tag": "guard",
                "category": "math",
            },
            {
                "doc_id": "d1",
                "messages": [{"role": "user", "content": "Say hi"}],
                "completion": "Hello!",
                "is_correct": False,
                "finish_reason": "length",
            },
        ],
    )
    rows = load_results_jsonl(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "0"
    assert rows[0]["prompt"] == "What is 2+2?"
    assert rows[0]["output"] == "4"
    assert rows[0]["passed"] is True
    assert rows[0]["stop_reason"] == "eos"

    assert rows[1]["id"] == "d1"
    assert "user: Say hi" in rows[1]["prompt"]
    assert rows[1]["passed"] is False
    assert rows[1]["stop_reason"] == "max_tokens"


def test_run_results_diff_regressions_think_truncation_loop_and_k_samples(tmp_path: Path) -> None:
    suite_file = _write_jsonl(
        tmp_path / "suite.jsonl",
        [
            {
                "id": "guard_json",
                "tag": "guard",
                "category": "format",
                "prompt": "Return JSON with key ok.",
                "checks": ["json"],
            },
            {
                "id": "target_reason",
                "tag": "target",
                "category": "reasoning",
                "prompt": "Compute 12 * 13.",
                "checks": [{"type": "contains", "value": "156", "name": "has_156"}],
            },
            {
                "id": "guard_loop",
                "tag": "guard",
                "category": "stability",
                "prompt": "Summarize in one sentence.",
                "checks": ["no_loop"],
            },
            {
                "id": "guard_ksample",
                "tag": "guard",
                "category": "coding",
                "prompt": "Write add(a, b).",
            },
        ],
    )

    loop_text = "The result is repeating forever. " * 10
    results_a = _write_jsonl(
        tmp_path / "results_a.jsonl",
        [
            {
                "id": "guard_json",
                "output": '{"ok": true}',
                "passed": True,
                "finish_reason": "stop",
            },
            {
                "id": "target_reason",
                "output": "<think>12 * 10 = 120, plus 24 = 144</think>\nThe answer is 144.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_loop",
                "output": "Short clean summary.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_ksample",
                "samples": [
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a - b", "passed": False, "stop_reason": "eos"},
                ],
            },
        ],
    )
    results_b = _write_jsonl(
        tmp_path / "results_b.jsonl",
        [
            {
                "id": "guard_json",
                "output": "Sure! Here is your answer: ok = true (truncated",
                "passed": False,
                "finish_reason": "length",
            },
            {
                "id": "target_reason",
                "output": "<think>12 * 10 = 120, plus 36 = 156</think>\nThe answer is 156.",
                "finish_reason": "stop",
            },
            {
                "id": "guard_loop",
                "output": loop_text,
                "finish_reason": "stop",
            },
            {
                "id": "guard_ksample",
                "samples": [
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a + b", "passed": True, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a * b", "passed": False, "stop_reason": "eos"},
                    {"output": "def add(a, b): return a - b", "passed": False, "stop_reason": "eos"},
                ],
            },
        ],
    )

    bundle = run_results_diff(results_a, results_b, suite_path=suite_file)

    assert bundle.mode == "results_diff"
    assert bundle.status == "completed"
    assert len(bundle.prompts) == 4
    assert bundle.sampling.k == 4

    # Triage sorting: guard pass->fail regressions MUST rank at the top!
    top_ids = [p.prompt_id for p in bundle.prompts[:2]]
    assert set(top_ids) == {"guard_json", "guard_loop"}
    assert bundle.prompts[0].triage_score >= bundle.prompts[1].triage_score >= bundle.prompts[2].triage_score

    by_id = {p.prompt_id: p for p in bundle.prompts}

    # Guard JSON regression + truncation detection
    gj = by_id["guard_json"]
    assert gj.check_delta == "pass->fail"
    assert gj.stop_reason_a == "eos"
    assert gj.stop_reason_b == "max_tokens"
    assert gj.calibrated_divergence > 0.0

    # Target reasoning improvement + <think> segmentation
    tr = by_id["target_reason"]
    assert tr.check_delta == "fail->pass"
    assert any(s.kind == "think" for s in tr.segments_a)
    assert any(s.kind == "answer" for s in tr.segments_b)

    # Loop detection overrides finish_reason="stop" -> "loop" and fails no_loop check
    gl = by_id["guard_loop"]
    assert gl.stop_reason_b == "loop"
    assert gl.check_delta == "pass->fail"

    # k-sample paired pass rates + explicit small-k caution note
    gk = by_id["guard_ksample"]
    assert gk.k_samples == 4
    assert gk.pass_count_a == 3
    assert gk.pass_count_b == 2
    assert gk.sample_caution is not None
    assert "3/4 -> 2/4" in gk.sample_caution
    assert "weak statistical evidence" in gk.sample_caution.lower()

    # Coverage & plain-English verdict
    assert bundle.coverage.guard_regressions == 2
    assert bundle.coverage.target_improvements == 1
    assert bundle.coverage.truncations_b == 1
    assert bundle.coverage.loops_b == 1
    assert "regressed" in bundle.verdict.lower()
    assert "max_tokens" in bundle.verdict
    assert "repetition loops" in bundle.verdict.lower()

    # Fingerprint determinism
    bundle2 = run_results_diff(results_a, results_b, suite_path=suite_file)
    assert bundle2.fingerprint == bundle.fingerprint


def test_results_diff_positional_fallback_without_ids(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"input": "Hello", "response": "Hi there!", "correct": True},
            {"input": "Bye", "response": "Goodbye!", "correct": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "b.jsonl",
        [
            {"input": "Hello", "response": "Hi there!", "correct": True},
            {"input": "Bye", "response": "ERROR", "correct": False},
        ],
    )
    bundle = run_results_diff(ra, rb)
    assert len(bundle.prompts) == 2
    assert bundle.prompts[0].prompt_id == "p2"
    assert bundle.prompts[0].check_delta == "pass->fail"
    assert bundle.prompts[1].prompt_id == "p1"
    assert bundle.prompts[1].calibrated_divergence == 0.0


def test_results_diff_disjoint_ids_raises_value_error(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "disjoint_a.jsonl",
        [
            {"id": "a1", "prompt": "Q1", "output": "ok", "passed": True},
            {"id": "a2", "prompt": "Q2", "output": "ok", "passed": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "disjoint_b.jsonl",
        [
            {"id": "b1", "prompt": "Q1", "output": "bad", "passed": False},
            {"id": "b2", "prompt": "Q2", "output": "bad", "passed": False},
        ],
    )
    with pytest.raises(ValueError, match="Zero matching prompt IDs"):
        run_results_diff(ra, rb)


def test_results_diff_duplicate_ids_grouped_and_unmatched_counted(tmp_path: Path) -> None:
    ra = _write_jsonl(
        tmp_path / "dup_a.jsonl",
        [
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "3", "passed": False, "stop_reason": "eos"},
            {"id": "only_a", "prompt": "Extra A", "output": "a", "passed": True},
        ],
    )
    rb = _write_jsonl(
        tmp_path / "dup_b.jsonl",
        [
            {"id": "p1", "prompt": "Solve x+1=3", "output": "9", "passed": False, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "8", "passed": False, "stop_reason": "eos"},
            {"id": "p1", "prompt": "Solve x+1=3", "output": "2", "passed": True, "stop_reason": "eos"},
            {"id": "only_b1", "prompt": "Extra B1", "output": "b1", "passed": True},
            {"id": "only_b2", "prompt": "Extra B2", "output": "b2", "passed": False},
        ],
    )

    bundle = run_results_diff(ra, rb)
    assert len(bundle.prompts) == 1
    p1 = bundle.prompts[0]
    assert p1.prompt_id == "p1"
    # Grouped into k=3 samples instead of overwriting with last row (which would have been False -> True)
    assert p1.k_samples == 3
    assert p1.pass_count_a == 2
    assert p1.pass_count_b == 1
    assert p1.passed_a is True
    assert p1.passed_b is False
    assert p1.check_delta == "pass->fail"
    assert p1.sample_caution is not None
    assert "2/3 -> 1/3" in p1.sample_caution

    assert bundle.coverage.unmatched_a == 1
    assert bundle.coverage.unmatched_b == 2
    assert "1 prompt ID(s) only in A" in bundle.coverage.untested_note
    assert "2 prompt ID(s) only in B" in bundle.coverage.untested_note


def test_results_diff_preserves_original_prompt_item(tmp_path: Path) -> None:
    suite_file = _write_jsonl(
        tmp_path / "suite_chat.jsonl",
        [
            {
                "id": "chat_1",
                "tag": "target",
                "category": "formatting",
                "messages": [{"role": "user", "content": "Return JSON"}],
                "checks": ["json"],
            }
        ],
    )
    ra = _write_jsonl(
        tmp_path / "chat_a.jsonl",
        [
            {"id": "chat_1", "output": '{"ok": true}'},
            {
                "id": "adhoc_msg",
                "tag": "guard",
                "category": "safety",
                "messages": [{"role": "user", "content": "Say hello"}],
                "output": "Hello!",
            },
        ],
    )
    rb = _write_jsonl(
        tmp_path / "chat_b.jsonl",
        [
            {"id": "chat_1", "output": "not json"},
            {
                "id": "adhoc_msg",
                "tag": "guard",
                "category": "safety",
                "messages": [{"role": "user", "content": "Say hello"}],
                "output": "Hi!",
            },
        ],
    )

    bundle = run_results_diff(ra, rb, suite_path=suite_file)
    by_id = {p.prompt_id: p for p in bundle.prompts}

    chat_1 = by_id["chat_1"]
    assert chat_1.original_prompt is not None
    assert chat_1.original_prompt.id == "chat_1"
    assert chat_1.original_prompt.tag == "target"
    assert chat_1.original_prompt.category == "formatting"
    assert chat_1.original_prompt.messages == [{"role": "user", "content": "Return JSON"}]
    assert len(chat_1.original_prompt.checks) == 1
    assert chat_1.original_prompt.checks[0].type == "json"

    adhoc = by_id["adhoc_msg"]
    assert adhoc.original_prompt is not None
    assert adhoc.original_prompt.id == "adhoc_msg"
    assert adhoc.original_prompt.tag == "guard"
    assert adhoc.original_prompt.category == "safety"
    assert adhoc.original_prompt.messages == [{"role": "user", "content": "Say hello"}]


def test_results_diff_identical_tokens_short_circuits_sequence_matcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identical token sequences return 0.0 without running O(N^2) SequenceMatcher."""
    import difflens.results_diff as rd_mod

    def _forbid(*args: Any, **kwargs: Any):
        raise AssertionError("SequenceMatcher should not run on identical token lists")

    monkeypatch.setattr(rd_mod, "SequenceMatcher", _forbid)
    assert rd_mod._lexical_calibrated_divergence("Hello, world! 42", "hello,   world! 42") == 0.0


def test_jsonl_parse_errors_report_filename_and_line_number(tmp_path: Path) -> None:
    """Bad JSONL in results_diff or suite loading names the file and 1-based line number."""
    from difflens.checks import load_prompts_from_jsonl

    bad_first = tmp_path / "broken_first.jsonl"
    bad_first.write_text("not json at all\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken_first\.jsonl.*line 1"):
        load_results_jsonl(bad_first)

    bad_mid = tmp_path / "eval_b.jsonl"
    bad_mid.write_text('{"id": "p1", "output": "ok"}\n\n{"id": "p2", bad}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"eval_b\.jsonl.*line 3"):
        load_results_jsonl(bad_mid)

    good = tmp_path / "eval_a.jsonl"
    good.write_text('{"id": "p1", "output": "ok"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"eval_b\.jsonl.*line 3"):
        run_results_diff(good, bad_mid)

    bad_suite = tmp_path / "bad_suite.jsonl"
    bad_suite.write_text('{"id": "p1", "prompt": "hi"}\n{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_suite\.jsonl.*line 2"):
        load_prompts_from_jsonl(bad_suite)

    bad_json = tmp_path / "bad_suite.json"
    bad_json.write_text('[\n  {"id": "p1"}\n  bad\n]', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_suite\.json.*line 3"):
        load_suite(bad_json)


def test_results_diff_records_bounded_unmatched_prompts_and_keeps_cli_json_bounded(tmp_path: Path) -> None:
    """results_diff keeps unmatched rows bounded per side and length without affecting verdict/outcomes/CLI JSON."""
    from difflens.cli.output import format_run_summary_json
    from difflens.results_diff import (
        _MAX_UNMATCHED_ANSWER_CHARS,
        _MAX_UNMATCHED_PER_SIDE,
        _MAX_UNMATCHED_PROMPT_CHARS,
    )
    from difflens.schemas import CoverageSummary
    from difflens.storage import RunStore

    # Legacy CoverageSummary without `unmatched` still validates cleanly
    assert CoverageSummary.model_validate({"total_prompts": 1, "unmatched_a": 2}).unmatched == []

    # Baseline matched-only files to verify verdict/outcomes stay identical
    base_a = tmp_path / "base_a.jsonl"
    base_b = tmp_path / "base_b.jsonl"
    shared_row_a = json.dumps({"id": "shared_1", "prompt": "2+2?", "output": "4", "passed": True})
    shared_row_b = json.dumps({"id": "shared_1", "prompt": "2+2?", "output": "4", "passed": True})
    base_a.write_text(shared_row_a + "\n", encoding="utf-8")
    base_b.write_text(shared_row_b + "\n", encoding="utf-8")
    baseline = run_results_diff(base_a, base_b)

    # Files with 205 unmatched rows in A (first has huge prompt/answer) and 203 in B
    extra_a = _MAX_UNMATCHED_PER_SIDE + 5
    extra_b = _MAX_UNMATCHED_PER_SIDE + 3
    lines_a = [shared_row_a]
    for i in range(extra_a):
        prompt_text = ("P" * (_MAX_UNMATCHED_PROMPT_CHARS + 120)) if i == 0 else f"prompt A {i}"
        answer_text = ("A" * (_MAX_UNMATCHED_ANSWER_CHARS + 250)) if i == 0 else f"answer A {i}"
        lines_a.append(json.dumps({"id": f"only_a_{i}", "prompt": prompt_text, "output": answer_text}))
    lines_b = [shared_row_b]
    for i in range(extra_b):
        lines_b.append(json.dumps({"id": f"only_b_{i}", "prompt": f"prompt B {i}", "output": f"answer B {i}"}))

    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text("\n".join(lines_a) + "\n", encoding="utf-8")
    fb.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    bundle = run_results_diff(fa, fb)
    assert bundle.verdict == baseline.verdict
    assert RunStore._bundle_summary(bundle)["outcomes"] == RunStore._bundle_summary(baseline)["outcomes"]
    assert bundle.coverage.total_prompts == 1
    assert bundle.coverage.unmatched_a == extra_a
    assert bundle.coverage.unmatched_b == extra_b

    unmatched = bundle.coverage.unmatched
    a_items = [u for u in unmatched if u.side == "a"]
    b_items = [u for u in unmatched if u.side == "b"]
    assert len(a_items) == _MAX_UNMATCHED_PER_SIDE
    assert len(b_items) == _MAX_UNMATCHED_PER_SIDE
    assert a_items[0].prompt_id == "only_a_0"
    assert len(a_items[0].prompt) == _MAX_UNMATCHED_PROMPT_CHARS
    assert a_items[0].prompt.endswith("…")
    assert len(a_items[0].answer) == _MAX_UNMATCHED_ANSWER_CHARS
    assert a_items[0].answer.endswith("…")
    assert b_items[0].model_dump() == {
        "prompt_id": "only_b_0",
        "side": "b",
        "prompt": "prompt B 0",
        "answer": "answer B 0",
    }

    # CLI --json summary keeps counts but excludes the unmatched list
    store = RunStore(home=tmp_path / "store")
    store.save_run(bundle)
    cli_json = format_run_summary_json(bundle, store)
    assert cli_json["coverage"]["unmatched_a"] == extra_a
    assert cli_json["coverage"]["unmatched_b"] == extra_b
    assert "unmatched" not in cli_json["coverage"]

    # Positional matching (no IDs) also records unmatched trailing rows
    pos_a = tmp_path / "pos_a.jsonl"
    pos_b = tmp_path / "pos_b.jsonl"
    pos_a.write_text(
        json.dumps({"prompt": "q1", "output": "a1"}) + "\n",
        encoding="utf-8",
    )
    pos_b.write_text(
        json.dumps({"prompt": "q1", "output": "b1"}) + "\n" + json.dumps({"prompt": "q2", "output": "b2"}) + "\n",
        encoding="utf-8",
    )
    pos_bundle = run_results_diff(pos_a, pos_b)
    assert pos_bundle.coverage.unmatched_a == 0
    assert pos_bundle.coverage.unmatched_b == 1
    assert [u.model_dump() for u in pos_bundle.coverage.unmatched] == [
        {"prompt_id": "p2", "side": "b", "prompt": "q2", "answer": "b2"}
    ]
