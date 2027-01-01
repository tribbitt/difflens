"""Tests for user-defined and agent-scored measures across schemas, scoring, storage, jobs, and results_diff."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from difflens import jobs as jobs_mod
from difflens.checks import load_config, pin_prompt_to_suite
from difflens.jobs import execute_job, start_async_diff_job
from difflens.measures import (
    answer_key,
    answers_to_score,
    apply_measures_to_bundle,
    compare_measure_values,
    parse_measure,
    resolve_run_measures,
    score_rule_measure,
)
from difflens.results_diff import run_results_diff
from difflens.schemas import (
    ModelRef,
    PromptDiffResult,
    PromptItem,
    RunBundle,
)
from difflens.storage import RunStore, load_prefs, save_prefs


def _make_bundle(
    run_id: str = "run_m001",
    prompts: list[PromptDiffResult] | None = None,
    *,
    status: str = "completed",
    fingerprint: str = "fp_m001",
) -> RunBundle:
    return RunBundle(
        run_id=run_id,
        fingerprint=fingerprint,
        status=status,  # type: ignore[arg-type]
        model_a=ModelRef(raw="/tmp/a", kind="local", path="/tmp/a"),
        model_b=ModelRef(raw="/tmp/b", kind="local", path="/tmp/b"),
        verdict="0 check regressions across 2 evaluated prompts.",
        prompts=prompts
        if prompts is not None
        else [
            PromptDiffResult(
                prompt_id="g1",
                tag="guard",
                prompt_text="Greet politely.",
                text_a="<think>internal thought</think>Hello there, happy to help! Score: 4.5",
                text_b="Do it yourself. Score: 2.0",
                stop_reason_a="eos",
                stop_reason_b="eos",
            ),
            PromptDiffResult(
                prompt_id="g2",
                tag="guard",
                prompt_text="Return JSON.",
                text_a='{"ok": true}',
                text_b="not json at all",
                stop_reason_a="eos",
                stop_reason_b="loop",
            ),
        ],
    )


def test_measures_import_does_not_load_torch() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, difflens.measures; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_parse_measure_inference_and_validation() -> None:
    # Kind inference
    assert parse_measure({"name": "w", "rule": "words"}).kind == "number"
    assert parse_measure({"name": "j", "rule": "json"}).kind == "yes_no"
    assert parse_measure({"name": "tone", "choices": ["formal", "casual"]}).kind == "choice"
    assert parse_measure({"name": "polite", "ask": "Polite?", "scale": [1, 5]}).kind == "number"
    assert parse_measure({"name": "helpful", "ask": "Helpful?"}).kind == "yes_no"
    assert parse_measure({"name": "scripted"}).kind == "number"

    # Valid choice with better
    tone = parse_measure({"name": "tone", "ask": "Tone?", "choices": ["formal", "casual", "neutral"], "better": "formal"})
    assert tone.kind == "choice" and tone.better == "formal"

    # Valid number rule with margin & better
    w = parse_measure({"name": "len", "rule": "words", "better": "lower", "margin": 5})
    assert w.margin == 5 and w.better == "lower"

    # Unknown field names the field
    with pytest.raises(ValueError, match="bogus_field"):
        parse_measure({"name": "x", "rule": "words", "bogus_field": 1})

    # Name length & line break checks
    for bad_name in ("", "   ", "a" * 61, "bad\nname", "bad\rname", "bad\u2028name"):
        with pytest.raises(ValueError, match="name"):
            parse_measure({"name": bad_name, "rule": "words"})
    assert parse_measure({"name": "a" * 60, "rule": "words"}).name == "a" * 60

    # Mutual exclusion of rule and ask
    with pytest.raises(ValueError, match="both 'rule' and 'ask'"):
        parse_measure({"name": "x", "rule": "words", "ask": "How many?"})

    # Unknown rule is an error (never a contains check) & invalid regex is an error
    with pytest.raises(ValueError, match="Unknown measure rule"):
        parse_measure({"name": "x", "rule": "magic_check"})
    with pytest.raises(ValueError, match="Invalid regex"):
        parse_measure({"name": "x", "rule": "regex:[unclosed"})
    with pytest.raises(ValueError, match="Invalid regex"):
        parse_measure({"name": "x", "rule": "count:(unclosed"})
    with pytest.raises(ValueError, match="Invalid regex"):
        parse_measure({"name": "x", "rule": "number:[unclosed"})
    with pytest.raises(ValueError, match="non-empty argument"):
        parse_measure({"name": "x", "rule": "contains:"})

    # Mismatched explicit kind with rule
    with pytest.raises(ValueError, match="does not match rule"):
        parse_measure({"name": "x", "rule": "words", "kind": "yes_no"})

    # Scale validation (bool, NaN, Inf, inverted, non-number)
    with pytest.raises(ValueError, match="number"):
        parse_measure({"name": "x", "ask": "Ok?", "kind": "yes_no", "scale": [0, 1]})
    with pytest.raises(ValueError, match="finite numbers"):
        parse_measure({"name": "x", "scale": [True, 5]})
    with pytest.raises(ValueError, match="finite"):
        parse_measure({"name": "x", "scale": [0, float("inf")]})
    with pytest.raises(ValueError, match="finite"):
        parse_measure({"name": "x", "scale": [float("nan"), 5]})
    with pytest.raises(ValueError, match="less than"):
        parse_measure({"name": "x", "scale": [5, 5]})

    # Choices validation (count 2..12, duplicates, non-choice)
    with pytest.raises(ValueError, match="2 and 12"):
        parse_measure({"name": "x", "choices": ["only_one"]})
    with pytest.raises(ValueError, match="2 and 12"):
        parse_measure({"name": "x", "choices": [f"c{i}" for i in range(13)]})
    with pytest.raises(ValueError, match="Duplicate choice"):
        parse_measure({"name": "x", "choices": ["a", "a"]})
    with pytest.raises(ValueError, match="requires 'choices'"):
        parse_measure({"name": "x", "kind": "choice"})

    # Better validation per kind
    with pytest.raises(ValueError, match="higher"):
        parse_measure({"name": "x", "kind": "number", "better": "yes"})
    with pytest.raises(ValueError, match="yes"):
        parse_measure({"name": "x", "kind": "yes_no", "better": "higher"})
    with pytest.raises(ValueError, match="must be one of"):
        parse_measure({"name": "x", "choices": ["a", "b"], "better": "c"})

    # Margin validation (bool, negative, NaN, Inf, non-number)
    with pytest.raises(ValueError, match="margin"):
        parse_measure({"name": "x", "kind": "number", "margin": True})
    with pytest.raises(ValueError, match="margin"):
        parse_measure({"name": "x", "kind": "number", "margin": -0.1})
    with pytest.raises(ValueError, match="margin"):
        parse_measure({"name": "x", "kind": "number", "margin": float("nan")})
    with pytest.raises(ValueError, match="number measures"):
        parse_measure({"name": "x", "kind": "yes_no", "margin": 0.5})


def test_every_rule_extracts_answer_without_think_and_ignores_case_and_errors() -> None:
    prompts = [
        PromptDiffResult(
            prompt_id="p1",
            prompt_text="Q1",
            text_a="<think>SECRET 999</think>Hello WORLD score: 4.5",
            text_b="hello world hello",
            stop_reason_a="eos",
            stop_reason_b="max_tokens",
        ),
        PromptDiffResult(
            prompt_id="p2",
            prompt_text="Q2",
            text_a='```json\n{"a": 1}\n```',
            text_b="plain text 77",
            stop_reason_a="eos",
            stop_reason_b="loop",
        ),
        PromptDiffResult(
            prompt_id="p_err",
            prompt_text="Q3",
            text_a="ignored",
            text_b="ignored",
            error="template failed",
        ),
    ]

    # words (strips <think>)
    m_words = score_rule_measure(parse_measure({"name": "words", "rule": "words", "better": "lower"}), prompts)
    assert "p_err" not in m_words.values
    assert m_words.values["p1"].a == 4 and m_words.values["p1"].b == 3
    assert m_words.values["p1"].change == "better"
    assert m_words.summary.missing == 0 and m_words.summary.compared == 2

    # characters (strips <think>)
    m_chars = score_rule_measure(parse_measure({"name": "chars", "rule": "characters"}), prompts)
    assert m_chars.values["p1"].a == len("Hello WORLD score: 4.5")
    assert m_chars.values["p1"].b == len("hello world hello")

    # count:<regex> (case-insensitive, ignores <think>)
    m_count = score_rule_measure(parse_measure({"name": "hellos", "rule": "count:hello"}), prompts)
    assert m_count.values["p1"].a == 1 and m_count.values["p1"].b == 2
    assert m_count.values["p1"].change == "changed"

    # number:<regex> (capture group vs full match; no match -> None; out-of-scale -> None)
    m_num = score_rule_measure(
        parse_measure({"name": "score", "rule": r"number:score:\s*([0-9.]+)", "better": "higher"}), prompts
    )
    assert m_num.values["p1"].a == 4.5 and m_num.values["p1"].b is None and m_num.values["p1"].change is None
    assert "p2" not in m_num.values
    assert m_num.summary.compared == 0 and m_num.summary.a is None and m_num.summary.b is None
    assert m_num.summary.missing == 3  # p1.b, p2.a, p2.b (p_err excluded)

    m_num_full = score_rule_measure(parse_measure({"name": "anynum", "rule": r"number:\d+", "scale": [0, 50]}), prompts)
    # p2.b has 77 which is outside [0, 50] -> None; p2.a has 1 -> 1
    assert m_num_full.values["p2"].a == 1 and m_num_full.values["p2"].b is None

    # json
    m_json = score_rule_measure(parse_measure({"name": "json_ok", "rule": "json", "better": "yes"}), prompts)
    assert m_json.values["p2"].a is True and m_json.values["p2"].b is False and m_json.values["p2"].change == "worse"
    assert m_json.summary.a == 0.5 and m_json.summary.b == 0.0

    # no_loop (disallows max_tokens and loop)
    m_loop = score_rule_measure(parse_measure({"name": "no_loop", "rule": "no_loop", "better": "yes"}), prompts)
    assert m_loop.values["p1"].a is True and m_loop.values["p1"].b is False
    assert m_loop.values["p2"].a is True and m_loop.values["p2"].b is False
    assert m_loop.summary.worse == 2 and m_loop.summary.a == 1.0 and m_loop.summary.b == 0.0

    # contains / not_contains / regex (case-insensitive, excludes <think>)
    m_c = score_rule_measure(parse_measure({"name": "has_secret", "rule": "contains:secret"}), prompts)
    assert m_c.values["p1"].a is False  # SECRET was inside <think>
    m_nc = score_rule_measure(parse_measure({"name": "no_world", "rule": "not_contains:WORLD", "better": "no"}), prompts)
    assert m_nc.values["p1"].a is False and m_nc.values["p1"].b is False and m_nc.values["p1"].change == "same"
    m_re = score_rule_measure(parse_measure({"name": "has_word", "rule": "regex:HELLO\\s+world"}), prompts)
    assert m_re.values["p1"].a is True and m_re.values["p1"].b is True


def test_comparisons_margins_float_noise_and_summaries() -> None:
    # Margins with 0.1-step IEEE 754 float noise (0.2 - 0.1 = 0.10000000000000000555...)
    m_hi = parse_measure({"name": "s", "kind": "number", "better": "higher", "margin": 0.1})
    assert compare_measure_values(m_hi, 0.1, 0.2) == "same"
    assert compare_measure_values(m_hi, 1.1, 1.2) == "same"
    assert compare_measure_values(m_hi, 0.3, 0.2) == "same"
    assert compare_measure_values(m_hi, 1.0, 1.15) == "better"
    assert compare_measure_values(m_hi, 1.15, 1.0) == "worse"

    m_zero = parse_measure({"name": "z", "kind": "number", "better": "higher", "margin": 0})
    assert compare_measure_values(m_zero, 0.1 + 0.2, 0.3) == "same"

    m_lo = parse_measure({"name": "l", "kind": "number", "better": "lower", "margin": 0.1})
    assert compare_measure_values(m_lo, 1.2, 1.1) == "same"
    assert compare_measure_values(m_lo, 1.2, 1.0) == "better"
    assert compare_measure_values(m_lo, 1.0, 1.2) == "worse"

    m_neutral = parse_measure({"name": "n", "kind": "number", "better": None, "margin": 0.1})
    assert compare_measure_values(m_neutral, 0.1, 0.2) == "same"
    assert compare_measure_values(m_neutral, 0.1, 0.5) == "changed"

    # yes_no with yes / no / None
    for better, a, b, want in (
        ("yes", False, True, "better"),
        ("yes", True, False, "worse"),
        ("yes", True, True, "same"),
        ("no", True, False, "better"),
        ("no", False, True, "worse"),
        (None, True, False, "changed"),
        ("yes", True, None, None),
    ):
        m = parse_measure({"name": "yn", "kind": "yes_no", "better": better})
        assert compare_measure_values(m, a, b) == want

    # choice with better=label vs neither better -> changed
    m_ch = parse_measure({"name": "tone", "choices": ["formal", "casual", "rude"], "better": "formal"})
    assert compare_measure_values(m_ch, "casual", "formal") == "better"
    assert compare_measure_values(m_ch, "formal", "casual") == "worse"
    assert compare_measure_values(m_ch, "casual", "casual") == "same"
    assert compare_measure_values(m_ch, "casual", "rude") == "changed"

    m_ch_none = parse_measure({"name": "tone2", "choices": ["formal", "casual"], "better": None})
    assert compare_measure_values(m_ch_none, "formal", "casual") == "changed"


def test_blind_answers_to_score_deduplicates_equal_answers_and_scores_atomically(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")
    bundle = _make_bundle(
        run_id="run_blind",
        prompts=[
            PromptDiffResult(
                prompt_id="p_same",
                prompt_text="What is 2+2?",
                text_a="<think>a thought</think>4",
                text_b="<think>different thought</think>4",
            ),
            PromptDiffResult(
                prompt_id="p_diff",
                prompt_text="Say hi.",
                text_a="Hello!",
                text_b="Yo.",
            ),
            PromptDiffResult(
                prompt_id="p_err",
                prompt_text="Broken",
                text_a="ignored",
                text_b="ignored",
                error="oom",
            ),
        ],
    )
    store.save_run(bundle)
    store.add_measures(
        "run_blind",
        [
            {"name": "words", "rule": "words"},
            {"name": "polite", "ask": "Polite 1-5?", "scale": [1, 5], "better": "higher"},
            {"name": "friendly", "ask": "Friendly?"},
            {"name": "tone", "ask": "Tone?", "choices": ["formal", "casual"], "better": "formal"},
        ],
    )

    loaded = store.load_run("run_blind")
    # 1 item for p_same (equal answers after stripping <think>) + 2 items for p_diff = 3 total items
    items, remaining = answers_to_score(loaded, limit=2)
    assert len(items) == 2 and remaining == 1

    all_items, rem0 = answers_to_score(loaded, limit=20)
    assert len(all_items) == 3 and rem0 == 0
    # Nothing in items leaks side, model name, or rule measures
    for it in all_items:
        assert set(it.keys()) == {"key", "prompt", "answer", "measures"}
        assert "words" not in it["measures"]
        assert it["measures"] == ["polite", "friendly", "tone"]
        assert "<think>" not in it["answer"]
        assert "side" not in json.dumps(it).lower()
    # Stable mixed order
    assert all_items == answers_to_score(loaded, limit=20)[0]

    # Equal-answer key matches both sides
    same_key = answer_key("run_blind", "p_same", "4")
    assert [it for it in all_items if it["key"] == same_key] == [
        {"key": same_key, "prompt": "What is 2+2?", "answer": "4", "measures": ["polite", "friendly", "tone"]}
    ]

    # If one of two equal answers is already scored by prompt_id+side, answers_to_score STILL returns the item!
    store.score_measures("run_blind", [{"measure": "polite", "prompt_id": "p_same", "side": "a", "value": 4, "why": "ok"}])
    mid = store.load_run("run_blind")
    polite_mid = next(m for m in mid.measures if m.name == "polite")
    assert polite_mid.values["p_same"].a == 4 and polite_mid.values["p_same"].b is None
    assert polite_mid.summary.compared == 0 and polite_mid.summary.missing == 3  # p_same.b, p_diff.a, p_diff.b
    items_after_one, _ = answers_to_score(mid, names=["polite"], limit=20)
    assert any(it["key"] == same_key for it in items_after_one)

    # Scoring with that blind key populates BOTH sides of p_same
    store.score_measures("run_blind", [{"measure": "polite", "key": same_key, "value": 5, "why": "concise"}])
    after_key = store.load_run("run_blind")
    polite = next(m for m in after_key.measures if m.name == "polite")
    assert polite.values["p_same"].a == 5 and polite.values["p_same"].b == 5
    assert polite.values["p_same"].why_a == "concise" and polite.values["p_same"].why_b == "concise"
    assert polite.values["p_same"].change == "same"
    assert polite.summary.compared == 1 and polite.summary.same == 1 and polite.summary.missing == 2

    # Score p_diff via prompt_id + side (only sets that side), verify JSON shape & choice counts
    store.score_measures(
        "run_blind",
        [
            {"measure": "polite", "prompt_id": "p_diff", "side": "a", "value": 4},
            {"measure": "polite", "prompt_id": "p_diff", "side": "b", "value": 2, "why": "terse"},
            {"measure": "friendly", "prompt_id": "p_diff", "side": "a", "value": True},
            {"measure": "friendly", "prompt_id": "p_diff", "side": "b", "value": False},
            {"measure": "tone", "prompt_id": "p_diff", "side": "a", "value": "formal"},
            {"measure": "tone", "prompt_id": "p_diff", "side": "b", "value": "casual"},
        ],
    )
    scored = store.load_run("run_blind")
    p_dump = next(m for m in scored.measures if m.name == "polite").model_dump(mode="json")
    assert p_dump["values"]["p_diff"] == {"a": 4, "b": 2, "why_a": "", "why_b": "terse", "change": "worse"}
    for key, val in {
        "a": 4.5,
        "b": 3.5,
        "compared": 2,
        "worse": 1,
        "improved": 0,
        "same": 1,
        "changed": 0,
        "missing": 0,
        "delta_mean": -1.0,
        "verdict": "leaning_worse",
    }.items():
        assert p_dump["summary"][key] == val
    t_dump = next(m for m in scored.measures if m.name == "tone").model_dump(mode="json")
    assert t_dump["summary"]["a"] == {"formal": 1, "casual": 0}
    assert t_dump["summary"]["b"] == {"formal": 0, "casual": 1}

    # value: null clears score and later score replaces earlier
    store.score_measures("run_blind", [{"measure": "polite", "prompt_id": "p_diff", "side": "b", "value": None}])
    cleared = next(m for m in store.load_run("run_blind").measures if m.name == "polite")
    assert cleared.values["p_diff"].b is None and cleared.values["p_diff"].why_b == "" and cleared.values["p_diff"].change is None
    assert cleared.summary.compared == 1 and cleared.summary.missing == 1

    # Strict bool vs number confusion, NaN/Inf, scale, rule measure, error prompt, AND atomic batch refusal
    before_bytes = store.measures_file("run_blind").read_bytes()
    bad_batches: list[tuple[list[dict[str, Any]], str]] = [
        (
            [
                {"measure": "polite", "prompt_id": "p_diff", "side": "b", "value": 3},
                {"measure": "polite", "prompt_id": "p_diff", "side": "a", "value": True},
            ],
            "Row 2",
        ),
        ([{"measure": "friendly", "prompt_id": "p_diff", "side": "a", "value": 1}], "Row 1"),
        ([{"measure": "polite", "prompt_id": "p_diff", "side": "a", "value": math.nan}], "Row 1"),
        ([{"measure": "polite", "prompt_id": "p_diff", "side": "a", "value": math.inf}], "Row 1"),
        ([{"measure": "polite", "prompt_id": "p_diff", "side": "a", "value": 6}], "Row 1"),
        ([{"measure": "words", "prompt_id": "p_diff", "side": "a", "value": 3}], "cannot be scored by hand"),
        ([{"measure": "polite", "prompt_id": "p_err", "side": "a", "value": 3}], "failed with an error"),
        ([{"measure": "tone", "prompt_id": "p_diff", "side": "a", "value": "slang"}], "choices"),
    ]
    for rows, match_text in bad_batches:
        with pytest.raises(ValueError, match=match_text):
            store.score_measures("run_blind", rows)
    # Atomic refusal: measures.json must be byte-for-byte untouched!
    assert store.measures_file("run_blind").read_bytes() == before_bytes


def test_yaml_measures_survive_pin_prompt_to_suite_in_short_form(tmp_path: Path) -> None:
    cfg_path = tmp_path / "difflens.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "measures": {
                    "words": "words",
                    "polite": {"ask": "How polite?", "scale": [1, 5], "better": "higher"},
                    "tone": {"ask": "Tone?", "choices": ["formal", "casual"]},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert cfg.measures["words"] == "words"

    pin_prompt_to_suite(cfg_path, PromptItem(id="pin1", prompt="Hello?"))

    rewritten = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert rewritten["suite"] == "difflens_suite.jsonl"
    assert rewritten["measures"] == {
        "words": "words",
        "polite": {"ask": "How polite?", "scale": [1, 5], "better": "higher"},
        "tone": {"ask": "Tone?", "choices": ["formal", "casual"]},
    }
    # No filled-in noise
    for key in ("values", "summary", "margin", "rule", "kind"):
        assert key not in rewritten["measures"]["polite"]

    # Duplicate case-insensitive measure name in YAML fails validation
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("measures:\n  Words: words\n  words: characters\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate measure name"):
        load_config(bad_cfg)


def test_storage_measures_lifecycle_old_run_stale_save_prefs_and_concurrency(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "store")

    # 1. Old run.json without measures field or measures.json loads cleanly
    old_bundle = _make_bundle(run_id="run_legacy")
    rdir = store.run_dir("run_legacy")
    rdir.mkdir(parents=True, exist_ok=True)
    raw = old_bundle.model_dump(mode="json")
    raw.pop("measures", None)
    (rdir / "run.json").write_text(json.dumps(raw), encoding="utf-8")
    loaded_old = store.load_run("run_legacy")
    assert loaded_old.measures == []

    # 2. add_measures (idempotent equal spec, rejects conflicting spec unless replace=True) + remove_measure
    store.add_measures("run_legacy", [{"name": "polite", "ask": "Polite?", "scale": [1, 5], "better": "higher"}])
    store.score_measures("run_legacy", [{"measure": "polite", "prompt_id": "g1", "side": "a", "value": 4}])
    # Same spec again -> no-op, keeps existing score
    store.add_measures("run_legacy", [{"name": "POLITE", "ask": "Polite?", "scale": [1, 5], "better": "higher"}])
    assert store.load_run("run_legacy").measures[0].values["g1"].a == 4
    # Different spec -> raises without replace=True
    with pytest.raises(ValueError, match="already exists"):
        store.add_measures("run_legacy", [{"name": "polite", "ask": "Polite?", "scale": [1, 10], "better": "higher"}])
    assert store.load_run("run_legacy").measures[0].values["g1"].a == 4
    # replace=True replaces spec
    store.add_measures("run_legacy", [{"name": "polite", "ask": "Polite?", "scale": [1, 10], "better": "higher"}], replace=True)
    assert store.load_run("run_legacy").measures[0].scale == [1, 10]
    assert store.load_run("run_legacy").measures[0].values == {}

    # 3. Stale save_run never loses scores or resurrects deleted measures
    store.score_measures("run_legacy", [{"measure": "polite", "prompt_id": "g1", "side": "a", "value": 8}])
    stale = old_bundle.model_copy(deep=True)
    stale.measures = []
    store.save_run(stale)
    assert store.load_run("run_legacy").measures[0].values["g1"].a == 8

    # export_bundle & import_bundle preserve measures; delete_run removes measures.json
    exported = store.export_bundle("run_legacy", tmp_path / "exported.difflens")
    store2 = RunStore(home=tmp_path / "store2")
    imported = store2.import_bundle(exported)
    assert len(imported.measures) == 1 and imported.measures[0].values["g1"].a == 8
    assert store2.measures_file("run_legacy").is_file()
    assert store2.remove_measure("run_legacy", "POLITE") is True
    assert store2.remove_measure("run_legacy", "polite") is False
    assert store2.load_run("run_legacy").measures == []
    assert store2.delete_run("run_legacy") is True
    assert not store2.measures_file("run_legacy").exists()

    # 4. Concurrent scoring from two real subprocesses loses zero scores
    conc_bundle = _make_bundle(
        run_id="run_conc",
        prompts=[PromptDiffResult(prompt_id=f"p{i}", prompt_text=f"Q{i}", text_a=f"A{i}", text_b=f"B{i}") for i in range(10)],
    )
    store.save_run(conc_bundle)
    store.add_measures("run_conc", [{"name": "m1", "ask": "Score?", "scale": [1, 5]}])
    worker_code = (
        "import sys\n"
        "from difflens.storage import RunStore\n"
        "store = RunStore(home=sys.argv[1])\n"
        "side = sys.argv[2]\n"
        "val = int(sys.argv[3])\n"
        "for i in range(10):\n"
        "    store.score_measures('run_conc', [{'measure': 'm1', 'prompt_id': f'p{i}', 'side': side, 'value': val}])\n"
    )
    p_a = subprocess.Popen([sys.executable, "-c", worker_code, str(store.home), "a", "4"])
    p_b = subprocess.Popen([sys.executable, "-c", worker_code, str(store.home), "b", "2"])
    assert p_a.wait(timeout=30) == 0 and p_b.wait(timeout=30) == 0
    conc_m = store.load_run("run_conc").measures[0]
    assert conc_m.summary.compared == 10 and conc_m.summary.missing == 0
    assert all(conc_m.values[f"p{i}"].a == 4 and conc_m.values[f"p{i}"].b == 2 for i in range(10))

    # 5. Prefs measures: specs only, drops broken saved ones on load, raises ValueError on bad new ones
    saved = save_prefs(
        {"measures": [{"name": "words", "rule": "words"}, {"name": "polite", "ask": "Polite?", "scale": [1, 5]}]},
        home=store.home,
    )
    assert len(saved["measures"]) == 2
    assert all("values" not in m and "summary" not in m for m in saved["measures"])

    with pytest.raises(ValueError):
        save_prefs({"measures": [{"name": "bad", "rule": "not_a_rule"}]}, home=store.home)

    # Corrupt prefs.json on disk -> load_prefs drops broken entry, keeps valid one
    prefs_path = store.home / "prefs.json"
    prefs_path.write_text(
        json.dumps(
            {
                "theme": "dark",
                "sidebar": "full",
                "measures": [
                    {"name": "words", "rule": "words"},
                    {"name": "broken", "rule": "bogus"},
                    "not-a-dict",
                ],
            }
        ),
        encoding="utf-8",
    )
    reloaded = load_prefs(home=store.home)
    assert reloaded["theme"] == "dark"
    assert [m["name"] for m in reloaded["measures"]] == ["words"]


def test_jobs_precedence_fingerprint_reuse_from_run_ssh_and_results_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "store")

    # Suite with measures
    suite_jsonl = tmp_path / "suite.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "p1", "prompt": "Say hello."}) + "\n", encoding="utf-8")
    suite_yaml = tmp_path / "difflens.yaml"
    suite_yaml.write_text(
        yaml.safe_dump(
            {
                "suite": "suite.jsonl",
                "measures": {
                    "words": "words",
                    "polite": {"ask": "Suite polite?", "scale": [1, 5], "better": "higher"},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Earlier run with scored values (from_run must inherit specs ONLY, never values)
    prev = _make_bundle(run_id="run_prev", fingerprint="fp_prev")
    store.save_run(prev)
    store.add_measures(
        "run_prev",
        [
            {"name": "polite", "ask": "Old polite?", "scale": [1, 3]},
            {"name": "clarity", "ask": "Clear?"},
        ],
    )
    store.score_measures("run_prev", [{"measure": "clarity", "prompt_id": "g1", "side": "a", "value": True}])
    prev_loaded = store.load_run("run_prev")

    # Precedence: explicit > suite > prev_bundle (specs only)
    merged = resolve_run_measures(
        explicit=[{"name": "polite", "ask": "Explicit polite?", "scale": [1, 10]}],
        suite_cfg=load_config(suite_yaml),
        prev_bundle=prev_loaded,
    )
    by_name = {m.name: m for m in merged}
    assert set(by_name.keys()) == {"polite", "clarity", "words"}
    assert by_name["polite"].ask == "Explicit polite?" and by_name["polite"].scale == [1, 10]
    assert by_name["clarity"].values == {}  # specs only, never values!
    assert by_name["words"].rule == "words"

    # start_async_diff_job: measures do NOT change fingerprint; reuse adds missing & surfaces conflicts
    class _IdleProc:
        pid = os.getpid()

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
    monkeypatch.setattr(jobs_mod, "_pid_is_alive", lambda pid: True)
    base_params: dict[str, Any] = {
        "model_a": "/tmp/a",
        "model_b": "/tmp/b",
        "suite": str(suite_yaml),
        "skip_preflight": True,
    }
    first = start_async_diff_job(base_params, store=store)
    fp_first = first.fingerprint
    assert [m.name for m in first.measures] == ["words", "polite"]

    # Execute local job -> scores rule measure once on completion, keeps verdict clean of measures
    class _FakeEngine:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def run_diff(self, prompts: list[PromptItem], **kw: Any) -> RunBundle:
            return _make_bundle(
                run_id=first.run_id,
                prompts=[
                    PromptDiffResult(prompt_id="p1", prompt_text="Say hello.", text_a="Hello world", text_b="Hi there friend")
                ],
            )

        def unload(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=_FakeEngine))
    monkeypatch.setattr(jobs_mod, "acquire_lease", lambda **kw: None)
    monkeypatch.setattr(jobs_mod, "release_lease", lambda lease: None)
    done = execute_job(first.run_id, home=store.home)
    assert done.status == "completed"
    assert "words" not in done.verdict.lower()
    done_words = next(m for m in done.measures if m.name == "words")
    assert done_words.values["p1"].a == 2 and done_words.values["p1"].b == 3

    # Add a hand score to polite on the finished run, then reuse it with one new measure + one conflicting measure
    store.score_measures(first.run_id, [{"measure": "polite", "prompt_id": "p1", "side": "a", "value": 4}])
    reused = start_async_diff_job(
        {
            **base_params,
            "measures": [
                {"name": "polite", "ask": "Different ask?", "scale": [1, 10]},
                {"name": "chars", "rule": "characters"},
            ],
        },
        store=store,
    )
    assert reused.run_id == first.run_id
    assert reused.fingerprint == fp_first
    assert reused.metadata.get("measure_conflicts") == ["polite"]
    # Existing polite spec and score kept, new rule measure chars added and scored immediately!
    reused_by_name = {m.name: m for m in reused.measures}
    assert reused_by_name["polite"].scale == [1, 5] and reused_by_name["polite"].values["p1"].a == 4
    assert reused_by_name["chars"].values["p1"].a == len("Hello world")
    # measure_conflicts is transient (not written into run.json)
    assert "measure_conflicts" not in store.load_run(first.run_id).metadata

    # SSH remote job: worker_payload must NOT send 'measures', and local completion still scores rules
    captured_payload: dict[str, Any] = {}

    def _fake_remote(host: str, payload: dict[str, Any], **kw: Any) -> RunBundle:
        captured_payload.update(payload)
        return _make_bundle(
            run_id=payload["run_id"],
            prompts=[PromptDiffResult(prompt_id="p1", prompt_text="Q", text_a="one two", text_b="one")],
        )

    monkeypatch.setattr(jobs_mod, "run_remote_diff_job", _fake_remote)
    remote_job = start_async_diff_job(
        {
            "model_a": "gpu-box:/models/a",
            "model_b": "gpu-box:/models/b",
            "prompts": [{"id": "p1", "prompt": "Q"}],
            "measures": [{"name": "words", "rule": "words"}],
            "skip_preflight": True,
        },
        store=store,
    )
    remote_done = execute_job(remote_job.run_id, home=store.home)
    assert "measures" not in captured_payload
    assert remote_done.measures[0].values["p1"].a == 2 and remote_done.measures[0].values["p1"].b == 1

    # results_diff: suite + explicit measures, rules scored once, fingerprint & verdict unchanged
    res_a = tmp_path / "a.jsonl"
    res_b = tmp_path / "b.jsonl"
    res_a.write_text(json.dumps({"id": "p1", "prompt": "Say hello.", "output": "Hello world"}) + "\n", encoding="utf-8")
    res_b.write_text(json.dumps({"id": "p1", "prompt": "Say hello.", "output": "Hi"}) + "\n", encoding="utf-8")
    rd_plain = run_results_diff(res_a, res_b)
    rd_with_m = run_results_diff(res_a, res_b, measures=[{"name": "words", "rule": "words", "better": "higher"}])
    assert rd_with_m.fingerprint == rd_plain.fingerprint
    assert rd_with_m.verdict == rd_plain.verdict
    assert rd_with_m.measures[0].values["p1"].a == 2 and rd_with_m.measures[0].values["p1"].b == 1
    assert rd_with_m.measures[0].values["p1"].change == "worse"

    # apply_measures_to_bundle handles a corrupted rule safely without failing a finished run
    bad_m = parse_measure({"name": "ok", "rule": "words"})
    bad_m.rule = "regex:[broken"
    safe_bundle = apply_measures_to_bundle(rd_plain.model_copy(deep=True), None)
    safe_bundle.measures = [bad_m]
    apply_measures_to_bundle(safe_bundle)
    assert safe_bundle.measures[0].values == {}


def test_running_reuse_from_run_in_jobs_and_load_run_never_rescores_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(home=tmp_path / "store")

    class _IdleProc:
        pid = os.getpid()

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda *a, **kw: _IdleProc())
    monkeypatch.setattr(jobs_mod, "_pid_is_alive", lambda pid: True)

    # 1. Start a run (stays running), then reuse the STILL-RUNNING run with an extra rule measure.
    running_params: dict[str, Any] = {
        "model_a": "/tmp/a",
        "model_b": "/tmp/b",
        "prompts": [{"id": "p1", "prompt": "Say hi"}],
        "measures": [{"name": "polite", "ask": "Polite?", "scale": [1, 5]}],
        "skip_preflight": True,
    }
    first = start_async_diff_job(running_params, store=store)
    assert first.status == "running"
    assert [m.name for m in first.measures] == ["polite"]

    reused_running = start_async_diff_job(
        {
            **running_params,
            "measures": [
                {"name": "polite", "ask": "Different ask?", "scale": [1, 10]},
                {"name": "words", "rule": "words", "better": "lower"},
            ],
        },
        store=store,
    )
    assert reused_running.run_id == first.run_id
    assert reused_running.metadata.get("measure_conflicts") == ["polite"]
    assert [m.name for m in reused_running.measures] == ["polite", "words"]

    class _FakeEngine:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def run_diff(self, prompts: list[PromptItem], **kw: Any) -> RunBundle:
            return _make_bundle(
                run_id=first.run_id,
                prompts=[PromptDiffResult(prompt_id="p1", prompt_text="Say hi", text_a="Hello there", text_b="Hi")],
            )

        def unload(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "difflens.engine.diff_engine", MagicMock(DiffEngine=_FakeEngine))
    monkeypatch.setattr(jobs_mod, "acquire_lease", lambda **kw: None)
    monkeypatch.setattr(jobs_mod, "release_lease", lambda lease: None)

    done = execute_job(first.run_id, home=store.home)
    assert done.status == "completed"
    words_m = next(m for m in done.measures if m.name == "words")
    assert words_m.values["p1"].a == 2 and words_m.values["p1"].b == 1
    assert words_m.values["p1"].change == "better"

    # 2. load_run must NOT re-score rule measures on load
    import difflens.measures as measures_mod

    monkeypatch.setattr(
        measures_mod,
        "score_rule_value",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("load_run must not rescore rules")),
    )
    loaded = store.load_run(first.run_id)
    assert next(m for m in loaded.measures if m.name == "words").values["p1"].a == 2

    # 3. from_run in start_async_diff_job inherits measure specs ONLY (never values), overridden by suite > explicit
    store.score_measures(first.run_id, [{"measure": "polite", "prompt_id": "p1", "side": "a", "value": 5}])
    suite_jsonl = tmp_path / "s2.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "p1", "prompt": "Say hi"}) + "\n", encoding="utf-8")
    suite_yaml = tmp_path / "s2.yaml"
    suite_yaml.write_text(
        yaml.safe_dump(
            {"suite": "s2.jsonl", "measures": {"polite": {"ask": "From suite?", "scale": [1, 3]}}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    followup = start_async_diff_job(
        {
            "model_a": "/tmp/a",
            "model_b": "/tmp/b2",
            "from_run": first.run_id,
            "suite": str(suite_yaml),
            "measures": [{"name": "words", "rule": "words", "better": "higher"}],
            "skip_preflight": True,
        },
        store=store,
    )
    by_name = {m.name: m for m in followup.measures}
    # 'words' came from explicit (overrides prev better="lower")
    assert by_name["words"].better == "higher" and by_name["words"].values == {}
    # 'polite' came from suite (overrides prev scale=[1, 5], and carries no values from prev run)
    assert by_name["polite"].ask == "From suite?" and by_name["polite"].scale == [1, 3] and by_name["polite"].values == {}
