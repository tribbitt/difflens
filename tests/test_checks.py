"""Unit tests for checks, suites, loop detection, specs fingerprinting, and snippets."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from difflens.checks import (
    evaluate_check,
    evaluate_checks,
    load_suite,
    pin_prompt_to_suite,
    summarize_coverage_and_verdict,
)
from difflens.preflight import (
    _inspect_local_checkpoint_detailed,
)
from difflens.results_diff import load_results_jsonl, run_results_diff
from difflens.schemas import (
    CheckSpec,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RunBundle,
)
from difflens.specs import (
    check_checkpoints_unchanged,
    fingerprint_hub_model,
    fingerprint_model_ref,
    parse_model_ref,
)

# ---------------------------------------------------------------------------
# Helpers to build synthetic checkpoints on disk (zero VRAM, milliseconds)
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_hf_safetensors_ckpt(
    ckpt_dir: Path,
    *,
    num_layers: int = 32,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    vocab_size: int = 32000,
    bos_token_id: int = 1,
    eos_token_id: int | list[int] = 2,
    pad_token_id: int | None = 0,
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
    add_bos_token: bool = False,
    added_tokens: dict[str, int] | None = None,
    weight_seed: int = 0,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        ckpt_dir / "config.json",
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": vocab_size,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "tie_word_embeddings": False,
        },
    )
    tok_cfg: dict[str, Any] = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "add_bos_token": add_bos_token,
    }
    if chat_template is not None:
        tok_cfg["chat_template"] = chat_template
    _write_json(ckpt_dir / "tokenizer_config.json", tok_cfg)
    if added_tokens:
        _write_json(ckpt_dir / "added_tokens.json", added_tokens)

    rng = np.random.default_rng(weight_seed)
    tensors = {
        "model.embed_tokens.weight": rng.normal(size=(8, 8)).astype(np.float32),
        "lm_head.weight": rng.normal(size=(8, 8)).astype(np.float32),
    }
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return ckpt_dir


def test_pin_to_suite_without_trailing_newline_keeps_suite_readable(tmp_path: Path) -> None:
    """The new record must start on its own line."""
    suite = tmp_path / "suite.jsonl"
    suite.write_text('{"id":"a","prompt":"hi"}', encoding="utf-8")

    pin_prompt_to_suite(suite, PromptItem(id="b", prompt="yo"))
    items, _, _ = load_suite(suite)
    assert [(i.id, i.prompt) for i in items] == [("a", "hi"), ("b", "yo")]
    assert suite.read_text(encoding="utf-8").endswith("\n")

    # A second pin of the same ID replaces the entry in place
    pin_prompt_to_suite(suite, PromptItem(id="a", prompt="changed"))
    items, _, _ = load_suite(suite)
    assert [(i.id, i.prompt) for i in items] == [("a", "changed"), ("b", "yo")]


def test_pin_keeps_blank_lines_and_permissions_and_creates_folders(tmp_path: Path) -> None:
    # A row without an ID gets its ID from its line number, so blank lines must stay
    suite = tmp_path / "suite.jsonl"
    suite.write_text('\n{"prompt":"no id"}\n', encoding="utf-8")
    suite.chmod(0o640)
    pin_prompt_to_suite(suite, PromptItem(id="new", prompt="x"))
    assert [i.id for i in load_suite(suite)[0]] == ["p2", "new"]
    assert suite.stat().st_mode & 0o777 == 0o640

    nested_yaml = tmp_path / "missing" / "folder" / "difflens.yaml"
    dest = pin_prompt_to_suite(nested_yaml, PromptItem(id="n", prompt="x"))
    assert dest.parent == nested_yaml.parent
    assert [i.id for i in load_suite(nested_yaml)[0]] == ["n"]


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
def test_unicode_line_separators_do_not_split_jsonl_records(tmp_path: Path, sep: str) -> None:
    """Only a newline ends a JSONL record."""
    text = f"first{sep}second"
    suite = tmp_path / "suite.jsonl"
    pin_prompt_to_suite(suite, PromptItem(id="u", prompt=text))
    pin_prompt_to_suite(suite, PromptItem(id="v", prompt="plain"))
    assert [i.prompt for i in load_suite(suite)[0]] == [text, "plain"]

    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"id": "u", "output": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = load_results_jsonl(results)
    assert [r["output"] for r in rows] == [text]


def test_suite_row_that_is_not_an_object_names_the_line(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text('{"id":"a","prompt":"hi"}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Line 2"):
        load_suite(suite)


@pytest.mark.parametrize(
    ("spec", "text", "passed"),
    [
        (CheckSpec(type="contains", value=0), "the answer is seven", False),
        (CheckSpec(type="contains", value=0), "the answer is 0", True),
        (CheckSpec(type="not_contains", value=0), "seven", True),
        (CheckSpec(type="not_contains", value=0), "0", False),
        (CheckSpec(type="exact_match", value=0), "0", True),
        (CheckSpec(type="regex", value=0), "a 0", True),
        (CheckSpec(type="regex", value=0), "a", False),
        (CheckSpec(type="max_length", value=0), "x" * 400, False),
        (CheckSpec(type="min_length", value=0), "", True),
        # Unset values keep their defaults
        (CheckSpec(type="max_length"), "x" * 400, True),
        (CheckSpec(type="min_length"), "", False),
        (CheckSpec(type="contains", pattern="abc"), "xabcx", True),
    ],
)
def test_check_value_zero_is_a_real_value(spec: CheckSpec, text: str, passed: bool) -> None:
    """`value: 0` is not the same as no value."""
    assert evaluate_check(spec, text).passed is passed


def test_invalid_check_does_not_stop_the_other_checks() -> None:
    """A bad regex gives a failed outcome that is marked as an error, and the verdict says so."""
    outcomes, passed = evaluate_checks(
        [
            CheckSpec(type="regex", pattern="[unclosed", name="bad_regex"),
            CheckSpec(type="max_length", value="many", name="bad_limit"),
            CheckSpec(type="contains", value="ok", name="good"),
        ],
        "ok",
    )
    assert passed is False
    assert [(o.name, o.passed, o.error) for o in outcomes] == [
        ("bad_regex", False, True),
        ("bad_limit", False, True),
        ("good", True, False),
    ]
    assert "invalid regex check" in outcomes[0].detail

    prompts = [
        PromptDiffResult(prompt_id="p1", prompt_text="x", checks_a=outcomes, checks_b=outcomes),
        PromptDiffResult(prompt_id="p2", prompt_text="y", error="ValueError: System role not supported"),
    ]
    coverage, verdict = summarize_coverage_and_verdict(prompts)
    assert coverage.total_prompts == 2
    assert coverage.failed_prompts == 1
    assert "1 of 2 prompt(s) could not run (p2)" in verdict
    assert "2 check(s) are invalid (bad_limit, bad_regex)" in verdict
    assert "0 check regressions across 1 evaluated prompts" in verdict


def test_changed_local_checkpoint_is_detected_for_an_old_run(tmp_path: Path) -> None:
    """Layers for an old run must never come from weights that a later training run wrote."""
    ckpt_a = _make_hf_safetensors_ckpt(tmp_path / "a", weight_seed=1)
    ckpt_b = _make_hf_safetensors_ckpt(tmp_path / "b", weight_seed=2)
    ref_a, ref_b = parse_model_ref(str(ckpt_a)), parse_model_ref(str(ckpt_b))
    report = PreflightReport(
        ok=True,
        model_a=_inspect_local_checkpoint_detailed(ref_a)[0],
        model_b=_inspect_local_checkpoint_detailed(ref_b)[0],
    )
    # Preflight, job submission, and the engine must agree on the fingerprint
    assert report.model_a.fingerprint == fingerprint_model_ref(ref_a)
    bundle = RunBundle(run_id="run_old", fingerprint="fp", model_a=ref_a, model_b=ref_b, preflight=report)
    from_prompt = bundle.model_copy(
        update={
            "preflight": None,
            "prompts": [PromptDiffResult(prompt_id="p1", prompt_text="x", checkpoint_fingerprint_b=fingerprint_model_ref(ref_b))],
        }
    )
    check_checkpoints_unchanged(bundle)
    check_checkpoints_unchanged(from_prompt)

    _make_hf_safetensors_ckpt(tmp_path / "b", weight_seed=3)
    for changed in (bundle, from_prompt):
        with pytest.raises(ValueError, match="^CHECKPOINT_CHANGED: Model B"):
            check_checkpoints_unchanged(changed)
    # A run without any fingerprint cannot be checked
    check_checkpoints_unchanged(bundle.model_copy(update={"preflight": None}))


def _write_hf_cache_ref(cache: Path, repo_id: str, sha: str) -> Path:
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text(sha, encoding="utf-8")
    snapshot = repo_dir / "snapshots" / sha
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot


def test_hub_fingerprint_is_the_same_everywhere_and_follows_the_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preflight and job submission must give one Hub model one fingerprint."""
    from huggingface_hub import constants

    from difflens.jobs import _quick_ref_fingerprint

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    ref = parse_model_ref("org/tiny")
    before = fingerprint_hub_model("org/tiny")
    assert _quick_ref_fingerprint(ref) == (before, True)
    assert _inspect_local_checkpoint_detailed(ref)[0].fingerprint == before

    _write_hf_cache_ref(tmp_path / "hub", "org/tiny", "a" * 40)
    at_commit_a = fingerprint_hub_model("org/tiny")
    assert at_commit_a == fingerprint_hub_model("org/tiny", "a" * 40)
    _write_hf_cache_ref(tmp_path / "hub", "org/tiny", "b" * 40)
    assert fingerprint_hub_model("org/tiny") not in {before, at_commit_a}


def test_snippets_import_does_not_load_torch() -> None:
    """The snippet generator must work where torch is missing or aborts on import (for example a sandbox)."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from difflens.engine.snippets import generate_repro_snippet\n"
        "import difflens.engine\n"
        "assert difflens.engine.generate_repro_snippet is generate_repro_snippet\n"
        "assert 'difflens.engine.diff_engine' not in sys.modules\n"
        "try:\n"
        "    difflens.engine.no_such_name\n"
        "except AttributeError:\n"
        "    print('ok')\n"
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": src_dir},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_detect_loop_catches_short_phrase_loops_without_false_positives(tmp_path: Path) -> None:
    """Short word-level and spaceless CJK/emoji loops fire only on max_tokens; EOS repetitions never regress."""
    from difflens.checks import detect_loop

    # True short/mid-phrase/spaceless loops when the answer hit max_tokens
    for loop_txt in (
        " to the right of the right to the right of the right to the right of the right to the",
        "The answer is to go back to the house to go back to the house to go back to the house to go",
        "Paris Paris Paris Paris Paris Paris Paris Paris Paris Paris",
        "I think I think I think I think I think I think",
        "in the box in the box in the box in the box",
        "Here is a normal introduction explaining the problem clearly. " + "then we do this step " * 4,
        "- Do the same thing\n" * 5,
        "\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:\n\nYes, it is.\n\nA:",
        "答案是" + "我不知道。" * 15,
        "はい、" + "そうですね。" * 20,
        "Great! " + "🎉" * 40,
    ):
        assert detect_loop(loop_txt, hit_token_limit=True) is True, loop_txt

    # Intentional repetition ending with EOS (hit_token_limit=False) MUST NOT be flagged as a loop
    eos_repetitions = [
        "Do not go gentle into that good night.\nRage, rage against the dying of the light.\n" * 3,
        "a,b,c\n" + "yes,no,yes\n" * 8,
        "Q: Is it open?\nA: Yes, it is open daily.\n" * 3,
    ]
    for txt in eos_repetitions:
        assert detect_loop(txt, hit_token_limit=False) is False

    # And in results_diff with a `no_loop` check, EOS or omitted stop_reason gives 0 regressions
    suite_file = _write_jsonl(
        tmp_path / "loop_suite.jsonl",
        [{"id": f"p{i}", "tag": "guard", "prompt": "Repeat as requested.", "checks": ["no_loop"]} for i in range(3)],
    )
    a_file = _write_jsonl(
        tmp_path / "loop_a.jsonl",
        [{"id": f"p{i}", "output": "Done.", "stop_reason": "eos"} for i in range(3)],
    )
    b_eos = _write_jsonl(
        tmp_path / "loop_b_eos.jsonl",
        [{"id": f"p{i}", "output": txt, "stop_reason": "eos"} for i, txt in enumerate(eos_repetitions)],
    )
    b_unknown = _write_jsonl(
        tmp_path / "loop_b_unknown.jsonl",
        [{"id": f"p{i}", "output": txt} for i, txt in enumerate(eos_repetitions)],
    )
    assert run_results_diff(a_file, b_eos, suite_path=suite_file).coverage.regressions_total == 0
    assert run_results_diff(a_file, b_unknown, suite_path=suite_file).coverage.regressions_total == 0

    # False-positive guards even under hit_token_limit=True: emphasis, lists, tables, code, poems, CJK prose
    for safe_txt in (
        "no no no",
        "No, no, no, no!",
        "ha ha ha ha ha",
        "Wait wait wait, let me check that again.",
        "Shopping list:\n- Apples\n- Bananas\n- Oranges\n- Grapes\n- Pears",
        "Steps:\n1. Open the file\n2. Edit the config\n3. Save\n4. Run tests",
        "- Step 1: pass\n- Step 2: pass\n- Step 3: pass\n- Step 4: pass\n- Step 5: pass",
        "| A | B | C |\n| --- | --- | --- |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |\n| 0 | 0 | 0 |",
        "| Test | Result |\n| --- | --- |\n| a | yes |\n| b | yes |\n| c | yes |\n| d | yes |",
        "| A | B |\n| --- | --- |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |\n| yes | yes |",
        "matrix = [\n  [0, 0, 0, 0, 0, 0],\n  [0, 0, 0, 0, 0, 0],\n  [0, 0, 0, 0, 0, 0],\n]",
        "function f() {\n  if (a) {\n    if (b) {\n      if (c) {\n        return 1;\n      }\n    }\n  }\n}",
        "def f\n  if a\n    if b\n      if c\n        x\n      end\n    end\n  end\nend",
        "self.a = a\nself.b = b\nself.c = c\nself.d = d\nself.e = e\nself.f = f",
        "The woods are lovely, dark and deep,\nBut I have promises to keep,\nAnd miles to go before I sleep,\nAnd miles to go before I sleep.",
        "Under the autumn sky we walked along the quiet river bank until dusk fell over the hills.\nStill the river flows on,\nStill the river flows on,\nStill the river flows on,",
        "Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily, life is but a dream.",
        "Let it snow, let it snow, let it snow!",
        "これはテストです。" + "東京は日本の首都です。" * 2 + "ありがとうございました。",
        "我们今天学习了很多知识，明天继续学习新的内容。" * 2 + "谢谢大家。",
    ):
        assert detect_loop(safe_txt, hit_token_limit=True) is False, safe_txt


def test_skill_md_error_codes_exist_in_source() -> None:
    """Every ALL_CAPS error/finding code mentioned in SKILL.md must exist in the Python source."""
    import re

    src_root = Path(__file__).resolve().parents[1] / "src" / "difflens"
    skill_text = (src_root / "skill" / "SKILL.md").read_text(encoding="utf-8")
    documented_codes = sorted(set(re.findall(r"`([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+)`", skill_text)))
    assert documented_codes, "Expected error codes in SKILL.md"

    all_py_source = "\n".join(p.read_text(encoding="utf-8") for p in src_root.rglob("*.py"))
    missing = [code for code in documented_codes if f'"{code}"' not in all_py_source and f"'{code}'" not in all_py_source]
    assert not missing, f"SKILL.md names error codes not found in src/difflens: {missing}"


def test_uncached_hub_main_does_not_match_arbitrary_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare Hub ID whose `main` ref is not cached must not match an arbitrary snapshot SHA."""
    from difflens.specs import compare_model_identities

    hub_cache = tmp_path / "hf_cache"
    sha = "a" * 40
    snap = hub_cache / "models--org--demo" / "snapshots" / sha
    snap.mkdir(parents=True)
    # Intentionally do NOT write refs/main
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(hub_cache))

    assert compare_model_identities("org/demo", str(snap)) == "different_revision"
    assert compare_model_identities("org/demo@main", str(snap)) == "different_revision"
    assert compare_model_identities("org/demo", "org/demo") == "same"
    assert compare_model_identities("org/demo", "org/demo@v2") == "different_revision"
