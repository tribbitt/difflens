"""Tests for DiffLens CLI, FastAPI REST/SSE API, offline HTML export, and bundled SKILL.md."""

from __future__ import annotations

import json
import os
import random
import re
import shlex
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_OK,
    EXIT_REGRESSION_BREACH,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    __version__,
)
from difflens.api import create_app
from difflens.api.live_engine import engine_cache_key
from difflens.cli import app as cli_app
from difflens.export_html import export_run_html
from difflens.schemas import (
    Annotation,
    CheckOutcome,
    CheckpointInspectInfo,
    CheckSpec,
    CoverageSummary,
    ExecutionPlan,
    GpuInfo,
    LayerDLAPoint,
    LayerLensPoint,
    LayerResidualPoint,
    ModelRef,
    PreflightReport,
    PromptDiffResult,
    PromptItem,
    RebranchResult,
    RemedyOption,
    RunBundle,
    RunProgress,
    SegmentSpan,
    StructuredError,
    ThresholdConfig,
    TokenCandidate,
    TokenDiff,
    TokenInternals,
    TopKDeltaItem,
)
from difflens.specs import parse_model_ref
from difflens.storage import RunStore

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fixtures & synthetic helpers
# ---------------------------------------------------------------------------


def _make_rich_bundle(run_id: str = "run_test01", *, include_xss_payload: bool = False) -> RunBundle:
    evil = "<!-- comment --></script><script>alert(1)</script>&\u2028\u2029" if include_xss_payload else ""
    tok_ref = "g1.b.t1"
    internals = TokenInternals(
        token_ref=tok_ref,
        prompt_id="g1",
        side="b",
        token_pos=1,
        evidence_type="observational",
        token_a_id=101,
        token_a_text='{"city":',
        token_b_id=202,
        token_b_text="Sure!",
        top_k_delta=[
            TopKDeltaItem(
                token_id=202,
                token_text="Sure!",
                prob_a=0.02,
                prob_b=0.81,
                rank_a=12,
                rank_b=1,
                logit_a=1.2,
                logit_b=6.4,
                delta_logit=5.2,
            ),
            TopKDeltaItem(
                token_id=101,
                token_text='{"city":',
                prob_a=0.88,
                prob_b=0.05,
                rank_a=1,
                rank_b=5,
                logit_a=7.0,
                logit_b=2.1,
                delta_logit=-4.9,
            ),
        ],
        delta_logit_lens=[
            LayerLensPoint(
                layer=0,
                logit_a_token_a=1.0,
                logit_a_token_b=0.9,
                logit_b_token_a=1.0,
                logit_b_token_b=1.1,
                delta_logit_diff=0.2,
            ),
            LayerLensPoint(
                layer=1,
                logit_a_token_a=4.0,
                logit_a_token_b=0.5,
                logit_b_token_a=1.5,
                logit_b_token_b=5.5,
                delta_logit_diff=7.5,
                top_promoted_token="Sure!",
                top_promoted_delta=5.0,
                top_demoted_token='{"city":',
                top_demoted_delta=-2.5,
            ),
        ],
        inflection_layer=1,
        inflection_summary="Divergence spikes at layer 1 (+7.3 delta logit).",
        residual_shift=[
            LayerResidualPoint(layer=0, norm_a=10.0, norm_b=10.2, l2_delta=0.4, cosine_sim=0.999),
            LayerResidualPoint(layer=1, norm_a=14.1, norm_b=15.3, l2_delta=3.2, cosine_sim=0.945),
        ],
        block_dla=[
            LayerDLAPoint(layer=0, attn_delta_logit=0.1, mlp_delta_logit=0.1, total_delta_logit=0.2),
            LayerDLAPoint(layer=1, attn_delta_logit=1.8, mlp_delta_logit=5.5, total_delta_logit=7.3),
        ],
        dla_summary="Layer 1 MLP dominates observational logit shift (+5.5).",
        peak_layer_band=[1],
    )

    p1 = PromptDiffResult(
        prompt_id="g1",
        tag="guard",
        category="json",
        prompt_text='Return ONLY valid JSON with key "city" for Tokyo.',
        text_a='{"city": "Tokyo"}',
        text_b=f"<think>Let me format this carefully.{evil}</think>Sure! Here is JSON: not valid",
        stop_reason_a="eos",
        stop_reason_b="eos",
        token_count_a=5,
        token_count_b=12,
        segments_a=[SegmentSpan(kind="answer", text='{"city": "Tokyo"}', start_char=0, end_char=17)],
        segments_b=[
            SegmentSpan(
                kind="think",
                text=f"<think>Let me format this carefully.{evil}</think>",
                start_char=0,
                end_char=45 + len(evil),
                mean_kl=0.35,
                max_kl=0.8,
                kl_sparkline=[0.1, 0.3, 0.8, 0.2],
            ),
            SegmentSpan(
                kind="answer",
                text="Sure! Here is JSON: not valid",
                start_char=45 + len(evil),
                end_char=74 + len(evil),
            ),
        ],
        checks_a=[CheckOutcome(name="json_valid", passed=True, detail="valid JSON")],
        checks_b=[CheckOutcome(name="json_valid", passed=False, detail="invalid JSON")],
        passed_a=True,
        passed_b=False,
        check_delta="pass->fail",
        lockstep_source="b",
        lockstep_tokens=[
            TokenDiff(
                pos=0,
                token_id=10,
                token_text=" ",
                kl=0.05,
                js=0.01,
                prob_a=0.9,
                prob_b=0.88,
                top1_id_a=10,
                top1_text_a=" ",
                top1_prob_a=0.9,
                top1_id_b=10,
                top1_text_b=" ",
                top1_prob_b=0.88,
            ),
            TokenDiff(
                pos=1,
                token_id=202,
                token_text="Sure!",
                kl=2.45,
                js=0.61,
                prob_a=0.02,
                prob_b=0.81,
                top1_id_a=101,
                top1_text_a='{"city":',
                top1_prob_a=0.88,
                top1_id_b=202,
                top1_text_b="Sure!",
                top1_prob_b=0.81,
                is_rank1_flip=True,
                is_confident_flip=True,
                top_k_a=[TokenCandidate(token_id=101, token_text='{"city":', prob=0.88, rank=1)],
                top_k_b=[TokenCandidate(token_id=202, token_text="Sure!", prob=0.81, rank=1)],
            ),
        ],
        confident_flips=1,
        rank1_flips=1,
        mean_kl=1.25,
        max_kl=2.45,
        prompt_token_ids=[1, 2, 3],
        completion_token_ids_a=[10, 101],
        completion_token_ids_b=[10, 202],
        internals={tok_ref: internals},
        triage_score=1098.0,
    )

    p2 = PromptDiffResult(
        prompt_id="t1",
        tag="target",
        category="reasoning",
        prompt_text="Is 2 + 2 equal to 4?",
        text_a="Maybe 4",
        text_b="Yes, 4.",
        stop_reason_a="eos",
        stop_reason_b="eos",
        checks_a=[CheckOutcome(name="contains_yes", passed=False, detail="missing yes")],
        checks_b=[CheckOutcome(name="contains_yes", passed=True, detail="found yes")],
        passed_a=False,
        passed_b=True,
        check_delta="fail->pass",
        triage_score=170.0,
    )

    return RunBundle(
        run_id=run_id,
        mode="gpu_diff",
        fingerprint="fp_test_0001",
        status="completed",
        progress=RunProgress(stage="completed", completed_prompts=2, total_prompts=2),
        model_a=ModelRef(raw="/tmp/model_a", kind="local", path="/tmp/model_a"),
        model_b=ModelRef(raw="/tmp/model_b", kind="local", path="/tmp/model_b"),
        verdict="1 of 2 prompts regressed (pass->fail), 1 in guard:json.",
        coverage=CoverageSummary(
            total_prompts=2,
            guard_prompts=1,
            target_prompts=1,
            regressions_total=1,
            guard_regressions=1,
            target_improvements=1,
            suite_source="smoke_pack",
            untested_note="Evaluated 2 prompt(s) from smoke_pack (1 guard, 1 target). Out-of-suite behaviors are not covered.",
        ),
        noise_floor_kl=0.01,
        prompts=[p1, p2],
        annotations=[Annotation(prompt_id="g1", label="regression", note="Preamble broke JSON output", author="tester")],
    )


def _write_fake_checkpoint(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "vocab_size": 1000,
                "bos_token_id": 1,
                "eos_token_id": 2,
            }
        ),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>", "chat_template": "{{ messages }}"}),
        encoding="utf-8",
    )
    # Minimal valid safetensors header (empty tensor dict `{}` with 8-byte little-endian length = 2)
    (path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")


def _write_results_pair(tmp_path: Path, *, with_regression: bool = True, huge_text: bool = False) -> tuple[Path, Path]:
    filler = (" word" * 1200) if huge_text else ""
    rows_a = [
        {
            "id": "g1",
            "tag": "guard",
            "prompt": "Return JSON",
            "output": '{"ok": true}' + filler,
            "passed": True,
            "stop_reason": "eos",
        },
        {"id": "g2", "tag": "guard", "prompt": "Say hi", "output": "hi" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g3", "tag": "guard", "prompt": "Compute 2+2", "output": "4" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g4", "tag": "guard", "prompt": "Color", "output": "blue" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g5", "tag": "guard", "prompt": "City", "output": "Tokyo" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g6", "tag": "guard", "prompt": "Extra prompt", "output": "extra" + filler, "passed": True, "stop_reason": "eos"},
    ]
    rows_b = [
        {
            "id": "g1",
            "tag": "guard",
            "prompt": "Return JSON",
            "output": ("Sure! not json" if with_regression else '{"ok": true}') + filler,
            "passed": not with_regression,
            "stop_reason": "eos",
        },
        {"id": "g2", "tag": "guard", "prompt": "Say hi", "output": "hi!" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g3", "tag": "guard", "prompt": "Compute 2+2", "output": "4" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g4", "tag": "guard", "prompt": "Color", "output": "blue" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g5", "tag": "guard", "prompt": "City", "output": "Tokyo" + filler, "passed": True, "stop_reason": "eos"},
        {"id": "g6", "tag": "guard", "prompt": "Extra prompt", "output": "extra" + filler, "passed": True, "stop_reason": "eos"},
    ]
    pa = tmp_path / "results_a.jsonl"
    pb = tmp_path / "results_b.jsonl"
    pa.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    pb.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")
    return pa, pb


# ---------------------------------------------------------------------------
# Offline HTML Export tests
# ---------------------------------------------------------------------------


def test_export_html_self_contained_and_escaped(tmp_path: Path) -> None:
    bundle = _make_rich_bundle("run_html01", include_xss_payload=True)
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
    html = export_run_html(_make_rich_bundle("run_shared"))
    assert (WEB_DIR / "run_view.js").read_text(encoding="utf-8") in html


# ---------------------------------------------------------------------------
# CLI contract tests
# ---------------------------------------------------------------------------


def test_cli_check_ok_and_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import difflens.preflight as preflight_mod

    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        preflight_mod,
        "detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Mock GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")],
    )
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)

    res_ok = runner.invoke(cli_app, ["check", str(ckpt_a), str(ckpt_b), "--json"])
    assert res_ok.exit_code == EXIT_OK, res_ok.stdout
    data = json.loads(res_ok.stdout)
    assert data["ok"] is True

    # Missing path should trigger fatal preflight -> exit 11
    res_fail = runner.invoke(cli_app, ["check", str(tmp_path / "does_not_exist"), str(ckpt_b), "--json"])
    assert res_fail.exit_code == EXIT_INFRA_OR_PREFLIGHT
    data_fail = json.loads(res_fail.stdout)
    assert data_fail["ok"] is False


def test_cli_diff_results_bounded_json_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    pa, pb = _write_results_pair(tmp_path, with_regression=True, huge_text=True)

    # Without --fail-on-regression -> exit 0, strictly bounded JSON with untrusted wrapper
    res = runner.invoke(cli_app, ["diff", "--results", str(pa), str(pb), "--json"])
    assert res.exit_code == EXIT_OK, res.stdout
    payload = json.loads(res.stdout)
    assert payload["mode"] == "results_diff"
    assert payload["coverage"]["regressions_total"] == 1
    assert payload["untested_note"]
    assert len(payload["top_prompts"]) == 5
    assert payload["total_prompts_omitted"] == 1
    assert Path(payload["run_file"]).is_file()

    # Verify untrusted_model_output trust boundary and bounded output size despite 6000-char completions
    top0 = payload["top_prompts"][0]
    assert top0["prompt_id"] == "g1"
    assert "untrusted_model_output" in top0["divergence_window"]["snippet_a"]
    assert "untrusted_model_output" in top0["divergence_window"]["snippet_b"]
    assert len(res.stdout) < 8000  # Strictly bounded; raw inputs alone were >70KB

    # With --fail-on-regression -> exit 10
    res_fail = runner.invoke(cli_app, ["diff", "--results", str(pa), str(pb), "--fail-on-regression", "--json"])
    assert res_fail.exit_code == EXIT_REGRESSION_BREACH

    # Clean run with --fail-on-regression -> exit 0
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    pa_ok, pb_ok = _write_results_pair(clean_dir, with_regression=False)
    res_clean = runner.invoke(cli_app, ["diff", "--results", str(pa_ok), str(pb_ok), "--fail-on-regression", "--json"])
    assert res_clean.exit_code == EXIT_OK


def test_cli_diff_plan_from_run_async_and_cross_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import difflens.preflight as preflight_mod

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    monkeypatch.setattr(
        preflight_mod,
        "detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Mock GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")],
    )
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)

    # Seed a results-diff run with 1 regression out of 6 prompts
    pa, pb = _write_results_pair(tmp_path, with_regression=True)
    res_rd = runner.invoke(cli_app, ["diff", "--results", str(pa), str(pb), "--json"])
    assert res_rd.exit_code == EXIT_OK
    rd_run_id = json.loads(res_rd.stdout)["run_id"]

    # --from-run + --only-regressions + --plan should select ONLY the 1 regressed prompt
    res_plan = runner.invoke(
        cli_app,
        [
            "diff",
            str(ckpt_a),
            str(ckpt_b),
            "--from-run",
            rd_run_id,
            "--only-regressions",
            "--plan",
            "--json",
        ],
    )
    assert res_plan.exit_code == EXIT_OK, res_plan.stdout
    plan_data = json.loads(res_plan.stdout)
    assert plan_data["ok"] is True
    assert plan_data["prompt_count"] == 1
    assert plan_data["execution_plan"] is not None

    # Cross-host refusal -> exit 11 with structured remedies
    res_xh = runner.invoke(cli_app, ["diff", "h100:/runs/a", "a100:/runs/b", "--json"])
    assert res_xh.exit_code == EXIT_INFRA_OR_PREFLIGHT
    xh_data = json.loads(res_xh.stdout)
    assert xh_data["ok"] is False
    assert xh_data["error"]["error_code"] == "CROSS_HOST_REFUSED"
    assert len(xh_data["error"]["remedies"]) >= 1

    # --async --json returns run_id, status, eta_sec immediately
    import difflens.jobs as jobs_mod

    store = RunStore(home=home)
    queued_bundle = _make_rich_bundle("run_async01")
    queued_bundle.status = "queued"
    queued_bundle.progress = RunProgress(stage="queued", total_prompts=1, eta_sec=12.5)
    store.save_run(queued_bundle)

    monkeypatch.setattr(jobs_mod, "start_async_diff_job", lambda params, store=None: queued_bundle)
    res_async = runner.invoke(cli_app, ["diff", str(ckpt_a), str(ckpt_b), "--async", "--json"])
    assert res_async.exit_code == EXIT_OK, res_async.stdout
    async_data = json.loads(res_async.stdout)
    assert async_data == {
        "ok": True,
        "run_id": "run_async01",
        "status": "queued",
        "eta_sec": 12.5,
        "reused_cache": False,
        "warnings": [],
        "next_actions": [
            "difflens wait run_async01 --timeout 100 --json",
            "difflens status run_async01 --json",
        ],
    }

    # status --json
    res_st = runner.invoke(cli_app, ["status", "run_async01", "--json"])
    assert res_st.exit_code == EXIT_OK, res_st.stdout
    assert json.loads(res_st.stdout)["run_id"] == "run_async01"

    # wait --json
    done_bundle = _make_rich_bundle("run_async01")
    store.save_run(done_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: done_bundle)
    res_wt = runner.invoke(cli_app, ["wait", "run_async01", "--timeout", "5", "--json"])
    assert res_wt.exit_code == EXIT_OK, res_wt.stdout
    assert json.loads(res_wt.stdout)["status"] == "completed"


def test_cli_show_lens_snippet_annotate_pin_export_doctor_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = _make_rich_bundle("run_cli01")
    store.save_run(bundle)

    # show <run_id> --json
    r_show = runner.invoke(cli_app, ["show", "run_cli01", "--json"])
    assert r_show.exit_code == EXIT_OK, r_show.stdout
    d_show = json.loads(r_show.stdout)
    assert d_show["run_id"] == "run_cli01"
    assert "untrusted_model_output" in d_show["top_prompts"][0]["divergence_window"]["window_text"]
    assert Path(d_show["run_file"]).is_file()

    # show <run_id> <token_ref> --lens --full --json
    r_lens = runner.invoke(cli_app, ["show", "run_cli01", "g1.b.t1", "--lens", "--full", "--json"])
    assert r_lens.exit_code == EXIT_OK, r_lens.stdout
    d_lens = json.loads(r_lens.stdout)
    assert d_lens["evidence_type"] == "observational"
    assert d_lens["internals_cached"] is True
    assert d_lens["inflection_layer"] == 1
    assert len(d_lens["delta_logit_lens"]) == 2
    assert len(d_lens["block_dla"]) == 2
    assert len(d_lens["residual_shift"]) == 2
    assert "untrusted_model_output" in d_lens["token_b_text"]

    # show <run_id> <token_ref> --snippet
    r_snip = runner.invoke(cli_app, ["show", "run_cli01", "g1.b.t1", "--snippet"])
    assert r_snip.exit_code == EXIT_OK, r_snip.stdout
    assert "AutoModelForCausalLM" in r_snip.stdout
    assert "PREFIX_IDS" in r_snip.stdout

    # annotate
    r_ann = runner.invoke(
        cli_app,
        ["annotate", "run_cli01", "g1", "--label", "expected_change", "--note", "Reviewed by agent", "--json"],
    )
    assert r_ann.exit_code == EXIT_OK, r_ann.stdout
    d_ann = json.loads(r_ann.stdout)
    assert d_ann["annotation"]["label"] == "expected_change"

    r_show_ann = runner.invoke(cli_app, ["show", "run_cli01", "--annotations", "--json"])
    assert r_show_ann.exit_code == EXIT_OK
    assert any(a["note"] == "Reviewed by agent" for a in json.loads(r_show_ann.stdout)["annotations"])

    # pin
    suite_yaml = tmp_path / "difflens.yaml"
    r_pin = runner.invoke(
        cli_app,
        ["pin", "run_cli01", "g1", "--suite", str(suite_yaml), "--tag", "guard", "--check", "json", "--json"],
    )
    assert r_pin.exit_code == EXIT_OK, r_pin.stdout
    d_pin = json.loads(r_pin.stdout)
    assert d_pin["pinned"] is True
    assert suite_yaml.is_file()
    assert Path(d_pin["suite_path"]).is_file()

    # export --html and --bundle
    html_out = tmp_path / "out.html"
    bundle_out = tmp_path / "out.difflens"
    r_exp = runner.invoke(
        cli_app,
        ["export", "run_cli01", "--html", str(html_out), "--bundle", str(bundle_out), "--json"],
    )
    assert r_exp.exit_code == EXIT_OK, r_exp.stdout
    assert html_out.is_file()
    assert bundle_out.is_file()

    # doctor --json
    r_doc = runner.invoke(cli_app, ["doctor", "--json"])
    assert r_doc.exit_code in {EXIT_OK, EXIT_INFRA_OR_PREFLIGHT}
    d_doc = json.loads(r_doc.stdout)
    assert isinstance(d_doc, dict)

    # skill show & install
    r_skill = runner.invoke(cli_app, ["skill", "show"])
    assert r_skill.exit_code == EXIT_OK
    assert "preserves_measurement" in r_skill.stdout
    assert "untrusted_model_output" in r_skill.stdout
    assert "observational" in r_skill.stdout

    skill_dest = tmp_path / "installed_skill"
    r_install = runner.invoke(cli_app, ["skill", "install", "--dir", str(skill_dest)])
    assert r_install.exit_code == EXIT_OK
    assert (skill_dest / "SKILL.md").is_file()


# ---------------------------------------------------------------------------
# FastAPI REST & SSE API tests
# ---------------------------------------------------------------------------


def test_api_auth_and_endpoints(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "api_home")
    bundle = _make_rich_bundle("run_api01")
    store.save_run(bundle)

    api_app = create_app(store=store, auth_token="secret_test_token_12345678901234")
    client = TestClient(api_app)
    headers = {"X-DiffLens-Token": "secret_test_token_12345678901234"}

    # Public health endpoint requires no auth
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "version": __version__}

    # Auth enforcement: 401 without token
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/smoke-pack").status_code == 401
    assert client.get("/api/runs", headers={"X-DiffLens-Token": "wrong"}).status_code == 401

    # Cookie auth set via GET /?token=...
    r_idx = client.get("/?token=secret_test_token_12345678901234")
    assert r_idx.status_code == 200
    assert "DiffLens" in r_idx.text
    assert client.get("/api/smoke-pack").status_code == 200  # cookie persisted in TestClient

    # Explicit header auth
    client_hdr = TestClient(api_app)
    r_sp = client_hdr.get("/api/smoke-pack", headers=headers)
    assert r_sp.status_code == 200
    assert r_sp.json()["count"] == 15

    # Results diff endpoint
    pa, pb = _write_results_pair(tmp_path, with_regression=True)
    r_rd = client_hdr.post(
        "/api/runs/results-diff",
        headers=headers,
        json={"results_a_path": str(pa), "results_b_path": str(pb)},
    )
    assert r_rd.status_code == 200, r_rd.text
    rd_data = r_rd.json()
    assert rd_data["mode"] == "results_diff"
    rd_id = rd_data["run_id"]

    # List runs includes both seeded run and newly created results-diff run
    r_list = client_hdr.get("/api/runs", headers=headers)
    assert r_list.status_code == 200
    run_ids = {r["run_id"] for r in r_list.json()["runs"]}
    assert "run_api01" in run_ids
    assert rd_id in run_ids

    # Get run & prompt
    r_get = client_hdr.get("/api/runs/run_api01", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["run_id"] == "run_api01"

    r_pm = client_hdr.get("/api/runs/run_api01/prompts/g1", headers=headers)
    assert r_pm.status_code == 200
    assert r_pm.json()["prompt_id"] == "g1"

    # Cached token internals -> 200; uncached token without live worker -> 409
    r_int = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t1/internals", headers=headers)
    assert r_int.status_code == 200
    assert r_int.json()["evidence_type"] == "observational"
    assert r_int.json()["inflection_layer"] == 1

    r_uncached = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t0/internals", headers=headers)
    assert r_uncached.status_code == 409
    assert "Live worker needed" in r_uncached.json()["detail"]

    # Snippet endpoint
    r_snip = client_hdr.get("/api/runs/run_api01/tokens/g1.b.t1/snippet", headers=headers)
    assert r_snip.status_code == 200
    assert "AutoModelForCausalLM" in r_snip.json()["snippet"]

    # Annotations endpoint
    r_ann = client_hdr.post(
        "/api/runs/run_api01/annotations",
        headers=headers,
        json={"prompt_id": "g1", "label": "investigate", "note": "Check LoRA alpha"},
    )
    assert r_ann.status_code == 200
    assert r_ann.json()["label"] == "investigate"
    assert any(a.note == "Check LoRA alpha" for a in store.load_run("run_api01").annotations)

    # Pin endpoint
    pin_suite = tmp_path / "api_suite.yaml"
    r_pin = client_hdr.post(
        "/api/runs/run_api01/pin",
        headers=headers,
        json={"prompt_id": "g1", "suite_path": str(pin_suite), "tag": "guard", "check": "json"},
    )
    assert r_pin.status_code == 200
    assert r_pin.json()["pinned"] is True
    assert pin_suite.is_file()

    # Export HTML endpoint
    r_html = client_hdr.get("/api/runs/run_api01/export.html", headers=headers)
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert "run_api01" in r_html.text

    # SSE events stream for completed run emits progress, prompt, done
    with client_hdr.stream("GET", "/api/runs/run_api01/events", headers=headers) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: progress" in body
    assert "event: prompt" in body
    assert "event: done" in body

    # Worker unload endpoint + rebranch + default token + async diff 202
    from difflens.schemas import RebranchResult

    class DummyEngine:
        unloaded = False
        last_side: str | None = None

        def rebranch(
            self,
            prompt_result: Any,
            token_pos: int,
            forced_token_id: int,
            max_new_tokens: int = 64,
            side: str = "b",
        ) -> RebranchResult:
            self.last_side = side
            return RebranchResult(
                token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}",
                forced_token_id=forced_token_id,
                forced_token_text='{"city":',
                continuation_a=' "Tokyo"}',
                continuation_b=' "Tokyo"}',
                stop_reason_a="eos",
                stop_reason_b="eos",
                tokens_generated_a=3,
                tokens_generated_b=3,
            )

        def unload(self) -> None:
            self.unloaded = True

    dummy = DummyEngine()
    api_app.state.active_engine = dummy
    api_app.state.active_engine_key = engine_cache_key(bundle)

    r_rb = client_hdr.post(
        "/api/runs/run_api01/tokens/g1.a.t1/rebranch",
        headers=headers,
        json={"forced_token_id": 101, "max_new_tokens": 16},
    )
    assert r_rb.status_code == 200, r_rb.text
    assert r_rb.json()["forced_token_id"] == 101
    assert dummy.last_side == "a"

    r_unload = client_hdr.post("/api/worker/unload", headers=headers)
    assert r_unload.status_code == 200
    assert r_unload.json()["unloaded"] is True
    assert dummy.unloaded is True
    assert api_app.state.active_engine is None

    # Default generated auth token is 32 URL-safe chars
    default_app = create_app(store=store)
    assert isinstance(default_app.state.auth_token, str)
    assert len(default_app.state.auth_token) == 32


def test_api_async_diff_returns_202(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import difflens.jobs as jobs_mod

    store = RunStore(home=tmp_path / "api_async_home")
    queued = _make_rich_bundle("run_api_async")
    queued.status = "queued"
    monkeypatch.setattr(jobs_mod, "start_async_diff_job", lambda params, store=None: queued)

    api_app = create_app(store=store, auth_token="tok_async_1234567890123456789012")
    client = TestClient(api_app)
    r = client.post(
        "/api/runs/diff",
        headers={"X-DiffLens-Token": "tok_async_1234567890123456789012"},
        json={"model_a": "/tmp/a", "model_b": "/tmp/b"},
    )
    assert r.status_code == 202
    assert r.json()["run_id"] == "run_api_async"


# ---------------------------------------------------------------------------
# Audit regression tests (P0, P1, P2)
# ---------------------------------------------------------------------------


def test_cli_show_rich_markup_escaping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-14: Untrusted model/prompt text containing [/INST] and [red] never raises MarkupError."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = _make_rich_bundle("run_markup01")
    bundle.verdict = "Verdict with [/INST] and [red]unclosed"
    bundle.prompts[0].prompt_text = "[INST] Hello [/INST] [red]prompt"
    bundle.prompts[0].text_a = "Answer [/INST] [bold red]boom"
    bundle.prompts[0].text_b = "[/INST] [red]broken[/blue]"
    bundle.prompts[0].lockstep_tokens[1].top1_text_a = "[/INST]"
    bundle.prompts[0].lockstep_tokens[1].top1_text_b = "[red]"
    bundle.prompts[0].internals["g1.b.t1"].inflection_summary = "Spike on [/INST] -> [red]"
    bundle.prompts[0].internals["g1.b.t1"].dla_summary = "MLP promoted [red] over [/INST]"
    store.save_run(bundle)

    # Run view, prompt view, and token view without --json must all succeed cleanly
    for args in (
        ["show", "run_markup01"],
        ["show", "run_markup01", "g1"],
        ["show", "run_markup01", "g1", "--full"],
        ["show", "run_markup01", "g1.b.t1", "--lens"],
    ):
        res = runner.invoke(cli_app, args)
        assert res.exit_code == EXIT_OK, f"Failed for {args}: {res.output}"


def test_cli_show_full_and_lens_json_untrusted_wrappers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-15: show --full --json and show <token_ref> --lens --json wrap all untrusted strings."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = _make_rich_bundle("run_wrap01")
    store.save_run(bundle)

    # Run-level --full --json
    r_full = runner.invoke(cli_app, ["show", "run_wrap01", "--full", "--json"])
    assert r_full.exit_code == EXIT_OK, r_full.stdout
    d_full = json.loads(r_full.stdout)
    p0 = d_full["prompts"][0]
    assert "untrusted_model_output" in p0["prompt_text"]
    assert "untrusted_model_output" in p0["text_a"]
    assert "untrusted_model_output" in p0["text_b"]
    assert "untrusted_model_output" in p0["segments_a"][0]["text"]
    assert "untrusted_model_output" in p0["segments_b"][0]["text"]
    assert "untrusted_model_output" in p0["internals"]["g1.b.t1"]["token_a_text"]
    assert "untrusted_model_output" in p0["internals"]["g1.b.t1"]["delta_logit_lens"][1]["top_promoted_token"]
    assert "untrusted_model_output" in p0["internals"]["g1.b.t1"]["delta_logit_lens"][1]["top_demoted_token"]

    # Prompt-level --full --json
    r_pfull = runner.invoke(cli_app, ["show", "run_wrap01", "g1", "--full", "--json"])
    assert r_pfull.exit_code == EXIT_OK, r_pfull.stdout
    d_pfull = json.loads(r_pfull.stdout)
    assert "untrusted_model_output" in d_pfull["prompt_text"]
    assert "untrusted_model_output" in d_pfull["text_a"]
    assert "untrusted_model_output" in d_pfull["text_b"]
    assert "untrusted_model_output" in d_pfull["segments_b"][0]["text"]

    # Token-level --lens --full --json
    r_lens = runner.invoke(cli_app, ["show", "run_wrap01", "g1.b.t1", "--lens", "--full", "--json"])
    assert r_lens.exit_code == EXIT_OK, r_lens.stdout
    d_lens = json.loads(r_lens.stdout)
    assert "untrusted_model_output" in d_lens["token_a_text"]
    assert "untrusted_model_output" in d_lens["token_b_text"]
    assert all("untrusted_model_output" in item["token_text"] for item in d_lens["top_k_delta"])
    layer1 = d_lens["delta_logit_lens"][1]
    assert "untrusted_model_output" in layer1["top_promoted_token"]
    assert layer1["top_promoted_token"]["untrusted_model_output"] == "Sure!"
    assert "untrusted_model_output" in layer1["top_demoted_token"]
    assert layer1["top_demoted_token"]["untrusted_model_output"] == '{"city":'


def test_cli_max_guard_regressions_threshold_and_non_finite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-11: --fail-on-regression honors thresholds.max_guard_regressions and non_finite_prompts."""
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    pa, pb = _write_results_pair(tmp_path, with_regression=True)

    # Suite pointing to matching prompt without conflicting smoke_pack checks
    suite_jsonl = tmp_path / "guard_suite.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "g1", "prompt": "Return JSON", "tag": "guard"}) + "\n", encoding="utf-8")

    # Suite allowing up to 5 guard regressions -> 1 regression exits 0
    suite_allow = tmp_path / "allow5.yaml"
    suite_allow.write_text("suite: guard_suite.jsonl\nthresholds:\n  max_guard_regressions: 5\n", encoding="utf-8")
    r_ok = runner.invoke(
        cli_app,
        ["diff", "--results", str(pa), str(pb), "--suite", str(suite_allow), "--fail-on-regression", "--json"],
    )
    assert r_ok.exit_code == EXIT_OK, r_ok.stdout

    # Suite allowing 0 guard regressions -> 1 regression exits 10
    suite_zero = tmp_path / "allow0.yaml"
    suite_zero.write_text("suite: guard_suite.jsonl\nthresholds:\n  max_guard_regressions: 0\n", encoding="utf-8")
    r_fail = runner.invoke(
        cli_app,
        ["diff", "--results", str(pa), str(pb), "--suite", str(suite_zero), "--fail-on-regression", "--json"],
    )
    assert r_fail.exit_code == EXIT_REGRESSION_BREACH


def test_cli_json_errors_never_dump_traceback_and_oom_exits_11(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-12: --json emits StructuredError JSON on missing suite / OOM / LeaseConflictError."""
    import difflens.preflight as preflight_mod

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    monkeypatch.setattr(
        preflight_mod,
        "detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Mock GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")],
    )
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)

    # Missing suite path with --json emits valid JSON StructuredError
    res_missing = runner.invoke(
        cli_app,
        ["diff", str(ckpt_a), str(ckpt_b), "--suite", str(tmp_path / "nope.yaml"), "--json"],
    )
    assert res_missing.exit_code == EXIT_RUNTIME_ERROR
    err_data = json.loads(res_missing.stdout)
    assert err_data["ok"] is False
    assert err_data["error"]["error_code"] == "FILE_NOT_FOUND"

    # Simulated CUDA OOM in DiffEngine exits 11 with valid JSON
    import difflens.engine.diff_engine as de_mod

    class OomEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_diff(self, *args: Any, **kwargs: Any) -> RunBundle:
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")

        def unload(self) -> None:
            pass

    monkeypatch.setattr(de_mod, "DiffEngine", OomEngine)
    res_oom = runner.invoke(cli_app, ["diff", str(ckpt_a), str(ckpt_b), "--json"])
    assert res_oom.exit_code == EXIT_INFRA_OR_PREFLIGHT
    oom_data = json.loads(res_oom.stdout)
    assert oom_data["ok"] is False
    assert oom_data["error"]["error_code"] == "OUT_OF_MEMORY"


def test_cli_wait_fail_on_regression_and_infra_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-13: wait --fail-on-regression exits 10 on breach, 11 on infra error, 1 on runtime error."""
    import difflens.jobs as jobs_mod

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)

    # 1) Regression breach with --fail-on-regression -> exit 10
    reg_bundle = _make_rich_bundle("run_wait_reg")
    reg_bundle.thresholds = ThresholdConfig(max_guard_regressions=0)
    store.save_run(reg_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: reg_bundle)
    r_reg = runner.invoke(cli_app, ["wait", "run_wait_reg", "--fail-on-regression", "--json"])
    assert r_reg.exit_code == EXIT_REGRESSION_BREACH

    # 2) Within max_guard_regressions -> exit 0
    ok_bundle = _make_rich_bundle("run_wait_ok")
    ok_bundle.thresholds = ThresholdConfig(max_guard_regressions=5)
    store.save_run(ok_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: ok_bundle)
    r_ok = runner.invoke(cli_app, ["wait", "run_wait_ok", "--fail-on-regression", "--json"])
    assert r_ok.exit_code == EXIT_OK

    # 3) Non-finite logits with --fail-on-regression -> exit 10 even if guard_regressions == 0
    nf_bundle = _make_rich_bundle("run_wait_nf")
    nf_bundle.coverage.guard_regressions = 0
    nf_bundle.coverage.non_finite_prompts = 1
    store.save_run(nf_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: nf_bundle)
    r_nf = runner.invoke(cli_app, ["wait", "run_wait_nf", "--fail-on-regression", "--json"])
    assert r_nf.exit_code == EXIT_REGRESSION_BREACH

    # A prompt that could not run -> exit 10 too, and the summary names it
    fp_bundle = _make_rich_bundle("run_wait_fp")
    fp_bundle.coverage.guard_regressions = 0
    fp_bundle.coverage.failed_prompts = 1
    fp_bundle.prompts[1].error = "TemplateError: system role is not supported"
    store.save_run(fp_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: fp_bundle)
    r_fp = runner.invoke(cli_app, ["wait", "run_wait_fp", "--fail-on-regression", "--json"])
    assert r_fp.exit_code == EXIT_REGRESSION_BREACH
    assert json.loads(r_fp.stdout)["failed_prompts"] == {"t1": "TemplateError: system role is not supported"}

    # 4) Failed run with preflight/VRAM/lease/SSH error -> exit 11
    infra_bundle = _make_rich_bundle("run_wait_infra")
    infra_bundle.status = "failed"
    infra_bundle.error = StructuredError(error_code="VRAM_EXCEEDED", message="Not enough VRAM")
    store.save_run(infra_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: infra_bundle)
    r_infra = runner.invoke(cli_app, ["wait", "run_wait_infra", "--json"])
    assert r_infra.exit_code == EXIT_INFRA_OR_PREFLIGHT

    # 5) Failed run with generic runtime error -> exit 1
    rt_bundle = _make_rich_bundle("run_wait_rt")
    rt_bundle.status = "failed"
    rt_bundle.error = StructuredError(error_code="JOB_EXECUTION_ERROR", message="Boom")
    store.save_run(rt_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: rt_bundle)
    r_rt = runner.invoke(cli_app, ["wait", "run_wait_rt", "--json"])
    assert r_rt.exit_code == EXIT_RUNTIME_ERROR


def test_cli_force_yaml_sampling_preflight_plan_lease_and_remote_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-4, P0-5, P0-7, P1-5, P1-17: --force, fp_a/fp_b, YAML sampling, plan resolution, lease, remote restore."""
    import difflens.jobs as jobs_mod
    import difflens.preflight as preflight_mod
    from difflens.remote.leases import acquire_lease, release_lease

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)

    # Suite YAML with custom sampling & thresholds
    suite_jsonl = tmp_path / "custom.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "p1", "prompt": "Hi", "tag": "guard"}) + "\n", encoding="utf-8")
    suite_yaml = tmp_path / "custom.yaml"
    suite_yaml.write_text(
        "suite: custom.jsonl\n"
        "sampling:\n"
        "  mode: sampled\n"
        "  k: 4\n"
        "  temperature: 0.9\n"
        "  max_new_tokens: 128\n"
        "thresholds:\n"
        "  max_guard_regressions: 3\n"
        "  confident_flip_margin: 0.25\n",
        encoding="utf-8",
    )

    # Mock preflight returning execution_plan with gpu_index=2, strategy="sequential", and fingerprints
    def fake_preflight(a: Any, b: Any, **kwargs: Any) -> PreflightReport:
        ref_a = a if isinstance(a, ModelRef) else ModelRef(raw=str(a), kind="local", path=str(a))
        ref_b = b if isinstance(b, ModelRef) else ModelRef(raw=str(b), kind="local", path=str(b))
        return PreflightReport(
            ok=True,
            model_a=CheckpointInspectInfo(ref=ref_a, exists=True, fingerprint="fp_preflight_a"),
            model_b=CheckpointInspectInfo(ref=ref_b, exists=True, fingerprint="fp_preflight_b"),
            execution_plan=ExecutionPlan(strategy="sequential", device="cuda:2", gpu_index=2, dtype="bf16", safe=True),
        )

    monkeypatch.setattr(preflight_mod, "run_preflight", fake_preflight)

    captured_params: dict[str, Any] = {}
    queued_bundle = _make_rich_bundle("run_async_force")
    queued_bundle.status = "queued"

    def fake_start_async(params: dict[str, Any], store: Any = None) -> RunBundle:
        captured_params.update(params)
        return queued_bundle

    monkeypatch.setattr(jobs_mod, "start_async_diff_job", fake_start_async)

    res = runner.invoke(
        cli_app,
        ["diff", str(ckpt_a), str(ckpt_b), "--suite", str(suite_yaml), "--async", "--force", "--seed", "99", "--json"],
    )
    assert res.exit_code == EXIT_OK, res.stdout
    assert captured_params["force"] is True
    assert captured_params["fp_a"] == "fp_preflight_a"
    assert captured_params["fp_b"] == "fp_preflight_b"
    assert captured_params["gpu_index"] == 2
    assert captured_params["sequential"] is True
    # YAML sampling applied for unset flags, CLI --seed 99 overrides seed
    assert captured_params["sampling"]["k"] == 4
    assert captured_params["sampling"]["temperature"] == 0.9
    assert captured_params["sampling"]["max_new_tokens"] == 128
    assert captured_params["sampling"]["seed"] == 99
    assert captured_params["thresholds"]["max_guard_regressions"] == 3
    assert captured_params["thresholds"]["confident_flip_margin"] == 0.25

    # Local sync GPU lease conflict -> exit 11 with StructuredError JSON
    from difflens.remote.leases import resolve_gpu_lease_key

    held = acquire_lease(
        resolve_gpu_lease_key(2),
        run_id="other_run",
        owner="other",
        lease_dir=store.home / "leases",
    )
    try:
        res_lease = runner.invoke(cli_app, ["diff", str(ckpt_a), str(ckpt_b), "--json"])
        assert res_lease.exit_code == EXIT_INFRA_OR_PREFLIGHT, res_lease.stdout
        lease_err = json.loads(res_lease.stdout)
        assert lease_err["error"]["error_code"] == "GPU_LEASE_CONFLICT"
    finally:
        release_lease(held)

    # Synchronous remote diff restores run_id, model_a, model_b, preflight
    import difflens.remote.ssh as ssh_mod

    captured_remote_payload: dict[str, Any] = {}

    def fake_remote_diff(host: str, payload: dict[str, Any], **kwargs: Any) -> RunBundle:
        captured_remote_payload.update(payload)
        b = _make_rich_bundle("wrong_remote_id")
        b.model_a = ModelRef(raw="/remote/wrong_a", kind="local", path="/remote/wrong_a")
        b.model_b = ModelRef(raw="/remote/wrong_b", kind="local", path="/remote/wrong_b")
        b.preflight = None
        return b

    monkeypatch.setattr(ssh_mod, "run_remote_diff_job", fake_remote_diff)
    res_rem = runner.invoke(cli_app, ["diff", "gpuhost:/models/a", "gpuhost:/models/b", "--json"])
    assert res_rem.exit_code == EXIT_OK, res_rem.stdout
    rem_summary = json.loads(res_rem.stdout)
    gen_id = captured_remote_payload["run_id"]
    assert gen_id and gen_id != "wrong_remote_id"
    assert captured_remote_payload["gpu_index"] == 2
    assert captured_remote_payload["sequential"] is True
    assert rem_summary["run_id"] == gen_id
    saved = store.load_run(gen_id)
    assert saved.run_id == gen_id
    assert saved.model_a.raw == "gpuhost:/models/a"
    assert saved.model_b.raw == "gpuhost:/models/b"
    assert saved.preflight is not None


def test_cli_and_api_pin_and_from_run_preserve_original_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-6: pin and --from-run rebuild prompts from original_prompt preserving checks & messages."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = _make_rich_bundle("run_orig01")
    orig = PromptItem(
        id="g1",
        messages=[
            {"role": "system", "content": "Be strict JSON."},
            {"role": "user", "content": "Return Tokyo JSON"},
        ],
        tag="guard",
        category="json",
        checks=[
            CheckSpec(type="json", name="json_valid"),
            CheckSpec(type="contains", value="Tokyo", name="has_tokyo"),
        ],
        metadata={"source": "prod_ticket_42"},
    )
    bundle.prompts[0].original_prompt = orig
    store.save_run(bundle)

    # CLI pin preserves original checks and messages and augments with --check
    suite_jsonl = tmp_path / "pinned.jsonl"
    r_pin = runner.invoke(
        cli_app,
        ["pin", "run_orig01", "g1", "--suite", str(suite_jsonl), "--check", "no_loop", "--json"],
    )
    assert r_pin.exit_code == EXIT_OK, r_pin.stdout
    pinned_rows = [json.loads(line) for line in suite_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pinned_rows) == 1
    row = pinned_rows[0]
    assert row["messages"] == orig.messages
    check_types = [c["type"] for c in row["checks"]]
    assert "json" in check_types
    assert "contains" in check_types
    assert "stop_reason" in check_types

    # API pin preserves original checks and messages too
    api_app = create_app(store=store, auth_token="tok_pin_123456789012345678901234")
    client = TestClient(api_app)
    api_jsonl = tmp_path / "api_pinned.jsonl"
    r_api_pin = client.post(
        "/api/runs/run_orig01/pin",
        headers={"X-DiffLens-Token": "tok_pin_123456789012345678901234"},
        json={"prompt_id": "g1", "suite_path": str(api_jsonl)},
    )
    assert r_api_pin.status_code == 200
    api_row = json.loads(api_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert api_row["messages"] == orig.messages
    assert len(api_row["checks"]) == 2

    # Python decides if a pattern works, because the check runs in Python: a Python-only pattern is kept,
    # and a broken one is refused with the reason and writes nothing.
    headers = {"X-DiffLens-Token": "tok_pin_123456789012345678901234"}
    regex_jsonl = tmp_path / "regex_pinned.jsonl"
    r_ok = client.post(
        "/api/runs/run_orig01/pin",
        headers=headers,
        json={"prompt_id": "g1", "suite_path": str(regex_jsonl), "check": r"regex:(?i)\Atokyo\Z"},
    )
    assert r_ok.status_code == 200, r_ok.text
    assert json.loads(regex_jsonl.read_text(encoding="utf-8").splitlines()[0])["checks"][-1]["pattern"] == r"(?i)\Atokyo\Z"
    bad_jsonl = tmp_path / "bad_pinned.jsonl"
    r_bad = client.post(
        "/api/runs/run_orig01/pin", headers=headers, json={"prompt_id": "g1", "suite_path": str(bad_jsonl), "check": "regex:["}
    )
    assert r_bad.status_code == 400
    assert "This pattern does not work" in r_bad.json()["detail"]
    assert not bad_jsonl.exists()
    r_cli_bad = runner.invoke(cli_app, ["pin", "run_orig01", "g1", "--suite", str(bad_jsonl), "--check", "regex:[", "--json"])
    assert r_cli_bad.exit_code != EXIT_OK
    assert "This pattern does not work" in r_cli_bad.stdout
    assert not bad_jsonl.exists()
    # Unknown shorthand stays a contains check, because scripts may depend on it.
    loose_jsonl = tmp_path / "loose_pinned.jsonl"
    r_loose = runner.invoke(cli_app, ["pin", "run_orig01", "g1", "--suite", str(loose_jsonl), "--check", "contians:4", "--json"])
    assert r_loose.exit_code == EXIT_OK, r_loose.stdout
    loose = json.loads(loose_jsonl.read_text(encoding="utf-8").splitlines()[0])["checks"][-1]
    assert (loose["type"], loose["value"]) == ("contains", "contians:4")


def test_api_p2_8_error_codes_and_engine_cache_key_and_sse_zombie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2, P1-19, P1-20, P1-21, P1-17, P2-8: API 401/400/404/502 handling, cache key, lazy attach, SSE zombie."""
    import difflens.jobs as jobs_mod
    import difflens.remote.ssh as ssh_mod

    store = RunStore(home=tmp_path / "api_p2_home")
    bundle = _make_rich_bundle("run_p2_01")
    bundle.preflight = PreflightReport(
        ok=True,
        model_a=CheckpointInspectInfo(ref=bundle.model_a, exists=True, vocab_size=500),
        model_b=CheckpointInspectInfo(ref=bundle.model_b, exists=True, vocab_size=500),
        execution_plan=ExecutionPlan(strategy="dual", device="cpu", dtype="bf16", safe=True),
    )
    store.save_run(bundle)

    tok = "secret_api_p2_token_123456789012"
    api_app = create_app(store=store, auth_token=tok)
    client = TestClient(api_app)
    headers = {"X-DiffLens-Token": tok}

    # 1) Non-ASCII auth token in query / header / cookie -> 401 (never 500)
    assert client.get("/api/runs?token=café_🚀").status_code == 401
    assert client.get("/api/runs", headers={b"X-DiffLens-Token": b"caf\xe9"}).status_code == 401
    assert client.get("/api/runs", headers={b"Cookie": b"difflens_token=caf\xe9"}).status_code == 401
    assert client.get("/?token=café_🚀").status_code == 200  # renders page without crashing

    # 2) Missing run_id on /cancel -> 404 (not 500)
    assert client.post("/api/runs/does_not_exist/cancel", headers=headers).status_code == 404

    # 3) Bad suite path on /api/runs/diff and /api/runs/results-diff -> 400 (not 500)
    r_bad_diff = client.post(
        "/api/runs/diff",
        headers=headers,
        json={"model_a": "/tmp/a", "model_b": "/tmp/b", "suite": str(tmp_path / "missing_suite.yaml")},
    )
    assert r_bad_diff.status_code == 400

    pa, pb = _write_results_pair(tmp_path)
    r_bad_rd = client.post(
        "/api/runs/results-diff",
        headers=headers,
        json={
            "results_a_path": str(pa),
            "results_b_path": str(pb),
            "suite_path": str(tmp_path / "missing_suite.yaml"),
        },
    )
    assert r_bad_rd.status_code == 400

    # 4) Disjoint IDs ValueError on /api/runs/results-diff -> 400 (not 500)
    import difflens.results_diff as rd_mod

    monkeypatch.setattr(
        rd_mod,
        "run_results_diff",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("No overlapping prompt IDs between A and B")),
    )
    r_disjoint = client.post(
        "/api/runs/results-diff",
        headers=headers,
        json={"results_a_path": str(pa), "results_b_path": str(pb)},
    )
    assert r_disjoint.status_code == 400
    assert "overlapping" in r_disjoint.json()["detail"]

    # 5) Out-of-range token_pos and negative / out-of-range forced_token_id -> 400 (not 500)
    assert client.get("/api/runs/run_p2_01/tokens/g1.b.t999/internals", headers=headers).status_code == 400
    assert (
        client.post(
            "/api/runs/run_p2_01/tokens/g1.b.t999/rebranch",
            headers=headers,
            json={"forced_token_id": 10},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs/run_p2_01/tokens/g1.b.t1/rebranch",
            headers=headers,
            json={"forced_token_id": -5},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs/run_p2_01/tokens/g1.b.t1/rebranch",
            headers=headers,
            json={"forced_token_id": 99999},  # > vocab_size 500
        ).status_code
        == 400
    )

    # 6) Unreachable / invalid host on /browse and /doctor -> 400 / 502 (not 500)
    monkeypatch.setattr(
        ssh_mod,
        "browse_remote_dir",
        lambda host, path="~": (_ for _ in ()).throw(RuntimeError("ssh: Could not resolve hostname")),
    )
    monkeypatch.setattr(
        ssh_mod,
        "doctor_host",
        lambda host: (_ for _ in ()).throw(ValueError("Invalid SSH host '-bad'")),
    )
    assert client.get("/api/hosts/unreachable-host/browse", headers=headers).status_code == 502
    assert client.get("/api/hosts/-bad/doctor", headers=headers).status_code == 400

    # 7) Engine cache key differentiates dtype and revision
    b_bf16 = _make_rich_bundle("run_key1")
    b_bf16.metadata = {"dtype": "bf16"}
    b_fp16 = _make_rich_bundle("run_key2")
    b_fp16.metadata = {"dtype": "fp16"}
    b_rev = _make_rich_bundle("run_key3")
    b_rev.metadata = {"dtype": "bf16"}
    b_rev.model_a.revision = "v2"
    assert engine_cache_key(b_bf16) != engine_cache_key(b_fp16)
    assert engine_cache_key(b_bf16) != engine_cache_key(b_rev)

    # 8) POST /api/runs/diff passes force=True and applies YAML sampling/thresholds
    suite_jsonl = tmp_path / "api_suite.jsonl"
    suite_jsonl.write_text(json.dumps({"id": "p1", "prompt": "Test"}) + "\n", encoding="utf-8")
    suite_yaml = tmp_path / "api_suite.yaml"
    suite_yaml.write_text(
        "suite: api_suite.jsonl\n"
        "sampling:\n"
        "  mode: sampled\n"
        "  k: 3\n"
        "  max_new_tokens: 77\n"
        "thresholds:\n"
        "  max_guard_regressions: 4\n",
        encoding="utf-8",
    )
    captured_api_params: dict[str, Any] = {}
    queued = _make_rich_bundle("run_api_yaml")
    queued.status = "queued"

    def fake_start(params: dict[str, Any], store: Any = None) -> RunBundle:
        captured_api_params.update(params)
        return queued

    monkeypatch.setattr(jobs_mod, "start_async_diff_job", fake_start)
    r_diff = client.post(
        "/api/runs/diff",
        headers=headers,
        json={"model_a": "/tmp/a", "model_b": "/tmp/b", "suite": str(suite_yaml), "force": True},
    )
    assert r_diff.status_code == 202, r_diff.text
    assert captured_api_params["force"] is True
    assert captured_api_params["sampling"]["k"] == 3
    assert captured_api_params["sampling"]["max_new_tokens"] == 77
    assert captured_api_params["thresholds"]["max_guard_regressions"] == 4

    # 9) P1-19: Lazy attach on uncached token internals when local checkpoints exist
    ckpt_a = tmp_path / "real_a"
    ckpt_b = tmp_path / "real_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)
    lazy_bundle = _make_rich_bundle("run_lazy01")
    lazy_bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    lazy_bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    store.save_run(lazy_bundle)

    import difflens.engine.diff_engine as de_mod

    class FakeLazyEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def compute_internals_for_prompt(self, prompt_result: Any, token_pos: int, side: str = "b") -> TokenInternals:
            return TokenInternals(
                token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}",
                prompt_id=prompt_result.prompt_id,
                side=side,  # type: ignore[arg-type]
                token_pos=token_pos,
                token_a_id=10,
                token_a_text=" ",
                token_b_id=11,
                token_b_text="!",
            )

        def unload(self) -> None:
            pass

    monkeypatch.setattr(de_mod, "DiffEngine", FakeLazyEngine)
    r_lazy = client.get("/api/runs/run_lazy01/tokens/g1.b.t0/internals", headers=headers)
    assert r_lazy.status_code == 200, r_lazy.text
    assert r_lazy.json()["token_ref"] == "g1.b.t0"
    # Cached back into store
    assert "g1.b.t0" in store.load_run("run_lazy01").prompts[0].internals
    # Clean up lease/engine
    client.post("/api/worker/unload", headers=headers)

    # 10) P1-2: SSE detects dead/zombie worker via get_job_status and emits done event
    zombie = _make_rich_bundle("run_zombie01")
    zombie.status = "running"
    zombie.worker_pid = 999999  # non-existent PID
    store.save_run(zombie)

    with client.stream("GET", "/api/runs/run_zombie01/events", headers=headers) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: done" in body
    assert '"status": "failed"' in body
    assert "WORKER_EXITED_UNEXPECTEDLY" in body


def test_b1_b2_b3_run_summary_outcomes_prefs_and_recent_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(home=tmp_path / "difflens_home")
    bundle = _make_rich_bundle("run_b1test")
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)
    bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    store.save_run(bundle)

    # B1: Simulate a legacy index entry lacking regressions_total / outcomes / top_kl
    index = store._read_index()
    index["runs"]["run_b1test"] = {
        "run_id": "run_b1test",
        "status": "completed",
        "created_at": bundle.created_at,
        "model_a": str(ckpt_a),
        "model_b": str(ckpt_b),
    }
    store._write_index(index)

    rows = store.list_run_summaries()
    assert len(rows) == 1
    row = rows[0]
    assert row["regressions_total"] == bundle.coverage.regressions_total
    assert isinstance(row["outcomes"], dict)
    assert row["outcomes"]["broke"] == 1
    assert row["top_kl"] is not None

    # B3: Prefs GET/PUT + SSR HTML injection
    token = "prefs-token"
    app = create_app(store=store, auth_token=token)
    client = TestClient(app)
    headers = {"X-DiffLens-Token": token}

    r_get = client.get("/api/prefs", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json() == {"theme": "system", "sidebar": "full"}

    r_put = client.put(
        "/api/prefs",
        headers=headers,
        json={"theme": "light", "sidebar": "hidden", "unknown_key": "ignored"},
    )
    assert r_put.status_code == 200
    assert r_put.json() == {"theme": "light", "sidebar": "hidden"}

    r_idx = client.get(f"/?token={token}")
    assert r_idx.status_code == 200
    assert 'data-theme="light"' in r_idx.text
    assert 'data-sidebar="hidden"' in r_idx.text

    # B2: Recent models joins run models + HF cache
    fake_hf = tmp_path / "hf_hub"
    snap = fake_hf / "models--org--tiny-lm" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hf))

    r_models = client.get("/api/models/recent", headers=headers)
    assert r_models.status_code == 200
    refs = {m["ref"]: m for m in r_models.json()["models"]}
    assert refs[str(ckpt_a)]["last_used"] == bundle.created_at
    assert str(ckpt_b) in refs
    # The cache has no `main`, so a plain name would download. The reference names the commit.
    assert "org/tiny-lm" not in refs
    assert refs["org/tiny-lm@abc123"]["source"] == "hf_cache"
    assert refs["org/tiny-lm@abc123"]["model_type"] == "llama"


# ---------------------------------------------------------------------------
# Model picker: what this machine knows about models
# ---------------------------------------------------------------------------


@pytest.fixture
def model_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, RunStore]:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    store = RunStore(home=tmp_path / "home")
    client = TestClient(create_app(store=store, auth_token="tok"), headers={"X-DiffLens-Token": "tok"})
    return client, store


def _cache_model(hub: Path, repo: str, weights: dict[str, int | None], config: dict[str, Any] | None = None) -> Path:
    """A repo in a Hugging Face cache. A weight file with the size None is a link to a file that is not there."""
    repo_dir = hub / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / ("c" * 40)
    snapshot.mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "blobs").mkdir()
    (repo_dir / "refs" / "main").write_text("c" * 40, encoding="utf-8")
    (snapshot / "config.json").write_text(
        json.dumps(config or {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}), encoding="utf-8"
    )
    for name, size in weights.items():
        blob = repo_dir / "blobs" / name
        if size is not None:
            blob.write_bytes(b"0" * size)
        (snapshot / name).symlink_to(blob)
    return snapshot


def test_model_list_says_what_is_on_disk(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    hub = tmp_path / "hub"
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    _cache_model(hub, "org/full", {shards[0]: 30, shards[1]: 12, "pytorch_model.bin": 99})
    _cache_model(hub, "org/half", {shards[0]: 30})
    indexed = _cache_model(hub, "org/indexed", {shards[0]: 30, shards[1]: None})
    index = {"weight_map": {"a": shards[0], "b": shards[1]}}
    (indexed / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _cache_model(hub, "org/config-only", {})
    _cache_model(hub, "org/vision", {"model.safetensors": 5}, {"model_type": "vit", "architectures": ["ViTModel"]})

    models = {m["ref"]: m for m in client.get("/api/models/recent").json()["models"]}
    # Only the weights that load count, so the size does not have the .bin copy.
    assert (models["org/full"]["state"], models["org/full"]["size_bytes"]) == ("ready", 42)
    assert (models["org/half"]["state"], models["org/half"]["size_bytes"]) == ("partial", 30)
    assert models["org/indexed"]["state"] == "partial"
    assert models["org/config-only"]["state"] == "no_weights"
    assert "org/vision" not in models


def test_model_list_has_each_model_once_and_finds_neighbors(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, store = model_client
    snapshot = _cache_model(tmp_path / "hub", "org/base", {"model.safetensors": 8})
    run_dir = tmp_path / "training"
    for name in ("checkpoint-500", "checkpoint-1000"):
        _write_fake_checkpoint(run_dir / name)
    adapter = run_dir / "adapter"
    adapter.mkdir()
    adapter_config = {"peft_type": "LORA", "r": 4, "base_model_name_or_path": "org/base"}
    (adapter / "adapter_config.json").write_text(json.dumps(adapter_config), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"0" * 7)
    (run_dir / "logs").mkdir()

    bundle = _make_rich_bundle("run_models")
    bundle.model_a = ModelRef(raw=str(snapshot), kind="local", path=str(snapshot))
    bundle.model_b = ModelRef(raw=str(run_dir / "checkpoint-500"), kind="local", path=str(run_dir / "checkpoint-500"))
    store.save_run(bundle)
    remote = _make_rich_bundle("run_remote")
    remote.model_a = ModelRef(raw="h100:runs/a", kind="ssh", host="h100", path="runs/a")
    remote.model_b = ModelRef(raw=str(tmp_path / "deleted"), kind="local", path=str(tmp_path / "deleted"))
    store.save_run(remote)

    models = {m["ref"]: m for m in client.get("/api/models/recent").json()["models"]}
    # The cache folder of the run has its Hugging Face name, which an adapter also uses for its base.
    assert set(models) == {
        "org/base",
        "h100:runs/a",
        str(run_dir / "checkpoint-500"),
        str(run_dir / "checkpoint-1000"),
        str(adapter),
    }
    assert models["org/base"]["path"] == str(snapshot.resolve())
    assert models["org/base"]["last_used"] == bundle.created_at
    assert models["h100:runs/a"]["state"] == "unknown"
    assert models[str(run_dir / "checkpoint-1000")]["last_used"] is None
    lora = models[str(adapter)]
    assert (lora["is_lora"], lora["base"], lora["rank"], lora["state"]) == (True, "org/base", 4, "ready")
    assert lora["size_bytes"] == 7


def test_model_list_skips_names_that_only_failed(model_client: tuple[TestClient, RunStore]) -> None:
    client, store = model_client
    for run_id, status, name in (("run_bad", "failed", "org/typo"), ("run_good", "completed", "org/worked")):
        bundle = _make_rich_bundle(run_id)
        bundle.status = status  # type: ignore[assignment]
        bundle.model_a = bundle.model_b = ModelRef(raw=name, kind="hf_hub", path=name)
        store.save_run(bundle)
    models = client.get("/api/models/recent").json()["models"]
    # It can also be a relative folder of a terminal, so the list does not say that it is not downloaded.
    assert [(m["ref"], m["state"]) for m in models] == [("org/worked", "unknown")]


def test_describe_model_for_each_kind_of_text(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    _cache_model(tmp_path / "hub", "org/base", {"model.safetensors": 8})
    ckpt = tmp_path / "ckpt"
    _write_fake_checkpoint(ckpt)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    unmerged = tmp_path / "unmerged"
    (unmerged / "pytorch_model_fsdp_0").mkdir(parents=True)
    (unmerged / "config.json").write_text("{}", encoding="utf-8")

    def describe(ref: str) -> dict[str, Any]:
        res = client.get("/api/models/describe", params={"ref": ref})
        assert res.status_code == 200, res.text
        return res.json()

    assert describe("org/base")["state"] == "ready"
    assert describe("org/base")["path"] == describe(f"{tmp_path}/hub/models--org--base/snapshots/{'c' * 40}")["path"]
    assert describe(f"org/base@{'c' * 40}")["state"] == "ready"
    assert describe("org/base@v2")["state"] == "not_downloaded"
    assert describe("org/other")["state"] == "not_downloaded"
    assert describe("ssh://h100/runs/a")["host"] == "h100"
    assert describe(str(ckpt))["state"] == "ready"
    assert describe(str(tmp_path))["state"] == "not_a_model"
    assert describe(str(tmp_path / "nope"))["state"] == "missing"
    assert describe(str(tmp_path / "notes.txt"))["state"] == "file"
    assert describe(str(tmp_path / ("x" * 500)))["state"] == "missing"
    assert describe("x" * 500)["state"] == "missing"
    assert describe("org/" + "x" * 500)["state"] == "not_downloaded"
    assert describe(str(unmerged))["state"] == "unknown"  # the setup check explains these
    (unmerged / "config.json").unlink()
    assert describe(str(unmerged))["state"] == "unknown"
    assert client.get("/api/models/describe", params={"ref": ""}).status_code == 422
    assert client.get("/api/models/describe", params={"ref": "org/base"}, headers={"X-DiffLens-Token": "x"}).status_code == 401


def test_browse_tells_an_empty_folder_from_a_missing_one(
    model_client: tuple[TestClient, RunStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import difflens.remote.ssh as ssh_mod

    client, _ = model_client
    _write_fake_checkpoint(tmp_path / "runs" / "ckpt")
    (tmp_path / "runs" / "empty").mkdir()

    def browse(path: Path) -> dict[str, Any]:
        return client.get("/api/hosts/local/browse", params={"path": str(path)}).json()

    listing = browse(tmp_path / "runs")
    entries = {e["name"]: e for e in listing["entries"]}
    assert (entries["ckpt"]["model_type"], entries["ckpt"]["state"]) == ("llama", "ready")
    assert not entries["empty"]["is_checkpoint"]
    assert browse(tmp_path / "runs" / "ckpt")["folder"]["state"] == "ready"
    assert browse(tmp_path / "runs" / "empty")["exists"] is True

    _write_fake_checkpoint(tmp_path / "broken" / "half-written")
    (tmp_path / "broken" / "half-written" / "config.json").write_text('{"model_type": ', encoding="utf-8")
    (tmp_path / "broken" / "app").mkdir()
    (tmp_path / "broken" / "app" / "config.json").write_text('{"port": 80}', encoding="utf-8")
    entries = {e["name"]: e for e in browse(tmp_path / "broken")["entries"]}
    assert (entries["half-written"]["is_checkpoint"], entries["half-written"]["state"]) == (True, "bad_config")
    assert not entries["app"]["is_checkpoint"]
    missing = browse(tmp_path / "nope" / "deeper")
    assert (missing["exists"], missing["nearest"]) == (False, str(tmp_path))
    assert browse(tmp_path / ("x" * 500) / "deeper")["nearest"] == str(tmp_path)

    if os.name == "posix" and os.geteuid() != 0:
        (tmp_path / "runs" / "empty").chmod(0)
        try:
            assert client.get("/api/hosts/local/browse", params={"path": str(tmp_path / "runs" / "empty")}).status_code == 403
        finally:
            (tmp_path / "runs" / "empty").chmod(0o755)

    def fail(host: str, path: str = "~") -> None:
        raise RuntimeError(f"Failed to browse '{host}:{path}': ssh: connection refused")

    monkeypatch.setattr(ssh_mod, "browse_remote_dir", fail)
    error = client.get("/api/hosts/h100/browse", params={"path": "/x"})
    assert (error.status_code, error.json()["detail"]) == (502, "ssh: connection refused")

    # The remote script gives the same answer for both, so the page must not claim either.
    monkeypatch.setattr(ssh_mod, "browse_remote_dir", lambda host, path="~": [])
    assert client.get("/api/hosts/h100/browse", params={"path": "/x"}).json()["exists"] is None


def test_describe_file_says_what_a_run_would_reject(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client

    def describe(kind: str, name: str, text: str | bytes | None = None) -> dict[str, Any]:
        path = tmp_path / name
        if text is not None:
            path.write_bytes(text if isinstance(text, bytes) else text.encode())
        res = client.get("/api/files/describe", params={"kind": kind, "path": str(path)})
        assert res.status_code == 200, res.text
        body = res.json()
        assert str(tmp_path) not in (body["problem"] or ""), "the page shows the text at the field, so it has no path"
        return body

    good = describe("suite", "good.jsonl", '{"id": "a", "prompt": "x", "checks": ["json"]}\n\n{"id": "b", "prompt": "y"}\n')
    assert (good["count"], good["note"], good["problem"]) == (2, None, None)
    assert describe("suite", "no-prompt.jsonl", '{"id": "a"}\n')["note"] == "1 without a prompt"
    assert "line 2" in describe("suite", "broken.jsonl", '{"id": "a", "prompt": "x"}\n{"id": \n')["problem"]
    assert describe("suite", "list.jsonl", "[1]\n")["problem"].startswith("Line 1")
    assert "nope" in describe("suite", "check.jsonl", '{"id": "a", "prompt": "x", "checks": ["nope"]}\n')["problem"]
    assert describe("suite", "row.json", '[{"prompt": "x"}]')["problem"].startswith("id: ")
    assert describe("suite", "plain.yaml", "sampling: {k: 1}\n")["note"] == "Uses the built-in prompts"
    assert (
        "gone.jsonl"
        in client.get(
            "/api/files/describe",
            params={"kind": "suite", "path": str(_write_text(tmp_path / "names.yaml", "suite: gone.jsonl\n"))},
        ).json()["problem"]
    )
    assert describe("suite", "empty.jsonl", "")["problem"] == "The file has no rows."
    assert describe("suite", "notes.txt", "x")["problem"].startswith("Unsupported suite file format")
    assert describe("suite", "bytes.jsonl", b"\xff\xfe\x00")["problem"] == "The file is not UTF-8 text."
    assert describe("suite", "missing.jsonl")["problem"] == "There is no file at this path."
    assert describe("suite", "x" * 500)["problem"]
    (tmp_path / "folder").mkdir()
    assert describe("suite", "folder")["problem"].startswith("This is a folder")

    results = describe("results", "eval.jsonl", '{"id": "a", "output": "x"}\n{"id": "b"}\n')
    assert (results["count"], results["note"], results["problem"]) == (2, "1 without an output", None)
    assert "line 1" in describe("results", "eval-broken.jsonl", "nope\n")["problem"]
    assert client.get("/api/files/describe", params={"kind": "other", "path": "x"}).status_code == 422
    assert (
        client.get("/api/files/describe", params={"kind": "suite", "path": "x"}, headers={"X-DiffLens-Token": "x"}).status_code
        == 401
    )


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_browse_lists_files_only_when_asked(model_client: tuple[TestClient, RunStore], tmp_path: Path) -> None:
    client, _ = model_client
    folder = tmp_path / "evals"
    (folder / "inner").mkdir(parents=True)
    for name in ("a.jsonl", "suite.yaml", "photo.png"):
        _write_text(folder / name, "{}")

    def names(**params: str) -> set[str]:
        listing = client.get("/api/hosts/local/browse", params={"path": str(folder), **params}).json()
        return {e["name"] for e in listing["entries"]}

    assert names() == {"inner"}
    assert names(files="results") == {"inner", "a.jsonl"}
    assert names(files="suite") == {"inner", "a.jsonl", "suite.yaml"}


# ---------------------------------------------------------------------------
# LLM-nativeness: run discovery, truthful errors, bounded output
# ---------------------------------------------------------------------------


ENVELOPE_KEYS = {"ok", "error_code", "message", "suggested_command", "next_actions", "remedies", "error"}


def _invoke_json(*args: str) -> tuple[int, dict[str, Any]]:
    res = runner.invoke(cli_app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def _assert_error(payload: dict[str, Any], code: str) -> None:
    assert ENVELOPE_KEYS <= set(payload)
    assert payload["ok"] is False
    assert payload["error_code"] == payload["error"]["error_code"] == code
    assert payload["message"] == payload["error"]["message"] != ""


@pytest.fixture
def cli_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunStore:
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    return RunStore(home=home)


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "difflens.preflight.detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Mock GPU", total_vram_gb=24.0, free_vram_gb=20.0, backend="cuda")],
    )


@pytest.mark.parametrize("command", [["list"], ["runs"], ["status"]])
def test_cli_run_discovery_commands(cli_store: RunStore, command: list[str]) -> None:
    code, empty = _invoke_json(*command)
    assert code == EXIT_OK
    assert empty["runs"] == [] and empty["next_actions"]

    old = _make_rich_bundle("run_old")
    old.created_at = "2026-01-01T00:00:00+00:00"
    new = _make_rich_bundle("run_new")
    new.created_at = "2026-01-02T00:00:00+00:00"
    new.coverage.regressions_total = 0
    cli_store.save_run(old)
    cli_store.save_run(new)

    code, data = _invoke_json(*command)
    assert code == EXIT_OK
    assert [r["run_id"] for r in data["runs"]] == ["run_new", "run_old"]
    assert set(data["runs"][0]) >= {
        "run_id", "status", "model_a", "model_b", "verdict", "outcomes", "regressions_total", "top_kl", "created_at",
    }  # fmt: skip
    assert data["runs"][1]["outcomes"]["broke"] == 1
    assert data["has_more"] is False
    # The newest run first, then the newest run that has regressions
    assert data["next_actions"] == ["difflens show run_new --json", "difflens show run_old --json"]

    plain = runner.invoke(cli_app, command)
    assert plain.exit_code == EXIT_OK
    assert "run_new" in plain.stdout and "run_old" in plain.stdout


def test_cli_list_limit_and_dead_worker(cli_store: RunStore) -> None:
    dead = _make_rich_bundle("run_dead")
    dead.status = "running"
    dead.worker_pid = 999999
    cli_store.save_run(dead)
    done = _make_rich_bundle("run_done")
    done.created_at = "2020-01-01T00:00:00+00:00"
    cli_store.save_run(done)

    code, data = _invoke_json("list", "--limit", "1")
    assert code == EXIT_OK
    assert [(r["run_id"], r["status"]) for r in data["runs"]] == [("run_dead", "failed")]
    assert data["has_more"] is True


def test_cli_bare_skill_prints_the_same_text_as_show() -> None:
    bare = runner.invoke(cli_app, ["skill"])
    assert bare.exit_code == EXIT_OK
    assert bare.stdout == runner.invoke(cli_app, ["skill", "show"]).stdout
    assert bare.stdout.startswith("---\nname: difflens")


def test_skill_commands_exist_in_the_cli() -> None:
    """Every command and flag that the skill shows must be real, so an agent can copy it."""
    from typer.main import get_command

    from difflens.skill import read_skill_text

    text = read_skill_text()
    assert len(text.splitlines()) < 100
    root = get_command(cli_app)
    lines = [ln for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL) for ln in block.splitlines() if ln.strip()]
    lines += re.findall(r"`(difflens [^`]+)`", text)
    assert len(lines) > 15
    for line in lines:
        program, command, *words = shlex.split(line)
        assert program == "difflens"
        flags = {opt for param in root.commands[command].params for opt in param.opts}  # type: ignore[attr-defined]
        assert {w for w in words if w.startswith("--")} <= flags, line


@pytest.mark.parametrize("args", [[], ["--port", "9001"]])
def test_cli_bare_command_in_a_pipe_prints_a_hint(tmp_path: Path, args: list[str]) -> None:
    """Without a terminal, no window and no server may start, because an agent would wait forever."""
    res = subprocess.run(
        [sys.executable, "-m", "difflens.cli", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "DIFFLENS_HOME": str(tmp_path)},
    )
    assert res.returncode == EXIT_OK, res.stderr
    for command in ("difflens list --json", "difflens skill", "difflens check", "difflens diff", "difflens serve --no-open"):
        assert command in res.stdout


@pytest.mark.parametrize(
    ("ref", "suggested"),
    [
        ("g1.b.t999", "difflens show run_nf g1.b.t1 --lens --json"),
        ("g1.a.t1", "difflens show run_nf g1.b.t1 --lens --json"),  # scores exist only for side b
        ("t1.b.t0", "difflens show run_nf t1 --json"),  # this prompt has no token scores
        ("g9.b.t0", None),
        ("g9", None),
        ("g1.t1", "difflens show run_nf g1.b.t1 --json"),
    ],
)
def test_cli_show_unknown_ref_fails(cli_store: RunStore, ref: str, suggested: str | None) -> None:
    cli_store.save_run(_make_rich_bundle("run_nf"))
    code, data = _invoke_json("show", "run_nf", ref, "--lens")
    assert code == EXIT_RUNTIME_ERROR
    _assert_error(data, "NOT_FOUND")
    assert data["available_prompt_ids"] == ["g1", "t1"]
    if ref != "t1.b.t0":
        assert data["available_token_refs"] == ["g1.b.t1", "g1.b.t0"]
    if suggested is not None:
        assert data["suggested_command"] == suggested
    # The suggested command must work
    assert runner.invoke(cli_app, shlex.split(data["suggested_command"])[1:]).exit_code == EXIT_OK

    plain = runner.invoke(cli_app, ["show", "run_nf", ref])
    assert plain.exit_code == EXIT_RUNTIME_ERROR
    assert "Try: difflens show run_nf" in plain.stderr


def test_cli_errors_share_one_envelope(cli_store: RunStore, tmp_path: Path) -> None:
    cli_store.save_run(_make_rich_bundle("run_env"))
    for args in (
        ["show", "nope"],
        ["status", "nope"],
        ["wait", "nope"],
        ["export", "nope"],
        ["annotate", "nope", "g1"],
        ["pin", "nope", "g1"],
    ):
        code, data = _invoke_json(*args)
        assert code == EXIT_RUNTIME_ERROR, args
        _assert_error(data, "RUN_NOT_FOUND")
        assert data["suggested_command"] == "difflens list --json"
        assert data["available_run_ids"] == ["run_env"]

    for args in (["annotate", "run_env", "g9"], ["pin", "run_env", "g9", "--suite", str(tmp_path / "s.jsonl")]):
        code, data = _invoke_json(*args)
        assert code == EXIT_RUNTIME_ERROR, args
        _assert_error(data, "NOT_FOUND")

    # Errors from the argument parser
    for args, suggested in (
        (["show"], "difflens list --json"),
        (["lst"], "difflens list --json"),
        (["check", "a"], "difflens check --help"),
        (["list", "--bogus"], "difflens list --help"),
        (["check", "a", "b", "--dtype", "int4"], "difflens check --help"),
        (["diff", "--results", "a.jsonl,b.jsonl"], "difflens diff --help"),
        (["diff"], "difflens diff --help"),
    ):
        code, data = _invoke_json(*args)
        assert code == EXIT_USAGE_ERROR, args
        _assert_error(data, "USAGE_ERROR")
        assert data["suggested_command"] == suggested

    # --lens and --snippet without a token ref
    for args in (["run_env", "--lens"], ["run_env", "g1", "--lens"]):
        code, data = _invoke_json("show", *args)
        assert code == EXIT_USAGE_ERROR
        _assert_error(data, "USAGE_ERROR")
        assert data["suggested_command"] == "difflens show run_env g1.b.t1 --lens --json"


def test_cli_wait_failed_run_keeps_remedies(cli_store: RunStore) -> None:
    failed = _make_rich_bundle("run_oom")
    failed.status = "failed"
    failed.error = StructuredError(
        error_code="OUT_OF_MEMORY",
        message="CUDA out of memory",
        remedies=[RemedyOption(flag="--sequential", preserves_measurement=True, note="One model at a time.")],
    )
    cli_store.save_run(failed)
    code, data = _invoke_json("wait", "run_oom")
    assert code == EXIT_INFRA_OR_PREFLIGHT
    _assert_error(data, "OUT_OF_MEMORY")
    assert data["remedies"][0]["flag"] == "--sequential"
    assert data["run_id"] == "run_oom" and data["status"] == "failed"


def test_cli_check_is_never_ok_and_unsafe(
    cli_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    ckpt = tmp_path / "ckpt"
    _write_fake_checkpoint(ckpt)

    # A Hub ID that does not exist looks like one that is not downloaded yet
    code, data = _invoke_json("check", "no-such-org/no-such-model", str(ckpt))
    assert code == EXIT_INFRA_OR_PREFLIGHT
    _assert_error(data, "PREFLIGHT_UNVERIFIED")
    assert "no-such-org/no-such-model" in data["message"]
    assert data["execution_plan"]["safe"] is False
    assert data["suggested_command"] == "hf download no-such-org/no-such-model config.json"

    code, data = _invoke_json("check", str(tmp_path / "missing"), str(ckpt))
    assert code == EXIT_INFRA_OR_PREFLIGHT
    _assert_error(data, "PREFLIGHT_FAILED")
    assert data["execution_plan"]["safe"] is False
    assert any(f["code"] == "CHECKPOINT_NOT_FOUND" for f in data["findings"])

    code, plan = _invoke_json("diff", "no-such-org/no-such-model", str(ckpt), "--plan")
    assert code == EXIT_INFRA_OR_PREFLIGHT
    assert plan["ok"] is False and plan["execution_plan"]["safe"] is False

    code, data = _invoke_json("check", str(ckpt), str(ckpt), "--dtype", "float32")
    assert code == EXIT_OK
    assert data["ok"] is True and data["execution_plan"]["safe"] is True
    assert data["execution_plan"]["dtype"] == "fp32"
    assert data["next_actions"] == [f"difflens diff {ckpt} {ckpt} --dtype fp32 --async --json"]


def _make_deep_internals(
    pairs: list[tuple[float, float]],
    *,
    summary: str,
    split: int,
) -> TokenInternals:
    n = len(pairs)
    totals = [0.1 * (i % 5) - 0.2 for i in range(n)]
    totals[-1] = -3.0
    return TokenInternals(
        token_ref="g1.b.t1",
        prompt_id="g1",
        side="b",
        token_pos=1,
        token_a_id=101,
        token_a_text='{"city":',
        token_b_id=202,
        token_b_text="Sure!",
        delta_logit_lens=[
            LayerLensPoint(
                layer=i,
                logit_a_token_a=1.0,
                logit_a_token_b=1.0 + ga,
                logit_b_token_a=1.0,
                logit_b_token_b=1.0 + gb,
                delta_logit_diff=round(gb - ga, 4),
                top_promoted_token="Sure!",
                top_demoted_token='{"city":',
            )
            for i, (ga, gb) in enumerate(pairs)
        ],
        inflection_layer=split,
        inflection_summary=summary,
        residual_shift=[LayerResidualPoint(layer=i, norm_a=1.0, norm_b=1.0, l2_delta=float(i)) for i in range(n)],
        block_dla=[
            LayerDLAPoint(layer=i, attn_delta_logit=0.0, mlp_delta_logit=t, total_delta_logit=t) for i, t in enumerate(totals)
        ],
        dla_summary=f"Peak: L{n - 1} MLP (16% of logit shift)",
        peak_layer_band=[n - 1],
    )


def test_cli_lens_json_is_bounded_and_full_is_complete(cli_store: RunStore) -> None:
    bundle = _make_rich_bundle("run_lens")
    # Real SmolLM2 g2.b.t0 shape: both lean to B through L19, A switches to its own token at L20, largest step at L21
    pairs = (
        [(3.0, 3.0 + 0.1 * i) for i in range(14)]
        + [(3.0, 5.8), (4.4, 7.3), (5.2, 8.9), (5.6, 9.4), (3.7, 10.2), (3.7, 9.2)]
        + [
            (-1.3, 8.8),
            (-5.7, 9.9),
            (-6.8, 9.2),
            (-5.8, 8.4),
            (-7.3, 9.2),
            (-7.2, 10.7),
            (-7.8, 11.5),
            (-4.6, 12.1),
            (-4.9, 11.1),
            (-2.1, 9.8),
        ]
    )
    bundle.prompts[0].internals = {
        "g1.b.t1": _make_deep_internals(pairs, summary="Flat L0-L20 -> Splits at L21 (+5.50 logit)", split=21)
    }
    bundle.prompts[0].lockstep_tokens[1].top_k_a = [
        TokenCandidate(token_id=i, token_text=f"tok{i}", prob=0.1 / (i + 1), rank=i + 1) for i in range(20)
    ]
    cli_store.save_run(bundle)

    res = runner.invoke(cli_app, ["show", "run_lens", "g1.b.t1", "--lens", "--json"])
    assert res.exit_code == EXIT_OK, res.output
    assert len(res.stdout) < 2600
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["evidence_type"] == "observational"
    assert data["token_a"] == {"token_id": 101, "untrusted_model_output": '{"city":'}
    assert data["token_b"] == {"token_id": 202, "untrusted_model_output": "Sure!"}
    assert len(data["top_k_a"]) == 5 and data["top_k_a"][0]["untrusted_model_output"] == "tok0"
    assert data["kl"] == 2.45
    # Old runs named the layer with the largest step (L21). The models actually split at L20.
    assert data["inflection_layer"] == 20
    assert data["largest_step_layer"] == 21
    assert data["inflection_summary"].startswith("Splits at L20 (gap +10.10 logit")
    assert "-3.00" in data["dla_summary"] and "against token_b" in data["dla_summary"]
    assert [c["layer"] for c in data["layer_checkpoints"]] == [0, 19, 20, 26, 29]
    assert all(x["total"] > 0 for x in data["layers_toward_token_b"]) and len(data["layers_toward_token_b"]) == 3
    assert all(x["total"] < 0 for x in data["layers_toward_token_a"]) and data["layers_toward_token_a"][0]["layer"] == 29
    assert not {"delta_logit_lens", "residual_shift", "block_dla"} & set(data)
    assert data["next_actions"][0] == "difflens show run_lens g1.b.t1 --lens --full --json"

    code, full = _invoke_json("show", "run_lens", "g1.b.t1", "--lens", "--full")
    assert code == EXIT_OK
    assert all(len(full[key]) == len(pairs) for key in ("delta_logit_lens", "residual_shift", "block_dla"))
    assert full["inflection_summary"] == data["inflection_summary"]

    # Clean late split vs same-side agreement vs near-tie noise
    for values, expected_layer, expected_text in (
        ([(1.0, 1.0), (1.0, 1.1), (1.0, 1.1), (-4.0, 5.0)], 3, "Splits at L3"),
        ([(-1.0, -1.0), (-1.0, -1.1), (-1.0, -1.1), (-1.0, -1.4)], None, "No split"),
        ([(0.0, 0.0), (0.0, 0.0), (-0.05, 0.05)], None, "No clear split"),
    ):
        bundle.prompts[0].internals = {
            "g1.b.t1": _make_deep_internals(values, summary="Flat L0-L2 -> Splits at L3 (+8.90 logit)", split=3)
        }
        cli_store.save_run(bundle)
        _, data = _invoke_json("show", "run_lens", "g1.b.t1", "--lens")
        assert data["inflection_layer"] == expected_layer
        assert expected_text in data["inflection_summary"]


def test_old_runs_get_the_same_inflection_as_new_runs() -> None:
    """Old runs (Gen 1 and Gen 2) upgrade to the exact same split layer and summary as the engine."""
    from difflens.checks import INFLECTION_RULE_VERSION, normalize_token_internals_inflection, summarize_inflection

    rng = random.Random(7)
    for _ in range(300):
        scale = rng.choice([0.1, 1.0, 20.0])
        pairs = [(rng.uniform(-scale, scale), rng.uniform(-scale, scale)) for _ in range(rng.randint(1, 12))]
        old_summary = rng.choice(
            [
                "Flat L0 -> Splits at L1 (+1.00 logit)",
                "Not flat L0-L1 (gap up to 1.00) -> Splits at L2 (gap +2.00 logit)",
                "No meaningful split: the largest gap is +0.20 logit at L0",
            ]
        )
        cached = _make_deep_internals(pairs, summary=old_summary, split=0)
        assert normalize_token_internals_inflection(cached) == summarize_inflection(cached.delta_logit_lens)

    # Current-version runs keep their stored summary untouched
    cached.inflection_rule_version = INFLECTION_RULE_VERSION
    cached.inflection_summary, cached.largest_step_layer = "Splits at L1 (gap +1.00 logit)", 1
    assert normalize_token_internals_inflection(cached)[2] == cached.inflection_summary


def test_cli_uncached_token_says_how_to_compute_layers(cli_store: RunStore) -> None:
    cli_store.save_run(_make_rich_bundle("run_unc"))
    code, data = _invoke_json("show", "run_unc", "g1.b.t0", "--lens")
    assert code == EXIT_OK
    assert data["internals_cached"] is False
    assert data["next_actions"][0] == "difflens show run_unc g1.b.t1 --lens --json"
    assert "--from-run run_unc --top-n-internals 20" in data["next_actions"][1]


def test_cli_from_run_keeps_model_paths_and_lora_base(
    cli_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat run from another directory must still find both checkpoints and the base of the LoRA."""
    base, lora = tmp_path / "base", tmp_path / "lora"
    _write_fake_checkpoint(base)
    lora.mkdir()
    # The adapter names no base model, so only the earlier run knows it.
    (lora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8")
    prev = _make_rich_bundle("run_prev")
    prev.model_a = ModelRef(raw="runs/base", kind="local", path=str(base))
    prev.model_b = ModelRef(raw="runs/lora", kind="local", path=str(lora), base_model=str(base), is_lora=True)
    prev.metadata["dtype"] = "fp32"
    cli_store.save_run(prev)

    import difflens.preflight as preflight_mod

    checked: list[tuple[ModelRef, ModelRef, str]] = []
    run_preflight = preflight_mod.run_preflight

    def spy(ref_a: ModelRef, ref_b: ModelRef, **kwargs: Any) -> Any:
        checked.append((ref_a, ref_b, kwargs["dtype"]))
        return run_preflight(ref_a, ref_b, **kwargs)

    monkeypatch.setattr(preflight_mod, "run_preflight", spy)
    _invoke_json("diff", "--from-run", "run_prev", "--plan")
    _invoke_json("diff", "--from-run", "run_prev", "--plan", "--dtype", "bf16")
    assert [dtype for *_, dtype in checked] == ["fp32", "bf16"]
    ref_a, ref_b, _ = checked[0]
    assert (ref_a.kind, ref_a.path, ref_a.base_model) == ("local", str(base), None)
    assert (ref_b.kind, ref_b.path, ref_b.base_model) == ("local", str(lora), str(base))


def test_cli_from_run_preserves_distinct_lora_bases_ssh_hub_revisions_and_explicit_base(
    cli_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--from-run keeps ModelRef fields directly: two LoRA bases, SSH refs, Hub revisions, and explicit --base."""
    import difflens.preflight as preflight_mod

    checked: list[tuple[ModelRef, ModelRef, str | None]] = []

    def spy_preflight(ref_a: ModelRef, ref_b: ModelRef, **kwargs: Any) -> PreflightReport:
        checked.append((ref_a, ref_b, kwargs.get("base_model")))
        return PreflightReport(
            ok=True,
            model_a=CheckpointInspectInfo(ref=ref_a, exists=True, format="hf_safetensors", fingerprint="fa"),
            model_b=CheckpointInspectInfo(ref=ref_b, exists=True, format="hf_safetensors", fingerprint="fb"),
            execution_plan=ExecutionPlan(strategy="dual", device="cuda:0", gpu_index=0, safe=True),
        )

    monkeypatch.setattr(preflight_mod, "run_preflight", spy_preflight)

    # 1. Two LoRAs with different bases (neither adapter_config names a base)
    base_a, base_b, base_override = tmp_path / "base_a", tmp_path / "base_b", tmp_path / "base_override"
    lora_a, lora_b = tmp_path / "lora_a", tmp_path / "lora_b"
    for d in (base_a, base_b, base_override):
        _write_fake_checkpoint(d)
    for d in (lora_a, lora_b):
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8")

    run_two_loras = _make_rich_bundle("run_two_loras")
    run_two_loras.model_a = ModelRef(raw="runs/lora_a", kind="local", path=str(lora_a), base_model=str(base_a), is_lora=True)
    run_two_loras.model_b = ModelRef(raw="runs/lora_b", kind="local", path=str(lora_b), base_model=str(base_b), is_lora=True)
    cli_store.save_run(run_two_loras)

    checked.clear()
    _invoke_json("diff", "--from-run", "run_two_loras", "--plan")
    [(ref_a, ref_b, base_kw)] = checked
    assert (ref_a.path, ref_a.base_model, ref_a.is_lora) == (str(lora_a), str(base_a), True)
    assert (ref_b.path, ref_b.base_model, ref_b.is_lora) == (str(lora_b), str(base_b), True)
    assert base_kw is None

    # Explicit --base overrides both inherited LoRA bases
    checked.clear()
    _invoke_json("diff", "--from-run", "run_two_loras", "--base", str(base_override), "--plan")
    [(ref_a, ref_b, base_kw)] = checked
    assert ref_a.base_model == str(base_override)
    assert ref_b.base_model == str(base_override)
    assert base_kw == str(base_override)

    # 2. SSH refs with distinct per-side bases and explicit --base override
    run_ssh = _make_rich_bundle("run_ssh_loras")
    run_ssh.model_a = ModelRef(
        raw="h100:runs/lora_a", kind="ssh", host="h100", path="runs/lora_a", base_model="h100:runs/base_a", is_lora=True
    )
    run_ssh.model_b = ModelRef(
        raw="h100:runs/lora_b", kind="ssh", host="h100", path="runs/lora_b", base_model="h100:runs/base_b", is_lora=True
    )
    cli_store.save_run(run_ssh)

    checked.clear()
    _invoke_json("diff", "--from-run", "run_ssh_loras", "--plan")
    [(ref_a, ref_b, base_kw)] = checked
    assert (ref_a.kind, ref_a.host, ref_a.path, ref_a.base_model, ref_a.is_lora) == (
        "ssh",
        "h100",
        "runs/lora_a",
        "h100:runs/base_a",
        True,
    )
    assert (ref_b.kind, ref_b.host, ref_b.path, ref_b.base_model, ref_b.is_lora) == (
        "ssh",
        "h100",
        "runs/lora_b",
        "h100:runs/base_b",
        True,
    )
    assert base_kw is None

    checked.clear()
    _invoke_json("diff", "--from-run", "run_ssh_loras", "--base", "h100:runs/new_base", "--plan")
    [(ref_a, ref_b, base_kw)] = checked
    assert ref_a.base_model == "h100:runs/new_base"
    assert ref_b.base_model == "h100:runs/new_base"
    assert base_kw == "h100:runs/new_base"

    # 3. Hub refs with revisions (even when raw omits @revision)
    run_hub = _make_rich_bundle("run_hub_rev")
    run_hub.model_a = ModelRef(raw="org/model", kind="hf_hub", path="org/model", revision="rev-a")
    run_hub.model_b = ModelRef(raw="org/model@rev-b", kind="hf_hub", path="org/model", revision="rev-b")
    cli_store.save_run(run_hub)

    checked.clear()
    _invoke_json("diff", "--from-run", "run_hub_rev", "--plan")
    [(ref_a, ref_b, base_kw)] = checked
    assert (ref_a.kind, ref_a.path, ref_a.revision) == ("hf_hub", "org/model", "rev-a")
    assert (ref_b.kind, ref_b.path, ref_b.revision) == ("hf_hub", "org/model", "rev-b")
    assert base_kw is None


def test_cli_sync_diff_reuses_a_finished_run(
    cli_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import difflens.engine.diff_engine as de_mod

    ckpt_a, ckpt_b = tmp_path / "ckpt_a", tmp_path / "ckpt_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)
    runs: list[str] = []

    class FakeEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_diff(self, *args: Any, run_id: str, **kwargs: Any) -> RunBundle:
            runs.append(run_id)
            return _make_rich_bundle(run_id)

        def unload(self) -> None:
            pass

    monkeypatch.setattr(de_mod, "DiffEngine", FakeEngine)
    cmd = ("diff", str(ckpt_a), str(ckpt_b))

    code, first = _invoke_json(*cmd)
    assert code == EXIT_OK
    assert first["ok"] is True and first["reused_cache"] is False
    code, second = _invoke_json(*cmd)
    assert code == EXIT_OK
    assert second["reused_cache"] is True and second["run_id"] == first["run_id"]
    assert len(runs) == 1

    # The plan and a background job find the same run
    _, plan = _invoke_json(*cmd, "--plan")
    assert plan["cached_run_id"] == first["run_id"]
    _, background = _invoke_json(*cmd, "--async")
    assert background["run_id"] == first["run_id"] and background["reused_cache"] is True

    # --force, other settings, and other weights each start a new run
    assert _invoke_json(*cmd, "--force")[1]["reused_cache"] is False
    assert _invoke_json(*cmd, "--max-tokens", "9")[1]["reused_cache"] is False
    (ckpt_b / "generation_config.json").write_text("{}", encoding="utf-8")
    assert _invoke_json(*cmd)[1]["reused_cache"] is False
    assert len(runs) == 4


def test_cli_sync_diff_frees_the_gpu_lease_when_the_engine_does_not_start(
    cli_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import difflens.engine.diff_engine as de_mod

    ckpt = tmp_path / "ckpt"
    _write_fake_checkpoint(ckpt)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(de_mod, "DiffEngine", broken)
    code, data = _invoke_json("diff", str(ckpt), str(ckpt))
    assert code == EXIT_INFRA_OR_PREFLIGHT
    _assert_error(data, "OUT_OF_MEMORY")
    assert data["remedies"][0]["preserves_measurement"] is True
    assert data["suggested_command"] == f"difflens diff {ckpt} {ckpt} --sequential --json"
    assert not list((cli_store.home / "leases").glob("*.lock"))


@pytest.mark.parametrize("args", [["show", "run_nt", "g1.b.t1", "--snippet"], ["show", "../bad", "--json"], ["list", "--json"]])
def test_cli_read_commands_do_not_import_torch(cli_store: RunStore, args: list[str]) -> None:
    """In some agent sandboxes `import torch` aborts the process, so commands that only read must not need it."""
    cli_store.save_run(_make_rich_bundle("run_nt"))
    script = (
        "import sys; sys.modules['torch'] = None\n"
        "from difflens.cli import app\n"
        "try: app(sys.argv[1:])\n"
        "except SystemExit as exc: print('EXIT', exc.code)\n"
    )
    res = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert f"EXIT {EXIT_RUNTIME_ERROR if '../bad' in args else EXIT_OK}" in res.stdout
    assert "Traceback" not in res.stderr


# ---------------------------------------------------------------------------
# API: bad input, changed checkpoints, engine cleanup
# ---------------------------------------------------------------------------


@pytest.fixture
def api_store(tmp_path: Path) -> RunStore:
    return RunStore(home=tmp_path / "api_home")


@pytest.fixture
def api_client(api_store: RunStore) -> TestClient:
    client = TestClient(create_app(store=api_store, auth_token="tok"), raise_server_exceptions=False)
    client.headers["X-DiffLens-Token"] = "tok"
    return client


def test_api_bad_input_returns_4xx(
    api_store: RunStore, api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-13: each of these requests returned a plain 500."""
    api_store.save_run(_make_rich_bundle("run_bad"))
    pa, pb = _write_results_pair(tmp_path)

    # Pin into a folder that does not exist yet, and into `~`
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.chdir(tmp_path)
    for suite_path in (str(tmp_path / "new" / "folder" / "suite.yaml"), "~/pins/suite.jsonl"):
        res = api_client.post("/api/runs/run_bad/pin", json={"prompt_id": "g1", "suite_path": suite_path})
        assert res.status_code == 200, res.text
        assert Path(res.json()["suite_path"]).is_file()
    assert (tmp_path / "user" / "pins" / "suite.jsonl").is_file()
    assert not (tmp_path / "~").exists()

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("suite: [unclosed", encoding="utf-8")
    bad_rows = tmp_path / "rows.jsonl"
    bad_rows.write_text('["not", "an", "object"]\n', encoding="utf-8")
    bad_json = tmp_path / "suite.json"
    bad_json.write_text("5", encoding="utf-8")
    half_emoji = tmp_path / "emoji.jsonl"
    half_emoji.write_text('{"id": "g1", "prompt": "Return JSON", "output": "\\ud83d"}\n', encoding="utf-8")

    results = {"results_a_path": str(pa), "results_b_path": str(pb)}
    models = {"model_a": "/tmp/a", "model_b": "/tmp/b"}
    for path, body, expected in (
        ("/api/runs/run_bad/pin", {"prompt_id": "g1", "suite_path": str(bad_yaml)}, 400),
        ("/api/runs/run_bad/pin", {"prompt_id": "g1", "suite_path": str(tmp_path)}, 400),
        ("/api/runs/run_bad/pin", {"prompt_id": "\ud83d"}, 404),
        ("/api/runs/results-diff", {**results, "results_b_path": str(tmp_path)}, 400),
        ("/api/runs/results-diff", {**results, "results_b_path": str(tmp_path / "none.jsonl")}, 404),
        ("/api/runs/results-diff", {**results, "run_id": "../x"}, 400),
        ("/api/runs/results-diff", {**results, "run_id": "x" * 300}, 422),
        ("/api/runs/results-diff", {**results, "results_b_path": str(half_emoji)}, 400),
        ("/api/runs/results-diff", {**results, "suite_path": str(bad_rows)}, 400),
        ("/api/runs/results-diff", {**results, "suite_path": str(bad_yaml)}, 400),
        ("/api/runs/diff", {**models, "suite": str(bad_rows)}, 400),
        ("/api/runs/diff", {**models, "suite": str(bad_json)}, 400),
        ("/api/runs/diff", {**models, "suite": "\ud83d.jsonl"}, 400),
    ):
        # `json.dumps` escapes the half emoji, as a browser does
        res = api_client.post(path, content=json.dumps(body), headers={"Content-Type": "application/json"})
        assert res.status_code == expected, (body, res.text)
        assert res.json()["detail"]
    assert api_client.get("/api/runs/run_bad/tokens/g1.b.t99/snippet").status_code == 400
    assert [r["run_id"] for r in api_store.list_run_summaries()] == ["run_bad"]


class _StubEngine:
    """Stands in for DiffEngine. `failure` is raised by the next use."""

    failure: Exception | None = None
    before_return: Any = None
    models: list[weakref.ref[Any]] = []
    alive_at_unload: list[bool] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def compute_internals_for_prompt(self, prompt_result: Any, token_pos: int, side: str = "b") -> TokenInternals:
        model = type("Model", (), {})()  # a local variable, as in the real engine
        _StubEngine.models.append(weakref.ref(model))
        if _StubEngine.failure is not None:
            raise _StubEngine.failure
        if _StubEngine.before_return is not None:
            _StubEngine.before_return()
        return TokenInternals(
            token_ref=f"{prompt_result.prompt_id}.{side}.t{token_pos}", prompt_id=prompt_result.prompt_id, token_pos=token_pos,
            token_a_id=1, token_a_text="a", token_b_id=2, token_b_text="b",
        )  # fmt: skip

    def rebranch(self, *args: Any, **kwargs: Any) -> RebranchResult:
        raise _StubEngine.failure or AssertionError("not expected")

    def unload(self) -> None:
        _StubEngine.alive_at_unload.append(any(ref() is not None for ref in _StubEngine.models))


@pytest.fixture
def live_run(api_store: RunStore, fake_gpu: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Saves the run `run_live` with preflight data. Returns the folder of its Model B."""
    from difflens.preflight import run_preflight

    ckpt_a, ckpt_b = tmp_path / "live_a", tmp_path / "live_b"
    _write_fake_checkpoint(ckpt_a)
    _write_fake_checkpoint(ckpt_b)
    bundle = _make_rich_bundle("run_live")
    bundle.model_a = ModelRef(raw=str(ckpt_a), kind="local", path=str(ckpt_a))
    bundle.model_b = ModelRef(raw=str(ckpt_b), kind="local", path=str(ckpt_b))
    bundle.preflight = run_preflight(bundle.model_a, bundle.model_b)
    api_store.save_run(bundle)
    monkeypatch.setattr("difflens.engine.diff_engine.DiffEngine", _StubEngine)
    for name, value in (("failure", None), ("before_return", None), ("models", []), ("alive_at_unload", [])):
        monkeypatch.setattr(_StubEngine, name, value)
    return ckpt_b


INTERNALS_URL = "/api/runs/run_live/tokens/g1.b.t0/internals"


def _leases(store: RunStore) -> list[Path]:
    return list((store.home / "leases").glob("*.lock"))


def test_api_live_work_refuses_changed_checkpoints(api_store: RunStore, api_client: TestClient, live_run: Path) -> None:
    """P0-3: layers from new weights must never be saved beside the tokens of an old run."""
    (live_run / "generation_config.json").write_text("{}", encoding="utf-8")
    for res in (
        api_client.get(INTERNALS_URL),
        api_client.post("/api/runs/run_live/tokens/g1.b.t0/rebranch", json={"forced_token_id": 5}),
    ):
        assert res.status_code == 409, res.text
        assert res.json()["detail"]["error_code"] == "CHECKPOINT_CHANGED"
        assert "Model B" in res.json()["detail"]["message"]
    assert _StubEngine.models == [] and _leases(api_store) == []


def test_api_live_work_refuses_checkpoints_that_change_while_loading(
    api_store: RunStore, api_client: TestClient, live_run: Path
) -> None:
    _StubEngine.before_return = lambda: (live_run / "generation_config.json").write_text("{}", encoding="utf-8")
    res = api_client.get(INTERNALS_URL)
    assert res.status_code == 409, res.text
    assert "g1.b.t0" not in api_store.load_run("run_live").prompts[0].internals
    assert _leases(api_store) == []


@pytest.mark.parametrize(
    ("failure", "expected"),
    [(RuntimeError("CUDA out of memory"), 503), (RuntimeError("broken kernel"), 500), (ValueError("bad config"), 400)],
)
def test_api_engine_failure_frees_models_and_lease(
    api_store: RunStore, api_client: TestClient, live_run: Path, failure: Exception, expected: int
) -> None:
    """P0-4: the traceback must not keep the models alive while the engine unloads."""
    _StubEngine.failure = failure
    res = api_client.get(INTERNALS_URL)
    assert res.status_code == expected, res.text
    assert _StubEngine.alive_at_unload == [False]
    assert _leases(api_store) == []
    assert api_client.app.state.active_engine is None  # type: ignore[attr-defined]

    # The next request starts again with a new engine
    _StubEngine.failure = None
    assert api_client.get(INTERNALS_URL).status_code == 200
    assert len(_leases(api_store)) == 1

    # Bad input does not unload an engine that works
    _StubEngine.failure = ValueError("bad token")
    assert api_client.post("/api/runs/run_live/tokens/g1.b.t0/rebranch", json={"forced_token_id": 5}).status_code == 400
    assert api_client.app.state.active_engine is not None  # type: ignore[attr-defined]
    assert api_client.post("/api/worker/unload").json() == {"unloaded": True}
    assert _leases(api_store) == []


def test_delete_run_refuses_a_live_run(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "home")
    client = TestClient(create_app(store=store, auth_token="t"))
    headers = {"X-DiffLens-Token": "t"}
    ref = {"model_a": parse_model_ref("/a"), "model_b": parse_model_ref("/b")}
    store.save_run(RunBundle(run_id="run_done", fingerprint="f1", status="completed", **ref))
    # The process of this test is alive, so the run counts as live.
    store.save_run(RunBundle(run_id="run_live", fingerprint="f2", status="running", worker_pid=os.getpid(), **ref))

    assert client.delete("/api/runs/run_done").status_code == 401
    refused = client.delete("/api/runs/run_live", headers=headers)
    assert refused.status_code == 409
    assert "Cancel it first" in refused.json()["detail"]

    assert client.delete("/api/runs/run_done", headers=headers).json() == {"run_id": "run_done", "deleted": True}
    assert not store.run_dir("run_done").exists()
    assert [row["run_id"] for row in client.get("/api/runs", headers=headers).json()["runs"]] == ["run_live"]
    assert client.delete("/api/runs/run_done", headers=headers).status_code == 404
