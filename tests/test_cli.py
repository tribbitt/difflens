"""Tests for the command line and the bundled SKILL.md."""

from __future__ import annotations

import json
import os
import random
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from support import make_rich_bundle, write_fake_checkpoint, write_results_pair
from typer.testing import CliRunner

from difflens import (
    EXIT_INFRA_OR_PREFLIGHT,
    EXIT_OK,
    EXIT_REGRESSION_BREACH,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
)
from difflens.api import create_app
from difflens.cli import app as cli_app
from difflens.schemas import (
    CheckpointInspectInfo,
    CheckSpec,
    ExecutionPlan,
    GpuInfo,
    LayerDLAPoint,
    LayerLensPoint,
    LayerResidualPoint,
    ModelRef,
    PreflightReport,
    PromptItem,
    RemedyOption,
    RunBundle,
    RunProgress,
    StructuredError,
    ThresholdConfig,
    TokenCandidate,
    TokenInternals,
)
from difflens.storage import RunStore

runner = CliRunner()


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
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)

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
    pa, pb = write_results_pair(tmp_path, with_regression=True, huge_text=True)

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
    pa_ok, pb_ok = write_results_pair(clean_dir, with_regression=False)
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
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)

    # Seed a results-diff run with 1 regression out of 6 prompts
    pa, pb = write_results_pair(tmp_path, with_regression=True)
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
    queued_bundle = make_rich_bundle("run_async01")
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
    done_bundle = make_rich_bundle("run_async01")
    store.save_run(done_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: done_bundle)
    res_wt = runner.invoke(cli_app, ["wait", "run_async01", "--timeout", "5", "--json"])
    assert res_wt.exit_code == EXIT_OK, res_wt.stdout
    assert json.loads(res_wt.stdout)["status"] == "completed"


def test_cli_show_lens_snippet_annotate_pin_export_doctor_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = make_rich_bundle("run_cli01")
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


def test_cli_show_rich_markup_escaping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Untrusted model/prompt text containing [/INST] and [red] never raises MarkupError."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = make_rich_bundle("run_markup01")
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
    """Show --full --json and show <token_ref> --lens --json wrap all untrusted strings."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = make_rich_bundle("run_wrap01")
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
    """--fail-on-regression honors thresholds.max_guard_regressions and non_finite_prompts."""
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    pa, pb = write_results_pair(tmp_path, with_regression=True)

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
    """--json emits StructuredError JSON on missing suite / OOM / LeaseConflictError."""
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
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)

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
    """Wait --fail-on-regression exits 10 on breach, 11 on infra error, 1 on runtime error."""
    import difflens.jobs as jobs_mod

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)

    # 1) Regression breach with --fail-on-regression -> exit 10
    reg_bundle = make_rich_bundle("run_wait_reg")
    reg_bundle.thresholds = ThresholdConfig(max_guard_regressions=0)
    store.save_run(reg_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: reg_bundle)
    r_reg = runner.invoke(cli_app, ["wait", "run_wait_reg", "--fail-on-regression", "--json"])
    assert r_reg.exit_code == EXIT_REGRESSION_BREACH

    # 2) Within max_guard_regressions -> exit 0
    ok_bundle = make_rich_bundle("run_wait_ok")
    ok_bundle.thresholds = ThresholdConfig(max_guard_regressions=5)
    store.save_run(ok_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: ok_bundle)
    r_ok = runner.invoke(cli_app, ["wait", "run_wait_ok", "--fail-on-regression", "--json"])
    assert r_ok.exit_code == EXIT_OK

    # 3) Non-finite logits with --fail-on-regression -> exit 10 even if guard_regressions == 0
    nf_bundle = make_rich_bundle("run_wait_nf")
    nf_bundle.coverage.guard_regressions = 0
    nf_bundle.coverage.non_finite_prompts = 1
    store.save_run(nf_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: nf_bundle)
    r_nf = runner.invoke(cli_app, ["wait", "run_wait_nf", "--fail-on-regression", "--json"])
    assert r_nf.exit_code == EXIT_REGRESSION_BREACH

    # A prompt that could not run -> exit 10 too, and the summary names it
    fp_bundle = make_rich_bundle("run_wait_fp")
    fp_bundle.coverage.guard_regressions = 0
    fp_bundle.coverage.failed_prompts = 1
    fp_bundle.prompts[1].error = "TemplateError: system role is not supported"
    store.save_run(fp_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: fp_bundle)
    r_fp = runner.invoke(cli_app, ["wait", "run_wait_fp", "--fail-on-regression", "--json"])
    assert r_fp.exit_code == EXIT_REGRESSION_BREACH
    assert json.loads(r_fp.stdout)["failed_prompts"] == {"t1": "TemplateError: system role is not supported"}

    # 4) Failed run with preflight/VRAM/lease/SSH error -> exit 11
    infra_bundle = make_rich_bundle("run_wait_infra")
    infra_bundle.status = "failed"
    infra_bundle.error = StructuredError(error_code="VRAM_EXCEEDED", message="Not enough VRAM")
    store.save_run(infra_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: infra_bundle)
    r_infra = runner.invoke(cli_app, ["wait", "run_wait_infra", "--json"])
    assert r_infra.exit_code == EXIT_INFRA_OR_PREFLIGHT

    # 5) Failed run with generic runtime error -> exit 1
    rt_bundle = make_rich_bundle("run_wait_rt")
    rt_bundle.status = "failed"
    rt_bundle.error = StructuredError(error_code="JOB_EXECUTION_ERROR", message="Boom")
    store.save_run(rt_bundle)
    monkeypatch.setattr(jobs_mod, "wait_for_job", lambda rid, timeout_sec=300.0, store=None: rt_bundle)
    r_rt = runner.invoke(cli_app, ["wait", "run_wait_rt", "--json"])
    assert r_rt.exit_code == EXIT_RUNTIME_ERROR


def test_cli_force_yaml_sampling_preflight_plan_lease_and_remote_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--force, fp_a/fp_b, YAML sampling, plan resolution, lease, remote restore."""
    import difflens.jobs as jobs_mod
    import difflens.preflight as preflight_mod
    from difflens.remote.leases import acquire_lease, release_lease

    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)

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
    queued_bundle = make_rich_bundle("run_async_force")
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
        b = make_rich_bundle("wrong_remote_id")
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
    """Pin and --from-run rebuild prompts from original_prompt preserving checks & messages."""
    home = tmp_path / "home"
    monkeypatch.setenv("DIFFLENS_HOME", str(home))
    store = RunStore(home=home)
    bundle = make_rich_bundle("run_orig01")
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


ENVELOPE_KEYS = {"ok", "error_code", "message", "suggested_command", "next_actions", "remedies", "error"}


def _invoke_json(*args: str) -> tuple[int, dict[str, Any]]:
    res = runner.invoke(cli_app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def _assert_error(payload: dict[str, Any], code: str) -> None:
    assert ENVELOPE_KEYS <= set(payload)
    assert payload["ok"] is False
    assert payload["error_code"] == payload["error"]["error_code"] == code
    assert payload["message"] == payload["error"]["message"] != ""


@pytest.mark.parametrize("command", [["list"], ["runs"], ["status"]])
def test_cli_run_discovery_commands(cli_store: RunStore, command: list[str]) -> None:
    code, empty = _invoke_json(*command)
    assert code == EXIT_OK
    assert empty["runs"] == [] and empty["next_actions"]

    old = make_rich_bundle("run_old")
    old.created_at = "2026-01-01T00:00:00+00:00"
    new = make_rich_bundle("run_new")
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
    dead = make_rich_bundle("run_dead")
    dead.status = "running"
    dead.worker_pid = 999999
    cli_store.save_run(dead)
    done = make_rich_bundle("run_done")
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
    assert len(text.splitlines()) < 130
    root = get_command(cli_app)
    lines = [ln for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL) for ln in block.splitlines() if ln.strip()]
    lines += re.findall(r"`(difflens [^`]+)`", text)
    assert len(lines) > 15
    for line in lines:
        program, command, *words = shlex.split(line)
        assert program == "difflens"
        known = root.commands[command]  # type: ignore[attr-defined]
        if words and words[0] in getattr(known, "commands", {}):
            known = known.commands[words.pop(0)]
        flags = {opt for param in known.params for opt in param.opts}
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
    cli_store.save_run(make_rich_bundle("run_nf"))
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
    cli_store.save_run(make_rich_bundle("run_env"))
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
    failed = make_rich_bundle("run_oom")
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
    write_fake_checkpoint(ckpt)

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
    bundle = make_rich_bundle("run_lens")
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
    cli_store.save_run(make_rich_bundle("run_unc"))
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
    write_fake_checkpoint(base)
    lora.mkdir()
    # The adapter names no base model, so only the earlier run knows it.
    (lora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8")
    prev = make_rich_bundle("run_prev")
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
        write_fake_checkpoint(d)
    for d in (lora_a, lora_b):
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8")

    run_two_loras = make_rich_bundle("run_two_loras")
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
    run_ssh = make_rich_bundle("run_ssh_loras")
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
    run_hub = make_rich_bundle("run_hub_rev")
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
    write_fake_checkpoint(ckpt_a)
    write_fake_checkpoint(ckpt_b)
    runs: list[str] = []

    class FakeEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_diff(self, *args: Any, run_id: str, **kwargs: Any) -> RunBundle:
            runs.append(run_id)
            return make_rich_bundle(run_id)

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
    write_fake_checkpoint(ckpt)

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
    cli_store.save_run(make_rich_bundle("run_nt"))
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
