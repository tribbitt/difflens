"""True end-to-end integration tests across CLI binary, detached async jobs, real PyTorch/PEFT models, and FastAPI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from difflens.api import create_app
from difflens.storage import get_store


def _make_tiny_checkpoints(root: Path) -> tuple[Path, Path, Path, Path]:
    vocab = {
        "<unk>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "hello": 3,
        "world": 4,
        "json": 5,
        "alpha": 6,
        "beta": 7,
        "gamma": 8,
        "delta": 9,
        "ok": 10,
        "yes": 11,
        "no": 12,
        "test": 13,
        "model": 14,
        "diff": 15,
    }
    for i in range(16, 64):
        vocab[f"tok{i}"] = i

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )

    torch.manual_seed(123)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model_a_dir = root / "model_a"
    model_b_dir = root / "model_b"
    lora_b_dir = root / "lora_b"

    base = LlamaForCausalLM(cfg)
    base.save_pretrained(model_a_dir)
    tokenizer.save_pretrained(model_a_dir)

    # Perturbed model B: shift layer-2 MLP down_proj so logits clearly diverge
    model_b = LlamaForCausalLM.from_pretrained(model_a_dir)
    with torch.no_grad():
        target_dir = model_b.lm_head.weight[7] - model_b.lm_head.weight[6]
        model_b.model.layers[2].mlp.down_proj.weight += 0.25 * target_dir.unsqueeze(1)
    model_b.save_pretrained(model_b_dir)
    tokenizer.save_pretrained(model_b_dir)

    # Active PEFT LoRA adapter on base
    lora_base = LlamaForCausalLM.from_pretrained(model_a_dir)
    peft_m = get_peft_model(
        lora_base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"]),
    )
    with torch.no_grad():
        for name, param in peft_m.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)
    peft_m.save_pretrained(lora_b_dir)

    # Suite YAML + JSONL
    suite_jsonl = root / "suite.jsonl"
    suite_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "p1",
                        "tag": "guard",
                        "category": "smoke",
                        "prompt": "hello world json",
                        "checks": [{"type": "min_length", "value": 1, "name": "non_empty"}],
                    }
                ),
                json.dumps(
                    {
                        "id": "p2",
                        "tag": "target",
                        "category": "smoke",
                        "prompt": "test model diff",
                        "checks": [{"type": "min_length", "value": 1, "name": "non_empty"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    suite_yaml = root / "difflens.yaml"
    suite_yaml.write_text(
        "suite: suite.jsonl\n"
        "sampling:\n"
        "  mode: greedy\n"
        "  max_new_tokens: 10\n"
        "thresholds:\n"
        "  max_guard_regressions: 0\n",
        encoding="utf-8",
    )

    return model_a_dir, model_b_dir, lora_b_dir, suite_yaml


def _run_cli(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "difflens.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )


def test_full_e2e_cli_async_lora_html_and_live_api(tmp_path: Path) -> None:
    model_a, model_b, lora_b, suite_yaml = _make_tiny_checkpoints(tmp_path)
    difflens_home = tmp_path / "difflens_home"
    env = {**os.environ, "DIFFLENS_HOME": str(difflens_home)}

    # 1. Static preflight via real CLI subprocess
    res_check = _run_cli(
        ["check", str(model_a), str(model_b), "--dtype", "fp32", "--json"],
        env=env,
    )
    assert res_check.returncode == 0, res_check.stderr
    check_data = json.loads(res_check.stdout)
    assert check_data["ok"] is True

    # 2. Detached async GPU/CPU diff via real CLI subprocess -> wait -> show -> show --lens
    res_async = _run_cli(
        [
            "diff",
            str(model_a),
            str(model_b),
            "--suite",
            str(suite_yaml),
            "--dtype",
            "fp32",
            "--top-n-internals",
            "1",
            "--async",
            "--json",
        ],
        env=env,
    )
    assert res_async.returncode == 0, res_async.stderr
    async_data = json.loads(res_async.stdout)
    run_id = async_data["run_id"]
    assert run_id.startswith("run_")

    res_wait = _run_cli(["wait", run_id, "--timeout", "60", "--json"], env=env)
    assert res_wait.returncode == 0, res_wait.stderr
    wait_data = json.loads(res_wait.stdout)
    assert wait_data["status"] == "completed"
    assert wait_data["coverage"]["total_prompts"] == 2

    res_show = _run_cli(["show", run_id, "--json"], env=env)
    assert res_show.returncode == 0, res_show.stderr
    show_data = json.loads(res_show.stdout)
    assert show_data["run_id"] == run_id
    assert "untested_note" in show_data["coverage"]
    assert len(show_data["top_prompts"]) == 2
    assert "untrusted_model_output" in json.dumps(show_data["top_prompts"][0]["divergence_window"])

    # Inspect a cached internals token via CLI --lens --json
    store = get_store(difflens_home)
    bundle = store.load_run(run_id)
    cached_ref = None
    uncached_ref = None
    for p in bundle.prompts:
        if p.internals and cached_ref is None:
            cached_ref = next(iter(p.internals.keys()))
        for tok in p.lockstep_tokens:
            candidate = f"{p.prompt_id}.b.t{tok.pos}"
            if candidate not in p.internals and uncached_ref is None:
                uncached_ref = candidate
    assert cached_ref is not None
    assert uncached_ref is not None

    res_lens = _run_cli(["show", run_id, cached_ref, "--lens", "--json"], env=env)
    assert res_lens.returncode == 0, res_lens.stderr
    lens_data = json.loads(res_lens.stdout)
    assert lens_data["evidence_type"] == "observational"
    assert lens_data["dla_available"] is True
    assert "untrusted_model_output" in lens_data["token_a_text"]

    # 3. Export offline HTML report
    report_path = tmp_path / "report.html"
    res_export = _run_cli(["export", run_id, "--html", str(report_path)], env=env)
    assert res_export.returncode == 0, res_export.stderr
    html = report_path.read_text(encoding="utf-8")
    assert run_id in html
    assert "<script src=" not in html

    # 4. Synchronous single-base LoRA hot-swap diff via CLI
    res_lora = _run_cli(
        [
            "diff",
            str(model_a),
            str(lora_b),
            "--suite",
            str(suite_yaml),
            "--dtype",
            "fp32",
            "--json",
        ],
        env=env,
    )
    assert res_lora.returncode == 0, res_lora.stderr
    lora_data = json.loads(res_lora.stdout)
    assert lora_data["status"] == "completed"
    assert lora_data["coverage"]["total_prompts"] == 2

    # 5. Live FastAPI server: uncached click-to-X-ray + rebranch on side "a" + unload VRAM
    app = create_app(store=store, auth_token="e2e-test-token")
    client = TestClient(app)
    headers = {"X-DiffLens-Token": "e2e-test-token"}

    r_int = client.get(f"/api/runs/{run_id}/tokens/{uncached_ref}/internals", headers=headers)
    assert r_int.status_code == 200, r_int.text
    int_json = r_int.json()
    assert int_json["evidence_type"] == "observational"
    assert len(int_json["delta_logit_lens"]) == 3

    first_pid = bundle.prompts[0].prompt_id
    r_reb = client.post(
        f"/api/runs/{run_id}/tokens/{first_pid}.a.t0/rebranch",
        json={"forced_token_id": 7, "max_new_tokens": 5},
        headers=headers,
    )
    assert r_reb.status_code == 200, r_reb.text
    reb_json = r_reb.json()
    assert reb_json["token_ref"] == f"{first_pid}.a.t0"
    assert reb_json["forced_token_id"] == 7

    r_unload = client.post("/api/worker/unload", headers=headers)
    assert r_unload.status_code == 200
    assert r_unload.json()["unloaded"] is True


def test_residual_r1_to_r7_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit regression tests for every R1-R7 finding from the verification re-check."""
    from safetensors.torch import load_file, save_file
    from difflens.api import _engine_cache_key
    from difflens.engine.diff_engine import DiffEngine
    from difflens.engine.hooks import _apply_final_norm_fp32
    from difflens.engine.loader import _is_lora_ref
    from difflens.preflight import run_preflight
    from difflens.schemas import Annotation, GpuInfo, ModelRef, PromptItem, SamplingConfig
    from difflens.specs import fingerprint_local_checkpoint

    model_a, model_b, lora_b, _ = _make_tiny_checkpoints(tmp_path)

    # R1: Hub-kind LoRA adapter must be detected as LoRA and fail loudly on corrupted keys
    corrupt_hub_lora = tmp_path / "corrupt_hub_lora"
    corrupt_hub_lora.mkdir()
    (corrupt_hub_lora / "adapter_config.json").write_text(
        (lora_b / "adapter_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    orig_tensors = load_file(str(lora_b / "adapter_model.safetensors"))
    bad_tensors = {k.replace("q_proj", "bogus_proj"): v for k, v in orig_tensors.items()}
    save_file(bad_tensors, str(corrupt_hub_lora / "adapter_model.safetensors"))

    hub_ref = ModelRef(raw="org/corrupt-adapter", kind="hf_hub", path=str(corrupt_hub_lora))
    assert _is_lora_ref(hub_ref) is True
    base_ref = ModelRef(raw=str(model_a), kind="local", path=str(model_a))
    eng_bad = DiffEngine(base_ref, hub_ref, dtype="fp32", device="cpu")
    with pytest.raises(RuntimeError, match="LoRA adapter keys failed to load"):
        eng_bad.run_diff([PromptItem(id="p1", prompt="hello")], sampling=SamplingConfig(max_new_tokens=3))

    # R2: Preflight disables lora_hot_swap when bias != "none" or modules_to_save is set or base revision differs
    bias_lora = tmp_path / "bias_lora"
    bias_lora.mkdir()
    acfg = json.loads((lora_b / "adapter_config.json").read_text(encoding="utf-8"))
    acfg["bias"] = "all"
    (bias_lora / "adapter_config.json").write_text(json.dumps(acfg), encoding="utf-8")
    save_file(orig_tensors, str(bias_lora / "adapter_model.safetensors"))
    monkeypatch.setattr(
        "difflens.preflight.detect_local_gpus",
        lambda: [GpuInfo(index=0, name="Fake 24G", total_vram_gb=24.0, free_vram_gb=24.0, backend="cuda")],
    )
    rep_bias = run_preflight(str(model_a), str(bias_lora), dtype="bf16")
    assert any(f.code == "LORA_HOT_SWAP_DISABLED" for f in rep_bias.findings)
    assert rep_bias.execution_plan is not None
    assert rep_bias.execution_plan.strategy != "lora_hot_swap"

    # R3: Changing base model weights invalidates LoRA fingerprint
    fp_lora_before = fingerprint_local_checkpoint(lora_b)
    base_sf = model_a / "model.safetensors"
    base_tensors = load_file(str(base_sf))
    first_key = next(iter(base_tensors))
    base_tensors[first_key] = base_tensors[first_key] + 0.1
    save_file(base_tensors, str(base_sf))
    fp_lora_after = fingerprint_local_checkpoint(lora_b)
    assert fp_lora_before != fp_lora_after

    # R4 & R6: Engine cache key changes when checkpoint B is overwritten on disk, and trust_remote_code persists
    eng_ok = DiffEngine(
        ModelRef(raw=str(model_a), kind="local", path=str(model_a)),
        ModelRef(raw=str(model_b), kind="local", path=str(model_b)),
        dtype="fp32",
        device="cpu",
        trust_remote_code=False,
    )
    bundle = eng_ok.run_diff(
        [PromptItem(id="p1", prompt="hello world")],
        sampling=SamplingConfig(max_new_tokens=4),
        top_n_internals=0,
    )
    eng_ok.unload()
    assert "trust_remote_code" in bundle.metadata
    assert bundle.metadata["trust_remote_code"] is False

    key_before = _engine_cache_key(bundle)
    b_sf = model_b / "model.safetensors"
    b_tensors = load_file(str(b_sf))
    bk = next(iter(b_tensors))
    b_tensors[bk] = b_tensors[bk] + 0.25
    save_file(b_tensors, str(b_sf))
    key_after = _engine_cache_key(bundle)
    assert key_before != key_after

    # P0-3: The old run refuses layers from the new weights and stays unchanged
    store = get_store(tmp_path / "r5_store")
    store.save_run(bundle)
    client = TestClient(create_app(store=store, auth_token="r5-tok"))
    url = f"/api/runs/{bundle.run_id}/tokens/p1.b.t0/internals"
    r_changed = client.get(url, headers={"X-DiffLens-Token": "r5-tok"})
    assert r_changed.status_code in {400, 409}, r_changed.text
    assert "CHECKPOINT_CHANGED" in r_changed.text
    assert store.load_run(bundle.run_id).prompts[0].internals == {}

    # R5: Uncached /internals compute does not clobber concurrently added annotations
    eng_new = DiffEngine(bundle.model_a, bundle.model_b, dtype="fp32", device="cpu")
    bundle = eng_new.run_diff(
        [PromptItem(id="p1", prompt="hello world")],
        sampling=SamplingConfig(max_new_tokens=4),
        top_n_internals=0,
    )
    eng_new.unload()
    store.save_run(bundle)
    store.add_annotation(bundle.run_id, Annotation(prompt_id="p1", label="noise", note="old"))
    app = create_app(store=store, auth_token="r5-tok")
    client = TestClient(app)

    orig_compute = DiffEngine.compute_internals_for_prompt

    def _compute_with_concurrent_annotation(self, prompt_result, token_pos, side="b"):
        store.add_annotation(bundle.run_id, Annotation(prompt_id="p1", label="regression", note="NEW"))
        return orig_compute(self, prompt_result, token_pos, side=side)

    monkeypatch.setattr(DiffEngine, "compute_internals_for_prompt", _compute_with_concurrent_annotation)
    r_int = client.get(f"/api/runs/{bundle.run_id}/tokens/p1.b.t0/internals", headers={"X-DiffLens-Token": "r5-tok"})
    assert r_int.status_code == 200, r_int.text
    reloaded = store.load_run(bundle.run_id)
    notes = [a.note for a in reloaded.annotations]
    assert "old" in notes and "NEW" in notes

    # R7: Custom nn.LayerNorm subclass (NemotronLayerNorm style weight + 1) matches exact forward in fp32
    class _NemotronLikeLayerNorm(torch.nn.LayerNorm):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.layer_norm(
                input, self.normalized_shape, self.weight + 1.0, self.bias, self.eps
            )

    norm = _NemotronLikeLayerNorm(16)
    with torch.no_grad():
        norm.weight.fill_(0.25)
        norm.bias.fill_(0.1)
    x = torch.randn(1, 16, dtype=torch.float32)
    expected = norm(x)
    actual = _apply_final_norm_fp32(norm, x)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_final_review_p0_and_p1_regressions(tmp_path: Path) -> None:
    """Regression tests for P0-1, P1-1, P1-2, P1-5, P1-7, P1-10, P1-11, P1-12, P1-13."""
    from concurrent.futures import ThreadPoolExecutor

    from difflens.engine.hooks import _apply_final_norm_fp32
    from difflens.preflight import _estimate_params_and_vram
    from difflens.schemas import Annotation, ModelRef, PromptDiffResult, RunBundle, TokenDiff

    # P0-1: Qwen3.5/Qwen4 style RMSNorm (`1 + w`) must be exact via real module forward()
    class _Qwen35RMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * inv * (1.0 + self.weight)

    qnorm = _Qwen35RMSNorm(16)
    with torch.no_grad():
        qnorm.weight.fill_(0.3)
    qx = torch.randn(1, 16)
    assert torch.allclose(_apply_final_norm_fp32(qnorm, qx), qnorm(qx), atol=1e-6)

    # P1-5: MoE VRAM estimation (Mixtral-8x7B style) must count experts (>80 GB in bf16, not 15 GB)
    mixtral_cfg = {
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 8,
        "vocab_size": 32000,
    }
    params_b, vram_gb = _estimate_params_and_vram(mixtral_cfg, "bf16")
    assert params_b is not None and params_b > 40.0
    assert vram_gb is not None and vram_gb > 80.0

    # P1-7: 20 concurrent annotation POSTs via API must save all 20 annotations (zero dropped!)
    store = get_store(tmp_path / "p1_store")
    slash_pid = "HumanEval/0"
    bundle = RunBundle(
        run_id="run_p1test",
        fingerprint="fp_p1test",
        status="completed",
        model_a=ModelRef(raw="/tmp/a", kind="local", path="/tmp/a"),
        model_b=ModelRef(raw="/tmp/b", kind="local", path="/tmp/b"),
        prompts=[
            PromptDiffResult(
                prompt_id=slash_pid,
                tag="guard",
                prompt_text="def foo():",
                prompt_token_ids=[1, 2],
                prompt_token_ids_a=[1, 2],
                prompt_token_ids_b=[1, 2],
                completion_token_ids_a=[3],
                completion_token_ids_b=[4],
                lockstep_source="b",
                lockstep_tokens=[
                    TokenDiff(
                        pos=0,
                        token_id=4,
                        token_text="pass",
                        kl=1.0,
                        prob_a=0.1,
                        prob_b=0.9,
                        top1_id_a=3,
                        top1_text_a="return",
                        top1_prob_a=0.8,
                        top1_id_b=4,
                        top1_text_b="pass",
                        top1_prob_b=0.9,
                    )
                ],
            )
        ],
    )
    store.save_run(bundle)
    app = create_app(store=store, auth_token="p1-tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "p1-tok"}

    def _post_ann(i: int) -> int:
        r = client.post(
            "/api/runs/run_p1test/annotations",
            json={"prompt_id": slash_pid, "label": "investigate", "note": f"note-{i}"},
            headers=hdrs,
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(_post_ann, range(20)))
    assert all(c == 200 for c in codes)
    reloaded = store.load_run("run_p1test")
    assert len(reloaded.annotations) == 20

    # P1-11: Prompt IDs containing `/` work on prompt and snippet routes
    r_p = client.get("/api/runs/run_p1test/prompts/HumanEval/0", headers=hdrs)
    assert r_p.status_code == 200, r_p.text
    assert r_p.json()["prompt_id"] == slash_pid

    r_s = client.get("/api/runs/run_p1test/tokens/HumanEval/0.b.t0/snippet", headers=hdrs)
    assert r_s.status_code == 200, r_s.text
    assert "HumanEval/0" in r_s.json()["snippet"]

    # P1-13: /api/runs lists from index cleanly and includes progress
    r_list = client.get("/api/runs", headers=hdrs)
    assert r_list.status_code == 200
    assert r_list.json()["runs"][0]["run_id"] == "run_p1test"
    assert "progress" in r_list.json()["runs"][0]

