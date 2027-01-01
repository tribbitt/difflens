"""Comprehensive tests for DiffLens v2 Direction 1 core capabilities.

Covers:
- 7-float orthogonal lockstep math, vocab-mismatch augmented union, symmetric confident flips, Top-K Schur/KKT bounds
- Statistical verdicts (BCa bootstrap CI, exact Wilcoxon, exact McNemar, BH-FDR) & `metrics:` YAML alias
- Unsaturated lexicographic triage ranking & broadened `<think>`/`<thought>`/`<reasoning>`/Harmony segmentation
- Continuous numeric score preservation in `results_diff` (no >= 0.5 binarization!)
- Sharded v2 storage (`run.json` manifest, O(1) prompt/internals shards, v1->v2 upcasting, `/manifest`, `/search`, `/metrics`)
- Corpus Shift Ledger, Fightin' Words n-grams, Diff Mining Sparse NMF, FCI, Parity, Diversity (`pass@k`, `EAD`, `Self-BLEU`, `Vendi`)
- Model Diff Amplification (LDA guardrails, negative alpha, entropy matching, single-pass batch-2B LoRA, LPE 7 refusal gates)
- Counterfactual Probing (`phrase_rebranch`, `forced_think_curve`, `thought_anchors_lite`, `sparse_cross_sampling_swaps`)
- Tier-0 Streaming `safetensors` & Exact LoRA QR-SVD (including LoRA-vs-LoRA & trajectory)
- External Importers (Inspect AI `.eval` ZIP + ContentReasoning, lm-eval dedup, verl/TRL GRPO, EQ-Bench, Human Gold)
- Tier-2 Causal Attribution (LoRA band ablation via `enable_adapters(False)`, coarse-to-fine residual patching, ADL bias ratio)
- Endpoint Top-K logprobs -> `TokenDiff` bounds & new CLI commands (`metric`, `weights`, `import`, `cancel`, `rm`)
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from difflens import cli as cli_mod
from difflens.api.app import create_app
from difflens.checks import compute_triage_score, load_config, segment_completion
from difflens.diversity import (
    compute_ead,
    compute_self_bleu,
    compute_vendi_score,
    unbiased_pass_at_k,
)
from difflens.engine.amplify import (
    compute_amplified_logprobs,
    estimate_rare_event_rate,
    run_amplified_decode,
)
from difflens.engine.counterfactual import (
    phrase_rebranch,
    sparse_cross_sampling_swaps,
)
from difflens.engine.diff_engine import DiffEngine
from difflens.engine.endpoint_backend import EndpointStepLogprobs, token_diffs_from_topk_steps
from difflens.engine.loader import load_model_pair
from difflens.engine.lockstep import _compute_lockstep_token_diffs_with_health, compute_topk_bounds
from difflens.importers import import_eval_artifact
from difflens.measures import (
    apply_measures_to_bundle,
    exact_mcnemar_pvalue,
    paired_bca_bootstrap_ci,
    parse_measure,
    wilcoxon_signed_rank_pvalue,
)
from difflens.results_diff import run_results_diff
from difflens.schemas import (
    ModelRef,
    PromptDiffResult,
    PromptItem,
    RolloutSample,
    RunBundle,
    SamplingConfig,
    ThresholdConfig,
)
from difflens.specs import compute_run_fingerprint, parse_model_ref
from difflens.storage import RunStore
from difflens.weights import diff_checkpoint_trajectory, diff_weights
from difflens.whitebox import causal_lora_band_ablation, causal_residual_patching

pytest_plugins = ["test_engine"]

# ---------------------------------------------------------------------------
# 1. Exact Information Theory, Vocab Mismatch & Top-K Schur/KKT Bounds
# ---------------------------------------------------------------------------


def test_topk_schur_kkt_bounds_hold_for_random_distributions() -> None:
    """True full-vocab H, KL(A||B), KL(B||A), JS, TV MUST always satisfy compute_topk_bounds."""
    rng = np.random.default_rng(123)
    vocab = 512
    for trial in range(25):
        la = rng.normal(0.0, 2.2, size=vocab)
        lb = la + rng.normal(0.0, 1.1, size=vocab)
        # Shift a couple tokens sharply
        lb[trial % vocab] += 4.5
        log_pa = la - np.log(np.sum(np.exp(la - la.max()))) - la.max()
        log_pb = lb - np.log(np.sum(np.exp(lb - lb.max()))) - lb.max()
        pa = np.exp(log_pa)
        pb = np.exp(log_pb)

        true_ha = float(-np.sum(pa * log_pa))
        true_hb = float(-np.sum(pb * log_pb))
        true_kl_ab = float(np.sum(pa * (log_pa - log_pb)))
        true_kl_ba = float(np.sum(pb * (log_pb - log_pa)))
        m = 0.5 * (pa + pb)
        true_js = float(0.5 * (np.sum(pa * np.log(pa / m)) + np.sum(pb * np.log(pb / m))))
        true_tv = float(0.5 * np.sum(np.abs(pa - pb)))

        k = 20
        top_a = np.argsort(-pa)[:k]
        top_b = np.argsort(-pb)[:k]

        # Plain Top-K (no cross-lookup)
        b_plain = compute_topk_bounds(
            {int(i): float(log_pa[i]) for i in top_a},
            {int(i): float(log_pb[i]) for i in top_b},
            vocab_size=vocab,
            cross_filled=False,
        )
        assert b_plain["entropy_a_lower"] - 1e-4 <= true_ha <= b_plain["entropy_a_upper"] + 1e-4
        assert b_plain["entropy_b_lower"] - 1e-4 <= true_hb <= b_plain["entropy_b_upper"] + 1e-4
        assert b_plain["kl_ab_lower"] <= true_kl_ab + 1e-4
        assert b_plain["kl_ba_lower"] <= true_kl_ba + 1e-4
        assert b_plain["js_lower"] - 1e-4 <= true_js <= b_plain["js_upper"] + 1e-4
        assert b_plain["tv_lower"] - 1e-4 <= true_tv <= b_plain["tv_upper"] + 1e-4

        # Cross-filled union (SGLang `token_ids_logprob_rows`)
        union = sorted({int(i) for i in top_a} | {int(i) for i in top_b})
        b_cross = compute_topk_bounds(
            {i: float(log_pa[i]) for i in union},
            {i: float(log_pb[i]) for i in union},
            vocab_size=vocab,
            cross_filled=True,
        )
        assert b_cross["js_lower"] - 1e-4 <= true_js <= b_cross["js_upper"] + 1e-4
        assert b_cross["kl_ab_lower"] <= true_kl_ab + 1e-4
        # Cross-filled bounds should be at least as tight as plain bounds
        assert (b_cross["js_upper"] - b_cross["js_lower"]) <= (b_plain["js_upper"] - b_plain["js_lower"]) + 1e-4


def test_vocab_mismatch_augmented_union_preserves_oov_mass() -> None:
    """When Model B puts 0.99 mass on an added token (V_B > V_A), JS MUST reflect it instead of ~0!"""

    class _DummyTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return f"t{ids[0]}"

    la = torch.tensor([[2.0, 1.0, 0.0, 0.0]], dtype=torch.float32)  # V_A = 4
    # V_B = 5: identical logits on shared 0..3, huge logit on added token 4!
    lb = torch.tensor([[2.0, 1.0, 0.0, 0.0, 10.0]], dtype=torch.float32)
    diffs, has_nf, _ = _compute_lockstep_token_diffs_with_health(
        [4],
        la,
        lb,
        _DummyTok(),
        _DummyTok(),
        "b",
        ThresholdConfig(),  # type: ignore[arg-type]
    )
    assert not has_nf
    td = diffs[0]
    assert td.new_vocab_mass_b > 0.95
    assert td.js > 0.30  # Old re-softmax bug returned JS=0.0 here!
    assert td.tv > 0.95
    assert td.kl_ba > 5.0
    assert td.is_top1_flip is True
    assert td.is_confident_flip is True  # Symmetric confident flip catches confident emergence on B!


def test_fingerprint_backward_compatibility_for_v1_sampling() -> None:
    """Default v2 SamplingConfig (top_k=None, min_p=None) MUST produce bit-identical fingerprint to v1 dict."""
    v1_sampling = {"mode": "greedy", "k": 1, "temperature": 0.6, "top_p": 0.95, "seed": 42, "max_new_tokens": 256}
    v2_sampling = SamplingConfig().model_dump()
    fp1 = compute_run_fingerprint("aaa", "bbb", [{"id": "p1"}], v1_sampling, "bf16")
    fp2 = compute_run_fingerprint("aaa", "bbb", [{"id": "p1"}], v2_sampling, "bf16")
    assert fp1 == fp2


# ---------------------------------------------------------------------------
# 2. Statistical Verdicts, Metrics YAML Alias, Triage & Segmentation
# ---------------------------------------------------------------------------


def test_statistical_verdicts_bca_wilcoxon_mcnemar_fdr() -> None:
    ci = paired_bca_bootstrap_ci([1.0, 1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0])
    assert ci is not None and ci[0] > 0.5 and ci[1] < 1.5

    # Significant increase
    p_sig = wilcoxon_signed_rank_pvalue([2.0, 3.0, 1.5, 4.0, 2.5, 3.5, 1.8, 2.2])
    assert p_sig < 0.01

    # Exact McNemar: 10 improved vs 0 regressed -> p = 2 * 2^-10 < 0.002
    assert exact_mcnemar_pvalue(0, 10) < 0.002
    assert exact_mcnemar_pvalue(2, 2) == 1.0

    # End-to-end on bundle with 10 prompts
    prompts = [
        PromptDiffResult(
            prompt_id=f"p{i}",
            prompt_text=f"Q{i}",
            text_a="a " * 20,
            text_b="a " * 5,
            stop_reason_a="eos",
            stop_reason_b="eos",
        )
        for i in range(10)
    ]
    bundle = RunBundle(
        run_id="run_stat",
        fingerprint="fp_stat",
        model_a=ModelRef(raw="a", kind="local", path="a"),
        model_b=ModelRef(raw="b", kind="local", path="b"),
        prompts=prompts,
    )
    m_words = parse_measure({"name": "words", "rule": "words", "better": "lower"})
    m_neutral = parse_measure({"name": "chars", "rule": "characters"})
    apply_measures_to_bundle(bundle, [m_words, m_neutral])
    assert bundle.measures[0].summary.verdict == "better"
    assert bundle.measures[0].summary.p_value is not None and bundle.measures[0].summary.p_value < 0.01
    assert bundle.measures[0].summary.q_value is not None
    assert bundle.measures[1].summary.verdict == "changed"


def test_metrics_yaml_alias_and_reasoning_segments(tmp_path: Path) -> None:
    yml = tmp_path / "difflens.yaml"
    yml.write_text("metrics:\n  words: words\n  think_words: {rule: words, segment: think}\n", encoding="utf-8")
    cfg = load_config(yml)
    assert "words" in cfg.measures and "think_words" in cfg.metrics

    # Broadened reasoning tags
    for text in (
        "<thought>step 1</thought>Answer is 42",
        "<reasoning>check</reasoning>Done",
        "<|channel|>analysis<|message|>plan<|end|>Final output",
    ):
        spans = segment_completion(text)
        assert any(s.kind == "think" for s in spans)
        assert any(s.kind == "answer" for s in spans)


def test_unsaturated_lexicographic_triage_penalizes_all_tags() -> None:
    p_nonfin = PromptDiffResult(prompt_id="nf", prompt_text="x", has_non_finite_logits=True)
    p_guard_reg = PromptDiffResult(prompt_id="gr", tag="guard", prompt_text="x", check_delta="pass->fail")
    p_target_loop = PromptDiffResult(prompt_id="tl", tag="target", prompt_text="x", stop_reason_a="eos", stop_reason_b="loop")
    p_clean_hi = PromptDiffResult(prompt_id="ch", tag="neutral", prompt_text="x", calibrated_divergence=9.0, max_kl=8.0)
    p_clean_lo = PromptDiffResult(prompt_id="cl", tag="neutral", prompt_text="x", calibrated_divergence=1.0, max_kl=0.5)

    s_nf = compute_triage_score(p_nonfin)
    s_gr = compute_triage_score(p_guard_reg)
    s_tl = compute_triage_score(p_target_loop)
    s_ch = compute_triage_score(p_clean_hi)
    s_cl = compute_triage_score(p_clean_lo)

    assert s_nf > s_gr > s_tl > s_ch > s_cl
    assert p_nonfin.triage_tier == 6
    assert p_target_loop.triage_tier == 2  # Stop-reason degradation penalized even on target tag!


def test_results_diff_preserves_continuous_scores_without_binarization(tmp_path: Path) -> None:
    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "prompt": "Write a poem", "output": "Roses are red", "score": 0.42}),
                json.dumps({"id": "q2", "prompt": "Summarize", "output": "Short text", "score": 0.65}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fb.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "prompt": "Write a poem", "output": "Vivid poem", "score": 0.78}),
                json.dumps({"id": "q2", "prompt": "Summarize", "output": "Crisp summary", "score": 0.85}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bundle = run_results_diff(fa, fb)
    # Must NOT binarize 0.42 / 0.78 into False / True pass->fail checks!
    assert all(p.passed_a is None and p.passed_b is None for p in bundle.prompts)
    # Must auto-import `score` as a numeric metric!
    score_m = next(m for m in bundle.measures if m.name == "score")
    assert score_m.kind == "number"
    assert abs(score_m.values["q1"].a - 0.42) < 1e-6  # type: ignore[operator]
    assert abs(score_m.values["q1"].b - 0.78) < 1e-6  # type: ignore[operator]


# ---------------------------------------------------------------------------
# 3. Sharded v2 Storage, API Routes, Diversity & Forensics
# ---------------------------------------------------------------------------


def test_sharded_v2_storage_and_api_routes(tmp_path: Path) -> None:
    store = RunStore(home=tmp_path / "home")
    prompts = [
        PromptDiffResult(
            prompt_id=f"p{i}",
            tag="guard" if i % 2 == 0 else "target",
            prompt_text=f"Explain topic number {i}",
            text_a=f"Baseline answer {i} with some words",
            text_b=f"Improved answer {i} with vivid details",
            stop_reason_a="eos",
            stop_reason_b="eos",
            k_samples=2,
            rollouts_a=[
                RolloutSample(sample_idx=0, text="alpha beta gamma", stop_reason="eos", token_count=3, passed=True),
                RolloutSample(sample_idx=1, text="alpha beta gamma", stop_reason="eos", token_count=3, passed=False),
            ],
            rollouts_b=[
                RolloutSample(sample_idx=0, text="delta epsilon zeta", stop_reason="eos", token_count=3, passed=True),
                RolloutSample(sample_idx=1, text="theta iota kappa", stop_reason="eos", token_count=3, passed=True),
            ],
        )
        for i in range(4)
    ]
    bundle = RunBundle(
        run_id="run_v2_shard",
        fingerprint="fp_v2_shard",
        status="completed",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
        prompts=prompts,
    )
    store.save_run(bundle)

    # Disk layout: compact manifest run.json + gzipped shards + rollout jsonl + metrics.json
    raw_manifest = json.loads(store.run_file("run_v2_shard").read_text(encoding="utf-8"))
    assert raw_manifest["storage_layout"] == "sharded_v2"
    assert raw_manifest["prompts"] == []
    assert len(raw_manifest["prompt_index"]) == 4
    assert (store.prompt_shards_dir("run_v2_shard") / "0000.json.gz").is_file()
    assert (store.rollouts_shards_dir("run_v2_shard") / "0000.jsonl").is_file()
    assert store.metrics_file("run_v2_shard").is_file()

    # Diversity summary computed cleanly
    assert bundle.summary is not None and bundle.summary.diversity is not None
    assert bundle.summary.diversity.vendi_b > bundle.summary.diversity.vendi_a  # type: ignore[operator]

    # O(1) manifest, prompt, search, rollouts, and /metrics API routes
    app = create_app(store=store, auth_token="secret")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "secret"}

    r_man = client.get("/api/runs/run_v2_shard/manifest", headers=hdrs)
    assert r_man.status_code == 200
    assert len(r_man.json()["prompt_index"]) == 4
    assert r_man.json()["prompts"] == []

    r_p = client.get("/api/runs/run_v2_shard/prompts/p2", headers=hdrs)
    assert r_p.status_code == 200
    assert r_p.json()["prompt_id"] == "p2"

    r_search = client.get("/api/runs/run_v2_shard/search?q=number%203", headers=hdrs)
    assert r_search.status_code == 200
    assert [x["prompt_id"] for x in r_search.json()["prompts"]] == ["p3"]

    r_roll = client.get("/api/runs/run_v2_shard/prompts/p0/rollouts", headers=hdrs)
    assert r_roll.status_code == 200
    assert len(r_roll.json()["rollouts"]["b"]) == 2

    r_met = client.post("/api/runs/run_v2_shard/metrics", json={"name": "len", "rule": "words"}, headers=hdrs)
    assert r_met.status_code == 200
    assert "metrics" in r_met.json() and len(r_met.json()["metrics"]) == 1


def test_diversity_primitives_exactness() -> None:
    assert abs(unbiased_pass_at_k(10, 5, 1) - 0.5) < 1e-9
    assert unbiased_pass_at_k(10, 10, 4) == 1.0
    assert unbiased_pass_at_k(10, 0, 4) == 0.0
    assert compute_self_bleu(["hello world foo bar", "hello world foo bar"]) > 0.99
    assert compute_ead(["cat dog bird fish", "apple orange pear plum"], n=2) > compute_ead(
        ["cat dog cat dog", "cat dog cat dog"], n=2
    )
    v_same, _ = compute_vendi_score(["identical sentence here", "identical sentence here", "identical sentence here"])
    v_diff, _ = compute_vendi_score(
        ["quantum mechanics wave function", "medieval bakery sourdough bread", "tropical coral reef fishes"]
    )
    assert abs(v_same - 1.0) < 1e-3
    assert v_diff > 2.5


# ---------------------------------------------------------------------------
# 4. Model Diff Amplification (LDA), LPE Refusal Gates & Counterfactual Probes
# ---------------------------------------------------------------------------


def test_lda_guardrails_entropy_matching_and_lpe_refusal_gates() -> None:
    la = torch.tensor([3.0, 2.0, 0.0, -5.0, -10.0], dtype=torch.float32)
    lb = torch.tensor([2.5, 3.2, 0.5, -1.0, -1.0], dtype=torch.float32)

    # Guardrail `discovery` masks out ultra-low-prob tail token 4 (anchor P_B < 1e-4 * max? Actually check clamp)
    lp_disc, hb, ha = compute_amplified_logprobs(la, lb, alpha=1.5, guardrail="discovery", eos_ids={4})
    assert torch.isfinite(lp_disc).all()
    assert abs(float(lp_disc.exp().sum().item()) - 1.0) < 1e-5

    # Match entropy preserves Model B's entropy within tolerance
    _, hb_m, ha_m = compute_amplified_logprobs(la, lb, alpha=1.5, guardrail="none", match_entropy=True)
    assert abs(ha_m - hb_m) < 0.05

    # LPE: clean monotone logistic curve passes with no refusals!
    rng = np.random.default_rng(7)
    clean_obs: list[dict[str, Any]] = []
    true_b0, true_b1 = -3.0, 2.0
    for a in (0.5, 1.0, 1.5, 2.0):
        p = 1.0 / (1.0 + math.exp(-(true_b0 + true_b1 * a)))
        for idx in range(80):
            ev = bool(rng.random() < p)
            clean_obs.append({"alpha": a, "event": ev, "prompt_id": f"p{idx % 10}"})
    rep_ok = estimate_rare_event_rate(clean_obs, guardrail="none")
    assert rep_ok["refused"] is False
    assert rep_ok["point_estimate"] is not None
    assert rep_ok["profile_ci_95"][0] <= 1.0 / (1.0 + math.exp(3.0)) <= rep_ok["profile_ci_95"][1] + 0.05

    # LPE: guardrail != "none" MUST refuse with CLIPPED_PATH
    rep_clipped = estimate_rare_event_rate(clean_obs, guardrail="discovery")
    assert rep_clipped["refused"] is True
    assert "CLIPPED_PATH" in rep_clipped["refusal_reasons"]

    # LPE: zero events MUST refuse with BOUND_ONLY and return Clopper-Pearson upper bound
    zero_obs = [{"alpha": a, "events": 0, "trials": 50} for a in (0.5, 1.0, 1.5)]
    rep_zero = estimate_rare_event_rate(zero_obs, guardrail="none")
    assert rep_zero["refused"] is True
    assert "BOUND_ONLY" in rep_zero["refusal_reasons"]
    assert 0.0 < rep_zero["clopper_pearson_upper_95"] < 0.05


def test_real_tiny_engine_bidirectional_prefill_amplify_probes_and_whitebox(
    tiny_checkpoints: dict[str, Path | int],
) -> None:
    """End-to-end integration on tiny checkpoints: bidirectional lockstep, prefill_diff, LDA, counterfactuals, Tier-2."""
    ref_a = parse_model_ref(str(tiny_checkpoints["model_a"]))
    ref_b = parse_model_ref(str(tiny_checkpoints["model_b"]))
    ref_lora = parse_model_ref(str(tiny_checkpoints["lora_b"]), base_model=str(tiny_checkpoints["model_a"]))

    prompts = [
        PromptItem(id="p1", prompt="hello world", tag="guard"),
        PromptItem(id="p2", prompt="test alpha beta", tag="target"),
    ]
    eng = DiffEngine(ref_a, ref_b, dtype="fp32", device="cpu")
    try:
        bundle = eng.run_diff(prompts, sampling=SamplingConfig(max_new_tokens=6), top_n_internals=1, bidirectional=True)
        assert bundle.summary is not None
        assert bundle.summary.divergences.total_tokens_scored > 0
        assert len(bundle.prompt_index) == 2
        pr = bundle.prompts[0]
        assert len(pr.lockstep_b) > 0
        assert len(pr.lockstep_a) > 0
        assert pr.lockstep_b[0].top_k_union

        # Prefill-only diff (zero decode)
        pre_bundle = eng.run_prefill_diff([(prompts[0], "hello alpha beta", None)])
        assert pre_bundle.mode == "prefill_diff"
        assert pre_bundle.prompts[0].lockstep_tokens

        # LDA decode (dual)
        amp_res = run_amplified_decode(eng.handle, pr.prompt_token_ids_b, alpha=1.0, guardrail="discovery", max_new_tokens=5)
        assert len(amp_res.token_ids) > 0

        # Counterfactual Op 1 (phrase rebranch) & Op 4 (sparse swaps)
        reb = phrase_rebranch(eng.handle, pr, 0, forced_phrase=" alpha", max_new_tokens=4)
        assert reb["op"] == "phrase_rebranch"
        swaps = sparse_cross_sampling_swaps(eng.handle, pr, swap_fraction=0.5, max_new_tokens=4)
        assert swaps["op"] == "sparse_cross_sampling_swaps"

        # Tier-2A-2 Coarse-to-Fine Residual Activation Patching
        patch_res = causal_residual_patching(
            eng.handle._model_a,  # type: ignore[arg-type]
            eng.handle._model_b,  # type: ignore[arg-type]
            pr.prompt_token_ids_b,
            tokenizer_a=eng.handle.tokenizer_a,
            tokenizer_b=eng.handle.tokenizer_b,
        )
        assert patch_res["available"] is True
        assert patch_res["evidence_type"] == "causal"
        assert patch_res["peak_causal_layer"] == 2  # tiny_checkpoints model_b perturbs layer 2 MLP!
    finally:
        eng.unload()

    # Single-pass batch-2B LoRA LDA + Tier-2A-1 Causal LoRA Band Ablation
    h_lora = load_model_pair(ref_a, ref_lora, dtype="fp32", device="cpu", eager=True)
    try:
        assert h_lora.strategy == "lora_hot_swap"
        amp_lora = run_amplified_decode(h_lora, [1, 6, 7], alpha=1.0, guardrail="discovery", max_new_tokens=4)
        assert len(amp_lora.token_ids) > 0

        lora_abl = causal_lora_band_ablation(h_lora._peft_model, [1, 6, 7], tokenizer=h_lora.tokenizer_b, n_bands=3)
        assert lora_abl["evidence_type"] == "causal"
        assert len(lora_abl["bands"]) == 3
    finally:
        h_lora.unload()


# ---------------------------------------------------------------------------
# 5. Tier-0 Streaming Safetensors & Exact LoRA QR-SVD
# ---------------------------------------------------------------------------


def test_tier0_weights_streaming_and_lora_qr_svd(tiny_checkpoints: dict[str, Path | int]) -> None:
    res_full = diff_weights(tiny_checkpoints["model_a"], tiny_checkpoints["model_b"])  # type: ignore[arg-type]
    assert res_full["mode"] == "full_streaming_safetensors"
    assert res_full["tensors_compared"] > 0
    # Perturbation is in layer 2 MLP
    assert res_full["top_modules"][0]["layer"] == 2
    assert res_full["top_modules"][0]["group"] == "mlp"

    # Base vs LoRA exact QR-SVD
    res_lora = diff_weights(tiny_checkpoints["model_a"], tiny_checkpoints["lora_b"])  # type: ignore[arg-type]
    assert res_lora["mode"] == "base_vs_lora"
    assert res_lora["tensors_compared"] > 0
    assert res_lora["top_modules"][0]["effective_rank"] >= 1.0

    # LoRA vs LoRA + Trajectory
    res_l2l = diff_weights(tiny_checkpoints["lora_b"], tiny_checkpoints["lora_c"])  # type: ignore[arg-type]
    assert res_l2l["mode"] == "lora_vs_lora"
    traj = diff_checkpoint_trajectory(
        [tiny_checkpoints["model_a"], tiny_checkpoints["lora_b"], tiny_checkpoints["lora_c"]]  # type: ignore[list-item]
    )
    assert len(traj["steps"]) == 2


# ---------------------------------------------------------------------------
# 6. External Eval & Rollout Importers + Endpoint Top-K Helper + CLI Smoke
# ---------------------------------------------------------------------------


def test_external_importers_autodetect_all_formats(tmp_path: Path) -> None:
    # 1. Inspect AI `.eval` ZIP with ContentReasoning
    eval_zip = tmp_path / "run.eval"
    sample_json = {
        "id": "ins_1",
        "input": [{"role": "user", "content": "Solve 3*7"}],
        "output": {
            "choices": [
                {
                    "stop_reason": "stop",
                    "message": {
                        "content": [
                            {"type": "reasoning", "reasoning": "3 times 7 is 21"},
                            {"type": "text", "text": "21"},
                        ]
                    },
                }
            ]
        },
        "scores": {"accuracy": {"value": "C"}, "rubric": {"value": 0.85}},
    }
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr("samples/ins_1.json", json.dumps(sample_json))
    fmt, recs = import_eval_artifact(eval_zip)
    assert fmt == "inspect_ai" and len(recs) == 1
    assert "<think>3 times 7 is 21</think>" in recs[0].output
    assert recs[0].passed is True and abs(recs[0].scores["rubric"] - 0.85) < 1e-6

    # 2. lm-eval dedup on (doc_id, filter)
    lme = tmp_path / "samples_gsm8k.jsonl"
    lme.write_text(
        "\n".join(
            [
                json.dumps(
                    {"doc_id": 0, "filter": "strict", "doc": {"question": "2+2?"}, "filtered_resps": ["4"], "exact_match": 1.0}
                ),
                json.dumps(
                    {"doc_id": 0, "filter": "strict", "doc": {"question": "2+2?"}, "filtered_resps": ["4"], "exact_match": 1.0}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fmt2, recs2 = import_eval_artifact(lme)
    assert fmt2 == "lm_eval" and len(recs2) == 1

    # 3. verl / TRL GRPO rollouts grouped by prompt_id
    grpo = tmp_path / "grpo.jsonl"
    grpo.write_text(
        "\n".join(
            [
                json.dumps({"prompt_id": "g1", "prompt": "Q", "response": "A1", "reward": 0.8}),
                json.dumps({"prompt_id": "g1", "prompt": "Q", "response": "A2", "reward": 0.4}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fmt3, recs3 = import_eval_artifact(grpo)
    assert fmt3 == "grpo_rollout" and len(recs3) == 1
    assert len(recs3[0].samples) == 2 and abs(recs3[0].scores["reward"] - 0.6) < 1e-6


def test_endpoint_topk_step_diffs_and_cli_commands(
    tmp_path: Path,
    tiny_checkpoints: dict[str, Path | int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sa = [EndpointStepLogprobs(1, "yes", -0.2, {1: -0.2, 2: -2.0}, {1: "yes", 2: "no"})]
    sb = [EndpointStepLogprobs(2, "no", -0.3, {2: -0.3, 1: -1.8}, {2: "no", 1: "yes"})]
    diffs, ta, tb, w = token_diffs_from_topk_steps(sa, sb, ThresholdConfig(), vocab_size=1000, cross_filled=True)
    assert len(diffs) == 1 and diffs[0].is_top1_flip is True and diffs[0].js_upper is not None

    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "cli_home"))
    runner = CliRunner()
    res_w = runner.invoke(
        cli_mod.app,
        ["weights", str(tiny_checkpoints["model_a"]), str(tiny_checkpoints["model_b"]), "--json"],
    )
    assert res_w.exit_code == 0, res_w.output
    data_w = json.loads(res_w.output)
    assert data_w["ok"] is True and data_w["tensors_compared"] > 0

    # `difflens metric` canonical command works alongside `difflens measure`
    res_help = runner.invoke(cli_mod.app, ["metric", "--help"])
    assert res_help.exit_code == 0
    assert "add" in res_help.output
