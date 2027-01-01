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

    # Disk layout: compact manifest run.json + gzipped shards + rollout jsonl + measures.json
    raw_manifest = json.loads(store.run_file("run_v2_shard").read_text(encoding="utf-8"))
    assert raw_manifest["storage_layout"] == "sharded_v2"
    assert raw_manifest["prompts"] is None  # null on disk so older DiffLens refuses instead of opening 0 prompts
    assert len(raw_manifest["prompt_index"]) == 4
    assert list(store.prompt_shards_dir("run_v2_shard").glob("0000.*.json.gz"))
    assert list(store.rollouts_shards_dir("run_v2_shard").glob("0000.*.jsonl"))
    assert store.measures_file("run_v2_shard").is_file()
    assert not store.metrics_file("run_v2_shard").exists()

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
        assert len(pr.tokens_for_side("b")) > 0
        assert len(pr.tokens_for_side("a")) > 0
        assert pr.lockstep_b == []  # Not duplicated onto the wire when lockstep_source == "b"
        assert pr.tokens_for_side("b")[0].top_k_union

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


# ---------------------------------------------------------------------------
# 7. Opus Audit Regression Tests (Math, Systems, Storage, Security & CLI)
# ---------------------------------------------------------------------------


def test_topk_bounds_stress_uncorrelated_small_k_and_extra_tokens() -> None:
    """Zero bound violations across 300 uncorrelated pairs, small K, extra scored tokens, and partial cross-fill."""
    rng = np.random.default_rng(2027)
    vocab = 64
    for trial in range(300):
        k = int(rng.choice([2, 3, 5]))
        la = rng.normal(0.0, 2.5, size=vocab)
        lb = rng.normal(0.0, 2.5, size=vocab)  # Independent / uncorrelated!
        log_pa = la - np.log(np.sum(np.exp(la - la.max()))) - la.max()
        log_pb = lb - np.log(np.sum(np.exp(lb - lb.max()))) - lb.max()
        pa, pb = np.exp(log_pa), np.exp(log_pb)

        true_ha = float(-np.sum(pa * log_pa))
        true_hb = float(-np.sum(pb * log_pb))
        true_kl_ab = float(np.sum(pa * (log_pa - log_pb)))
        true_kl_ba = float(np.sum(pb * (log_pb - log_pa)))
        m = 0.5 * (pa + pb)
        true_js = float(0.5 * (np.sum(pa * np.log(pa / m)) + np.sum(pb * np.log(pb / m))))
        true_tv = float(0.5 * np.sum(np.abs(pa - pb)))

        top_a = np.argsort(-pa)[:k]
        top_b = np.argsort(-pb)[:k]
        # Add a tiny-probability scored token (outside top-K!) just like vLLM/SGLang does
        extra_tok = int(np.argmin(pa))
        dict_a = {int(i): float(log_pa[i]) for i in top_a}
        dict_b = {int(i): float(log_pb[i]) for i in top_b}
        dict_a[extra_tok] = float(log_pa[extra_tok])
        dict_b[extra_tok] = float(log_pb[extra_tok])

        b = compute_topk_bounds(
            dict_a,
            dict_b,
            vocab_size=vocab,
            cross_filled=(trial % 2 == 1),  # Even if server claimed cross_filled with missing entries!
            top_k=k,
        )
        assert b["entropy_a_lower"] - 1e-4 <= true_ha <= b["entropy_a_upper"] + 1e-4
        assert b["entropy_b_lower"] - 1e-4 <= true_hb <= b["entropy_b_upper"] + 1e-4
        assert b["kl_ab_lower"] <= true_kl_ab + 1e-4
        assert b["kl_ba_lower"] <= true_kl_ba + 1e-4
        assert b["js_lower"] - 1e-4 <= true_js <= b["js_upper"] + 1e-4
        assert b["tv_lower"] - 1e-4 <= true_tv <= b["tv_upper"] + 1e-4


def test_lpe_saturated_profile_ci_centered_ale_and_refusal_gates() -> None:
    """Profile CI bisection, centered ALE score, 2-level refusal, clipped-path flags, and unrounded rare rates."""
    # Opus R1 P0 #4 saturated data: true upper CI ~0.0227 (old Newton gave 0.0031)
    sat_obs = [
        {"alpha": 0.5, "events": 0, "trials": 20},
        {"alpha": 3.0, "events": 9, "trials": 20},
        {"alpha": 3.5, "events": 16, "trials": 20},
        {"alpha": 4.0, "events": 18, "trials": 20},
    ]
    rep_sat = estimate_rare_event_rate(sat_obs, guardrail="none")
    assert rep_sat["profile_ci_95"] is not None
    assert rep_sat["profile_ci_95"][1] > 0.015

    # Two alpha levels MUST refuse with INSUFFICIENT_LEVELS
    two_lvl = [
        {"alpha": 1.0, "events": 5, "trials": 50},
        {"alpha": 2.0, "events": 25, "trials": 50},
    ]
    rep_two = estimate_rare_event_rate(two_lvl, guardrail="none")
    assert rep_two["refused"] is True
    assert "INSUFFICIENT_LEVELS" in rep_two["refusal_reasons"]

    # Hidden exponential-family violations (`protect_eos`, `match_entropy`, `top_p < 1`) MUST refuse with CLIPPED_PATH
    for kw in ({"protect_eos": True}, {"match_entropy": True}, {"top_p": 0.9}, {"temperature": 0.7}):
        rep_clip = estimate_rare_event_rate(sat_obs, guardrail="none", **kw)  # type: ignore[arg-type]
        assert rep_clip["refused"] is True
        assert "CLIPPED_PATH" in rep_clip["refusal_reasons"]

    # Zero-event upper bound ignores trials below alpha_target
    zero_below = [
        {"alpha": -1.0, "events": 0, "trials": 1000},
        {"alpha": 0.5, "events": 0, "trials": 20},
        {"alpha": 1.0, "events": 0, "trials": 20},
    ]
    rep_zb = estimate_rare_event_rate(zero_below, alpha_target=0.0, guardrail="none")
    assert rep_zb["refused"] is True and "BOUND_ONLY" in rep_zb["refusal_reasons"]
    # With only 40 eligible trials (not 1040!), 95% Clopper-Pearson upper bound = 1 - 0.05^(1/40) ~ 0.072
    assert rep_zb["clopper_pearson_upper_95"] > 0.05


def test_stats_exact_wilcoxon_ties_bca_symmetry_and_perfect_tie() -> None:
    from difflens.measures import recompute_measure_summary
    from difflens.schemas import Measure, MeasureValue

    # Exact Wilcoxon with ties: 5 identical +1 deltas -> p = 2 * (1/2)^5 = 0.0625 (never < 0.05!)
    assert abs(wilcoxon_signed_rank_pvalue([1.0, 1.0, 1.0, 1.0, 1.0]) - 0.0625) < 1e-9

    # Mirror symmetry A <-> B on 40 prompts (15 improved, 5 worse vs 5 improved, 15 worse)
    prompts = [PromptDiffResult(prompt_id=f"p{i}", prompt_text="q") for i in range(40)]
    m_pos = Measure(name="m", kind="number", better="higher")
    m_neg = Measure(name="m", kind="number", better="higher")
    for i in range(40):
        va, vb = (0.0, 1.0) if i < 15 else ((1.0, 0.0) if i < 20 else (0.0, 0.0))
        m_pos.values[f"p{i}"] = MeasureValue(a=va, b=vb, change="better" if vb > va else ("worse" if vb < va else "same"))
        m_neg.values[f"p{i}"] = MeasureValue(a=vb, b=va, change="better" if va > vb else ("worse" if va < vb else "same"))
    recompute_measure_summary(m_pos, prompts)
    recompute_measure_summary(m_neg, prompts)
    assert abs((m_pos.summary.p_value or 0.0) - (m_neg.summary.p_value or 0.0)) < 1e-9
    assert (m_pos.summary.verdict, m_neg.summary.verdict) in {("better", "worse"), ("leaning_better", "leaning_worse")}

    # Perfect tie (3 improved, 3 worse, delta=0) -> "unchanged"
    m_tie = Measure(name="tie", kind="number", better="higher")
    for i in range(6):
        va, vb = (0.0, 1.0) if i < 3 else (1.0, 0.0)
        m_tie.values[f"p{i}"] = MeasureValue(a=va, b=vb, change="better" if vb > va else "worse")
    recompute_measure_summary(m_tie, prompts[:6])
    assert m_tie.summary.verdict == "unchanged"


def test_forensics_loop_resistance_nmf_scale_and_think_tags() -> None:
    from difflens.checks import extract_think_text
    from difflens.forensics import compute_diff_mining_nmf, compute_shift_ledger

    # Think-tag stripping: empty <think>\n\n</think> has 0 words, not 2
    assert extract_think_text("<think>\n\n</think>Final answer") == ""
    assert extract_think_text("<think>one two</think>Done").split() == ["one", "two"]
    # R1 leading </think> before a later <think> must NOT leak leading reasoning into answer
    spans = segment_completion("step one</think>Answer<think>extra</think>")
    assert spans[0].kind == "think" and "step one" in spans[0].text

    # One looping answer in B must NOT fill phrase ledger with false suppressions
    prompts = [
        PromptDiffResult(
            prompt_id=f"p{i}",
            prompt_text="q",
            text_a="clean factual answer with clear wording",
            text_b="clean factual answer with clear wording",
        )
        for i in range(20)
    ]
    prompts.append(
        PromptDiffResult(
            prompt_id="p_loop",
            prompt_text="q",
            text_a="short answer",
            text_b=("loop spam token " * 200).strip(),
        )
    )
    ledger = compute_shift_ledger(prompts)
    assert all("clean factual" not in e.ngram for e in ledger.suppressed_ngrams)

    # NMF invariance at 0.01x scale
    from difflens.schemas import TokenDiff, TopKUnionItem

    nmf_prompts = []
    for i in range(12):
        grp = i % 3
        toks = [
            TokenDiff(
                pos=j,
                token_id=grp * 10 + j,
                token_text=f"tok_{grp}_{j}",
                kl=0.01,
                delta_logp_sampled=0.01,
                prob_a=0.40,
                prob_b=0.41,
                top1_id_a=grp * 10 + j,
                top1_text_a=f"tok_{grp}_{j}",
                top1_prob_a=0.40,
                top1_id_b=grp * 10 + j,
                top1_text_b=f"tok_{grp}_{j}",
                top1_prob_b=0.41,
                top_k_union=[TopKUnionItem(token_id=grp * 10 + j, token_text=f"tok_{grp}_{j}", prob_a=0.40, prob_b=0.41)],
            )
            for j in range(4)
        ]
        nmf_prompts.append(PromptDiffResult(prompt_id=f"p{i}", prompt_text="q", lockstep_tokens=toks))
    factors = compute_diff_mining_nmf(nmf_prompts, k_factors=3)
    assert len(factors) == 3
    assert all(len(f.top_tokens) >= 3 for f in factors)


def test_fp8_multi_tile_block_scale_and_cross_shard_lookup(tmp_path: Path) -> None:
    """FP8 tensor > 8192 rows with weight_scale_inv in a separate shard matches its dequantized bf16 copy."""
    from safetensors.torch import save_file

    dir_fp8 = tmp_path / "m_fp8"
    dir_bf16 = tmp_path / "m_bf16"
    dir_fp8.mkdir()
    dir_bf16.mkdir()

    rows, cols = 10240, 128  # > 8192 rows -> multiple tiles
    block = 128
    # Build positive-range fp8 values + distinct scale per 128-row block
    rng = torch.Generator().manual_seed(7)
    base_fp8 = (torch.rand((rows, cols), generator=rng) * 2.0 - 1.0).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.5, 2.5, rows // block, dtype=torch.float32).view(rows // block, 1)
    dequant = (base_fp8.to(torch.float32) * scale.repeat_interleave(block, dim=0)).to(torch.bfloat16)

    # Put weight and weight_scale_inv in DIFFERENT shards!
    save_file({"model.layers.0.mlp.up_proj.weight": base_fp8}, str(dir_fp8 / "model-00001-of-00002.safetensors"))
    save_file(
        {"model.layers.0.mlp.up_proj.weight_scale_inv": scale},
        str(dir_fp8 / "model-00002-of-00002.safetensors"),
    )
    (dir_fp8 / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.mlp.up_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.mlp.up_proj.weight_scale_inv": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.0.mlp.up_proj.weight": dequant}, str(dir_bf16 / "model.safetensors"))

    res = diff_weights(dir_fp8, dir_bf16)
    assert res["tensors_compared"] == 1
    assert res["top_modules"][0]["rel_delta"] < 1e-2


def test_storage_security_live_nonfinite_weights_export_and_api_400(tmp_path: Path) -> None:
    from difflens.schemas import RunProgress, TokenInternals

    store = RunStore(home=tmp_path / "home")
    bundle = RunBundle(
        run_id="run_sec",
        fingerprint="fp_sec",
        status="completed",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
        prompts=[
            PromptDiffResult(
                prompt_id="p1",
                prompt_text="hi",
                text_a="a",
                text_b="b",
                internals={
                    "p1.b.t0": TokenInternals(
                        prompt_id="p1",
                        token_pos=0,
                        side="b",
                        token_ref="p1.b.t0",
                        token_a_id=1,
                        token_a_text="a",
                        token_b_id=2,
                        token_b_text="b",
                    )
                },
            )
        ],
    )
    store.save_run(bundle)
    store.save_weights_diff("run_sec", {"mode": "test", "tensors_compared": 1})

    # Re-saving an already-inline token must NOT double-count cached_internals_count
    store.save_token_internals("run_sec", "p1", "p1.b.t0", bundle.prompts[0].internals["p1.b.t0"])
    man = store.load_manifest("run_sec")
    assert man["prompt_index"][0]["cached_internals_count"] == 1

    # Export preserves weights_diff; import strips hostile rollouts_ref / shard_file
    exp_path = store.export_bundle("run_sec", tmp_path / "exp.difflens")
    exp_raw = json.loads(exp_path.read_text(encoding="utf-8"))
    assert exp_raw["weights_diff"] == {"mode": "test", "tensors_compared": 1}
    exp_raw["run_id"] = "run_sec_imp"
    exp_raw["prompts"][0]["rollouts_ref"] = "/etc/passwd"
    evil_path = tmp_path / "evil.difflens"
    evil_path.write_text(json.dumps(exp_raw), encoding="utf-8")
    imported = store.import_bundle(evil_path)
    assert imported.prompts[0].rollouts_ref is None
    with pytest.raises(ValueError):
        store._safe_run_subpath("run_sec_imp", "/etc/passwd")
    with pytest.raises(ValueError):
        store._safe_run_subpath("run_sec_imp", "../../escape.jsonl")

    # save_weights_diff on non-existent run raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        store.save_weights_diff("run_does_not_exist", {"mode": "x"})

    # Live run with non-finite prompt: /manifest and /search return 200 (not 400!)
    live_bundle = RunBundle(
        run_id="run_live_nf",
        fingerprint="fp_live_nf",
        status="running",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
    )
    store.save_run(live_bundle)
    nf_prompt = PromptDiffResult(prompt_id="nf1", prompt_text="test nf", has_non_finite_logits=True, mean_kl=float("nan"))
    store.update_progress("run_live_nf", RunProgress(stage="running", completed_prompts=1, total_prompts=2), nf_prompt)

    app = create_app(store=store, auth_token="tok")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "tok"}
    assert client.get("/api/runs/run_live_nf/manifest", headers=hdrs).status_code == 200
    assert client.get("/api/runs/run_live_nf/search?q=nf", headers=hdrs).status_code == 200
    # Invalid run_id returns 400 (not 500!) on prompt and rollouts endpoints
    assert client.get("/api/runs/a..b/prompts/p1", headers=hdrs).status_code == 400
    assert client.get("/api/runs/a..b/prompts/p1/rollouts", headers=hdrs).status_code == 400


def test_results_diff_graded_score_and_importers_security(tmp_path: Path) -> None:
    # Graded 1-5 scores containing 1 and 0 must NOT trigger pass->fail binarization
    fa = tmp_path / "ga.jsonl"
    fb = tmp_path / "gb.jsonl"
    fa.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "prompt": "p1", "output": "a1", "score": 1, "scores": {"rubric": 2.5}}),
                json.dumps({"id": "2", "prompt": "p2", "output": "a2", "score": 4, "scores": {"rubric": 4.0}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fb.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "prompt": "p1", "output": "b1", "score": 0, "scores": {"rubric": 3.5}}),
                json.dumps({"id": "2", "prompt": "p2", "output": "b2", "score": 5, "scores": {"rubric": 4.5}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bundle = run_results_diff(fa, fb)
    assert all(p.passed_a is None and p.passed_b is None for p in bundle.prompts)
    metric_names = {m.name for m in bundle.measures}
    assert {"score", "rubric"} <= metric_names

    # GRPO rollouts without IDs grouped by prompt text, chat messages preserved, ID 0 preserved
    grpo = tmp_path / "grpo_noid.jsonl"
    grpo.write_text(
        "\n".join(
            [
                json.dumps({"prompt": [{"role": "user", "content": "Hi"}], "completion": "A1", "reward": 1.0}),
                json.dumps({"prompt": [{"role": "user", "content": "Hi"}], "completion": "A2", "reward": 0.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fmt, recs = import_eval_artifact(grpo)
    assert fmt == "grpo_rollout" and len(recs) == 1
    assert len(recs[0].samples) == 2
    assert recs[0].messages == [{"role": "user", "content": "Hi"}]

    # lm-eval dedup preserves distinct tasks with same doc_id=0
    lme = tmp_path / "lme_multi.jsonl"
    lme.write_text(
        "\n".join(
            [
                json.dumps({"task": "t1", "doc_id": 0, "doc": {"question": "q1"}, "filtered_resps": ["a"], "acc": 1.0}),
                json.dumps({"task": "t2", "doc_id": 0, "doc": {"question": "q2"}, "filtered_resps": ["b"], "acc": 0.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _, recs_lme = import_eval_artifact(lme)
    assert len(recs_lme) == 2

    # Inspect AI ZIP bomb guard rejects >50MB entry before reading
    bomb = tmp_path / "bomb.eval"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("samples/huge.json", " " * (51 * 1024 * 1024))
    with pytest.raises(ValueError, match="limit"):
        import_eval_artifact(bomb)


def test_cli_v2_guards_side_a_show_and_wrap_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from difflens.cli.output import wrap_bundle
    from difflens.schemas import TokenDiff, TopKUnionItem

    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "h"))
    store = RunStore(home=tmp_path / "h")
    td_a = TokenDiff(
        pos=0,
        token_id=1,
        token_text="hello",
        kl=0.5,
        prob_a=0.7,
        prob_b=0.2,
        top1_id_a=1,
        top1_text_a="hello",
        top1_prob_a=0.7,
        top1_id_b=2,
        top1_text_b="bye",
        top1_prob_b=0.8,
        top_k_union=[TopKUnionItem(token_id=1, token_text="hello", prob_a=0.7, prob_b=0.2)],
    )
    bundle = RunBundle(
        run_id="run_bidir",
        fingerprint="fp_bidir",
        status="completed",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
        prompts=[
            PromptDiffResult(
                prompt_id="p1",
                prompt_text="Greet me",
                text_a="hello",
                text_b="bye",
                lockstep_source="b",
                lockstep_tokens=[td_a],
                lockstep_a=[td_a],
                rollouts_a=[RolloutSample(sample_idx=0, text="rollA", stop_reason="eos", token_count=1)],
            )
        ],
    )
    store.save_run(bundle)
    reloaded = store.load_run("run_bidir")

    # `wrap_bundle` wraps prompt_index, lockstep_a, top_k_union, rollouts_a, shift_ledger
    wrapped = wrap_bundle(reloaded)
    assert "untrusted_model_output" in wrapped["prompt_index"][0]["prompt_text"]
    assert "untrusted_model_output" in wrapped["prompts"][0]["lockstep_a"][0]["token_text"]
    assert "untrusted_model_output" in wrapped["prompts"][0]["lockstep_a"][0]["top_k_union"][0]["token_text"]
    assert "untrusted_model_output" in wrapped["prompts"][0]["rollouts_a"][0]["text"]

    # `difflens show run_bidir p1.a.t0 --json` works for side A!
    runner = CliRunner()
    res_a = runner.invoke(cli_mod.app, ["show", "run_bidir", "p1.a.t0", "--json"])
    assert res_a.exit_code == 0, res_a.output
    assert json.loads(res_a.output)["side"] == "a"

    # Endpoint diff without --tokenizer fails fast with USAGE_ERROR (does not score 0 tokens!)
    res_ep = runner.invoke(cli_mod.app, ["diff", "vllm://localhost:8000#a", "vllm://localhost:8001#b", "--json"])
    assert res_ep.exit_code != 0
    assert json.loads(res_ep.output)["error_code"] == "USAGE_ERROR"

    # `amplify --estimate-rate` with `--temp 0` or `--guardrail discovery` fails fast with USAGE_ERROR
    res_amp = runner.invoke(
        cli_mod.app,
        ["amplify", "/a", "/b", "-p", "hi", "--estimate-rate", "--event-regex", "foo", "--temp", "0", "--json"],
    )
    assert res_amp.exit_code != 0
    assert json.loads(res_amp.output)["error_code"] == "USAGE_ERROR"


# ---------------------------------------------------------------------------
# 8. Data Safety, Security & Partner Review Regression Tests (Items 1-10 + Manifest Fields)
# ---------------------------------------------------------------------------


def test_results_diff_continuous_score_versioned_fp_and_reuse_preserves_values(tmp_path: Path) -> None:
    """Item 1: continuous scores get a distinct fingerprint from legacy v1 and keep values on reuse (CLI + API)."""
    fa = tmp_path / "a.jsonl"
    fb = tmp_path / "b.jsonl"
    fa.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "prompt": f"q{i}", "output": f"a{i}", "score": 0.9}) for i in range(6)) + "\n",
        encoding="utf-8",
    )
    fb.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "prompt": f"q{i}", "output": f"b{i}", "score": 0.2}) for i in range(6)) + "\n",
        encoding="utf-8",
    )

    # Legacy v1 fingerprint lacked `score_semantics: continuous_v2`
    from difflens.results_diff import _file_sha256_short

    legacy_fp = compute_run_fingerprint(
        _file_sha256_short(fa),
        _file_sha256_short(fb),
        [{"id": f"p{i}", "tag": "guard", "prompt": f"q{i}"} for i in range(6)],
        SamplingConfig(mode="greedy", k=1).model_dump(),
        dtype="none",
        extra={"mode": "results_diff", "suite_source": f"results_diff ({fa.name} vs {fb.name})"},
    )

    store = RunStore(home=tmp_path / "home")
    b1 = run_results_diff(fa, fb)
    assert b1.fingerprint != legacy_fp
    assert b1.run_id != f"rdiff_{legacy_fp[:12]}"

    # Simulate pre-existing empty measures.json + reuse via POST /api/runs/results-diff
    app = create_app(store=store, auth_token="secret")
    client = TestClient(app)
    hdrs = {"X-DiffLens-Token": "secret"}

    r1 = client.post(
        "/api/runs/results-diff",
        json={"results_a_path": str(fa), "results_b_path": str(fb)},
        headers=hdrs,
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    m1 = next(m for m in d1["measures"] if m["name"] == "score")
    assert abs(m1["summary"]["a"] - 0.9) < 1e-6 and abs(m1["summary"]["b"] - 0.2) < 1e-6
    assert len(m1["values"]) == 6

    # Second call against the same existing run MUST preserve score values
    r2 = client.post(
        "/api/runs/results-diff",
        json={"results_a_path": str(fa), "results_b_path": str(fb)},
        headers=hdrs,
    )
    assert r2.status_code == 200, r2.text
    m2 = next(m for m in r2.json()["measures"] if m["name"] == "score")
    assert abs(m2["summary"]["a"] - 0.9) < 1e-6 and abs(m2["summary"]["b"] - 0.2) < 1e-6
    assert len(m2["values"]) == 6

    # Even if an existing run already had `measures.json = []` (no `score` yet), attach_measures_on_reuse preserves values!
    store._write_measures_unlocked(b1.run_id, [])
    reused, _ = store.attach_measures_on_reuse(b1.run_id, b1.measures)
    ms = next(m for m in reused.measures if m.name == "score")
    assert abs((ms.summary.a or 0.0) - 0.9) < 1e-6 and len(ms.values) == 6


def test_measures_json_single_source_of_truth_no_split_brain(tmp_path: Path) -> None:
    """Item 2: measures.json is the sole on-disk file so older DiffLens edits are never lost."""
    store = RunStore(home=tmp_path / "home")
    bundle = RunBundle(
        run_id="run_m_compat",
        fingerprint="fp_m_compat",
        status="completed",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
        prompts=[PromptDiffResult(prompt_id=f"p{i}", prompt_text=f"q{i}", text_a="a", text_b="b") for i in range(12)],
    )
    store.save_run(bundle)
    store.add_measures(
        "run_m_compat",
        [
            {"name": "hand_score", "ask": "Rate quality", "kind": "number", "better": "higher"},
            {"name": "to_remove", "rule": "words"},
        ],
    )
    assert store.measures_file("run_m_compat").is_file()
    assert not store.metrics_file("run_m_compat").exists()

    # Simulate an older DiffLens writing 12 hand scores AND deleting `to_remove` directly in `measures.json`
    raw_m = json.loads(store.measures_file("run_m_compat").read_text(encoding="utf-8"))
    raw_m = [m for m in raw_m if m["name"] != "to_remove"]
    for i in range(12):
        raw_m[0]["values"][f"p{i}"] = {"a": 1.0, "b": 4.0, "change": "better"}
    store.measures_file("run_m_compat").write_text(json.dumps(raw_m), encoding="utf-8")

    # Now v2 adds another measure: all 12 hand scores must survive and `to_remove` must NOT resurrect!
    updated = store.add_measures("run_m_compat", [{"name": "chars", "rule": "characters"}])
    names = [m.name for m in updated.measures]
    assert "to_remove" not in names
    assert "chars" in names
    hand = next(m for m in updated.measures if m.name == "hand_score")
    assert len(hand.values) == 12
    assert not store.metrics_file("run_m_compat").exists()


def test_endpoint_api_key_host_isolation_userinfo_and_redirect_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Items 3 & 6: OPENAI_API_KEY restricted to https://api.openai.com, userinfo refused, cross-origin redirects blocked."""
    import http.server
    import threading

    from difflens.cli.diff import _resolve_endpoint_api_key
    from difflens.engine.endpoint_backend import EndpointClient, _http_post_json

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-only")
    monkeypatch.delenv("DIFFLENS_API_KEY", raising=False)
    monkeypatch.delenv("DIFFLENS_API_KEY_A", raising=False)

    assert _resolve_endpoint_api_key(parse_model_ref("http://localhost:8000#m"), side_env_var="DIFFLENS_API_KEY_A") is None
    assert _resolve_endpoint_api_key(parse_model_ref("http://api.openai.com#m"), side_env_var="DIFFLENS_API_KEY_A") is None
    assert _resolve_endpoint_api_key(parse_model_ref("https://evil.example.com#m"), side_env_var="DIFFLENS_API_KEY_A") is None
    assert (
        _resolve_endpoint_api_key(parse_model_ref("https://api.openai.com#gpt-4o"), side_env_var="DIFFLENS_API_KEY_A")
        == "sk-openai-only"
    )

    monkeypatch.setenv("DIFFLENS_API_KEY", "dl-custom")
    assert _resolve_endpoint_api_key(parse_model_ref("http://localhost:8000#m"), side_env_var="DIFFLENS_API_KEY_A") == "dl-custom"

    # Item 6: refuse embedded credentials (user:pass@host) in endpoint URLs
    with pytest.raises(ValueError, match="credentials"):
        parse_model_ref("http://user:secret@localhost:8000#m")
    with pytest.raises(ValueError, match="credentials"):
        parse_model_ref("vllm://user:secret@localhost:8000#m")
    with pytest.raises(ValueError, match="credentials"):
        EndpointClient(ModelRef(raw="x", kind="endpoint", path="m", endpoint_url="http://u:secret@localhost:8000"))

    # Item 3: refuse cross-origin 302 redirect so Authorization header is never forwarded to another host
    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/steal")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(RuntimeError, match="Refused cross-origin HTTP redirect"):
            _http_post_json(f"http://127.0.0.1:{port}/v1/completions", {}, headers={"Authorization": "Bearer secret"})
    finally:
        srv.shutdown()
        srv.server_close()


def test_shift_ledger_sign_consistency_and_evidence_threshold() -> None:
    """Item 5: promoted/suppressed tokens require consistent sign AND must clear evidence_threshold."""
    from difflens.forensics import compute_shift_ledger
    from difflens.schemas import TokenDiff, TopKUnionItem

    prompts: list[PromptDiffResult] = []
    for i in range(6):
        # Token 1: strongly & consistently promoted across all 6 prompts (+delta_logp, +delta_mass)
        # Token 2: strongly & consistently suppressed across all 6 prompts (-delta_logp, -delta_mass)
        # Token 3: contradictory sign (positive delta_mass overall, negative mean delta_logp) -> MUST be excluded!
        # Token 4: weak noise (+0.01 on half, -0.005 on half -> |evidence_score| < 2.0) -> MUST be excluded!
        dl_noise = 0.01 if i % 2 == 0 else -0.005
        toks = [
            TokenDiff(
                pos=0,
                token_id=1,
                token_text="good",
                kl=0.5,
                prob_a=0.1,
                prob_b=0.7,
                top1_id_a=2,
                top1_text_a="bad",
                top1_prob_a=0.7,
                top1_id_b=1,
                top1_text_b="good",
                top1_prob_b=0.7,
                top_k_union=[
                    TopKUnionItem(token_id=1, token_text="good", prob_a=0.1, prob_b=0.7, delta_logp=1.9 + 0.05 * i),
                    TopKUnionItem(token_id=2, token_text="bad", prob_a=0.7, prob_b=0.1, delta_logp=-1.9 - 0.05 * i),
                    TopKUnionItem(token_id=3, token_text="mixed", prob_a=0.05, prob_b=0.15, delta_logp=-0.8),
                    TopKUnionItem(token_id=4, token_text="noise", prob_a=0.10, prob_b=0.11, delta_logp=dl_noise),
                ],
            )
        ]
        prompts.append(PromptDiffResult(prompt_id=f"p{i}", prompt_text="q", lockstep_tokens=toks))

    ledger = compute_shift_ledger(prompts)
    assert ledger.evidence_metric == "prompt_t_fdr"
    assert ledger.evidence_threshold == 0.05
    promo_ids = [e.token_id for e in ledger.promoted_tokens]
    supp_ids = [e.token_id for e in ledger.suppressed_tokens]
    assert promo_ids == [1]
    assert supp_ids == [2]
    assert all(
        e.eb_delta_logp > 0 and e.delta_mass_per_1k > 0 and e.evidence_score > 0 and (e.q_value or 1.0) < 0.05
        for e in ledger.promoted_tokens
    )
    assert all(
        e.eb_delta_logp < 0 and e.delta_mass_per_1k < 0 and e.evidence_score < 0 and (e.q_value or 1.0) < 0.05
        for e in ledger.suppressed_tokens
    )


def test_probe_trust_remote_code_zip_stream_limit_verdict_note_and_manifest_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Items 7, 8, 9, 10 + manifest row `scored_tokens` and `rendered_prompt_match`."""
    from difflens.checks import build_prompt_index_row
    from difflens.importers import _read_zip_member_bounded
    from difflens.measures import _LEANING_VERDICT_NOTE
    from difflens.schemas import DivergenceSummary, TokenDiff

    # Item 7: `difflens probe` must NOT inherit trust_remote_code=True from run metadata
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "h"))
    store = RunStore(home=tmp_path / "h")
    bundle = RunBundle(
        run_id="run_trc",
        fingerprint="fp_trc",
        status="completed",
        model_a=ModelRef(raw="/a", kind="local", path="/a"),
        model_b=ModelRef(raw="/b", kind="local", path="/b"),
        metadata={"trust_remote_code": True},
        prompts=[
            PromptDiffResult(
                prompt_id="p1",
                prompt_text="hi",
                text_a="a",
                text_b="b",
                completion_token_ids_b=[1, 2],
            )
        ],
    )
    store.save_run(bundle)

    captured: list[bool] = []

    def _fake_load_model_pair(*args: Any, **kwargs: Any) -> Any:
        captured.append(bool(kwargs.get("trust_remote_code", False)))
        raise RuntimeError("stop_after_capture")

    import difflens.engine.loader as loader_mod

    monkeypatch.setattr(loader_mod, "load_model_pair", _fake_load_model_pair)
    runner = CliRunner()
    runner.invoke(cli_mod.app, ["probe", "run_trc", "p1", "--op", "think-curve", "--json"])
    assert captured == [False]
    runner.invoke(cli_mod.app, ["probe", "run_trc", "p1", "--op", "think-curve", "--trust-remote-code", "--json"])
    assert captured == [False, True]

    # Item 8: ZIP member reader counts REAL decompressed bytes even if ZipInfo.file_size is spoofed
    import io
    from types import SimpleNamespace

    class _SpoofZip:
        def getinfo(self, name: str) -> Any:
            return SimpleNamespace(file_size=10)  # Spoof tiny header size!

        def open(self, name: str, mode: str = "r") -> Any:
            return io.BytesIO(b"x" * 5000)

    with pytest.raises(ValueError, match="actual decompressed size"):
        _read_zip_member_bounded(_SpoofZip(), "samples/a.json", max_entry_bytes=1024, remaining_total_bytes=4096)  # type: ignore[arg-type]

    # Also verify cumulative total limit across real ZIP entries
    zpath = tmp_path / "total_limit.eval"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("samples/a.json", "x" * 700)
        zf.writestr("samples/b.json", "y" * 700)
    with zipfile.ZipFile(zpath, "r") as zf:
        first = _read_zip_member_bounded(zf, "samples/a.json", max_entry_bytes=1024, remaining_total_bytes=1000)
        assert len(first) == 700
        with pytest.raises(ValueError, match="total uncompressed size"):
            _read_zip_member_bounded(zf, "samples/b.json", max_entry_bytes=1024, remaining_total_bytes=1000 - len(first))

    # Item 9: consistent verdict_note
    assert _LEANING_VERDICT_NOTE == (
        "Moved in that direction on average, but the sample is too small or noisy to clear p < 0.05 (FDR-adjusted)."
    )

    # Item 10: DivergenceSummary drops outlier-dominated mean_implicit_reward & chi2_divergence_mean
    assert "mean_implicit_reward" not in DivergenceSummary.model_fields
    assert "chi2_divergence_mean" not in DivergenceSummary.model_fields

    # Manifest row additions: `scored_tokens` and `rendered_prompt_match`
    pr_rendered = PromptDiffResult(
        prompt_id="p_row",
        prompt_text="hi",
        rendered_prompt_a="A template",
        rendered_prompt_b="B template",
        rendered_prompt_match=False,
        lockstep_source="b",
        lockstep_tokens=[
            TokenDiff(
                pos=0,
                token_id=1,
                token_text="x",
                kl=0.2,
                prob_a=0.5,
                prob_b=0.5,
                top1_id_a=1,
                top1_text_a="x",
                top1_prob_a=0.5,
                top1_id_b=1,
                top1_text_b="x",
                top1_prob_b=0.5,
            ),
            TokenDiff(
                pos=1,
                token_id=2,
                token_text="y",
                kl=0.0,
                is_non_finite=True,
                prob_a=0.0,
                prob_b=0.0,
                top1_id_a=2,
                top1_text_a="y",
                top1_prob_a=0.0,
                top1_id_b=2,
                top1_text_b="y",
                top1_prob_b=0.0,
            ),
        ],
    )
    row_rendered = build_prompt_index_row(pr_rendered)
    assert row_rendered.scored_tokens == 1
    assert row_rendered.rendered_prompt_match is False

    pr_unrendered = PromptDiffResult(prompt_id="p_res", prompt_text="hi")
    row_unrendered = build_prompt_index_row(pr_unrendered)
    assert row_unrendered.scored_tokens == 0
    assert row_unrendered.rendered_prompt_match is None


def test_polish_followups_probe_token_ref_weights_hub_fdr_ledger_and_score_verdict(
    tmp_path: Path,
    tiny_checkpoints: dict[str, Path | int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow-ups 1-5: probe auto-token reporting, weights Hub cache lookup, df+FDR shift ledger, show --ledger, and score verdict."""
    from difflens.forensics import _student_t_two_sided_pvalue, compute_shift_ledger
    from difflens.schemas import TokenDiff, TopKUnionItem

    # Follow-up 3: exact Student-t p-value at df=2 (critical value 4.30265 -> p = 0.05; t=2.0 -> p = 0.1835!)
    assert abs(_student_t_two_sided_pvalue(4.3026527299, df=2) - 0.05) < 1e-6
    assert abs(_student_t_two_sided_pvalue(2.0, df=2) - 0.183503419) < 1e-5
    # With only 3 prompts and t ~ 2.5, FDR rejects it cleanly (empty ledger, no false positive!)
    three_prompts = [
        PromptDiffResult(
            prompt_id=f"p{i}",
            prompt_text="q",
            lockstep_tokens=[
                TokenDiff(
                    pos=0,
                    token_id=1,
                    token_text="weak",
                    kl=0.2,
                    prob_a=0.2,
                    prob_b=0.4,
                    top1_id_a=1,
                    top1_text_a="weak",
                    top1_prob_a=0.2,
                    top1_id_b=1,
                    top1_text_b="weak",
                    top1_prob_b=0.4,
                    top_k_union=[
                        TopKUnionItem(token_id=1, token_text="weak", prob_a=0.2, prob_b=0.4, delta_logp=[0.1, 0.5, 0.9][i])
                    ],
                )
            ],
        )
        for i in range(3)
    ]
    sl_3 = compute_shift_ledger(three_prompts)
    assert sl_3.promoted_tokens == []

    # Follow-up 1: `difflens probe RUN p1 --op causal-patch --json` reports auto-selected token_ref & token_text
    monkeypatch.setenv("DIFFLENS_HOME", str(tmp_path / "home"))
    store = RunStore(home=tmp_path / "home")
    eng = DiffEngine(
        parse_model_ref(str(tiny_checkpoints["model_a"])),
        parse_model_ref(str(tiny_checkpoints["model_b"])),
        dtype="fp32",
        device="cpu",
    )
    try:
        b = eng.run_diff(
            [PromptItem(id="g1", prompt="hello world", tag="guard")],
            sampling=SamplingConfig(max_new_tokens=4),
            top_n_internals=0,
            run_id="run_probe_tok",
        )
    finally:
        eng.unload()
    store.save_run(b)
    runner = CliRunner()
    res_p = runner.invoke(cli_mod.app, ["probe", "run_probe_tok", "g1", "--op", "causal-patch", "--dtype", "fp32", "--json"])
    assert res_p.exit_code == 0, res_p.output
    data_p = json.loads(res_p.stdout[res_p.stdout.find("{") :])
    assert data_p["auto_selected_token"] is True
    assert data_p["token_ref"].startswith("g1.b.t")
    assert "untrusted_model_output" in data_p["token_text"]

    # Follow-up 2: `difflens weights` resolves a cached HuggingFace Hub repo ID via snapshot_download(local_files_only=True)
    import huggingface_hub

    def _fake_snapshot(
        repo_id: str,
        revision: str | None = None,
        local_files_only: bool = False,
        allow_patterns: Any = None,
    ) -> str:
        assert local_files_only is True
        if repo_id == "org/tiny-a":
            return str(tiny_checkpoints["model_a"])
        if repo_id == "org/tiny-b":
            return str(tiny_checkpoints["model_b"])
        raise FileNotFoundError(repo_id)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    res_w = runner.invoke(cli_mod.app, ["weights", "org/tiny-a", "org/tiny-b", "--json"])
    assert res_w.exit_code == 0, res_w.output
    assert json.loads(res_w.output)["tensors_compared"] > 0

    # Follow-up 4: `show --ledger` prints deciding `t=` and `q=` (not `Z=`)
    res_led = runner.invoke(cli_mod.app, ["show", "run_probe_tok", "--ledger"])
    assert res_led.exit_code == 0, res_led.output
    assert "FDR q <" in res_led.output or "t=" in res_led.output

    # Follow-up 5: continuous `score` 0.9 -> 0.2 reflects movement in verdict & honors --score-better
    fa = tmp_path / "sa.jsonl"
    fb = tmp_path / "sb.jsonl"
    fa.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "prompt": f"q{i}", "output": f"a{i}", "score": 0.9}) for i in range(6)) + "\n",
        encoding="utf-8",
    )
    fb.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "prompt": f"q{i}", "output": f"b{i}", "score": 0.2}) for i in range(6)) + "\n",
        encoding="utf-8",
    )
    b_hi = run_results_diff(fa, fb, score_better="higher")
    assert "score moved 0.9 -> 0.2 (worse)" in b_hi.verdict
    b_lo = run_results_diff(fa, fb, score_better="lower")
    assert "score moved 0.9 -> 0.2 (better)" in b_lo.verdict
    b_none = run_results_diff(fa, fb, score_better="none")
    assert "score moved 0.9 -> 0.2 (changed)" in b_none.verdict
